import json
import os
import warnings
from collections import OrderedDict

import numpy as np
import torch
import pandas as pd
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

import flwr as fl
from flwr.client import NumPyClient
from flwr.server import ServerConfig, ServerAppComponents
from flwr.server.strategy import FedProx
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays

try:
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
except ImportError:
    from flwr.client import ClientApp
    from flwr.server import ServerApp

from flamby.datasets.fed_heart_disease import FedHeartDisease
from model import HeartDiseaseLogReg, train_local, evaluate_model

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

PRETRAIN_HOSPITAL_NAMES = {
    0: "Hospital 1 (Cleveland)",
    1: "Hospital 2 (Hungarian)",
    2: "Hospital 3 (Switzerland)",
    3: "Hospital 4 (Long Beach VA)",
}

NEW_HOSPITAL_NAMES = {
    4: "Hospital 5 (Partner Clinic A)",
    5: "Hospital 6 (Partner Clinic B)",
    6: "Hospital 7 (Partner Clinic C)",
    7: "Hospital 8 (Regional Medical Center)",
}

ALL_HOSPITAL_NAMES = {**PRETRAIN_HOSPITAL_NAMES, **NEW_HOSPITAL_NAMES}


def get_active_hospitals(stage: str) -> dict[int, str]:
    normalized = (stage or "pretrain").strip().lower()
    if normalized == "pretrain":
        return PRETRAIN_HOSPITAL_NAMES
    if normalized in ("adapt", "new", "post-pretrain"):
        return NEW_HOSPITAL_NAMES
    raise ValueError(
        f"Unknown training-stage '{stage}'. Expected 'pretrain' or 'adapt'."
    )

DEFAULT_ROUNDS = 10
DEFAULT_LOCAL_EPOCHS = 15
DEFAULT_LR = 0.01
DEFAULT_MU = 0.1
DEFAULT_BATCH_SIZE = 16


def get_parameters(model: torch.nn.Module) -> list[np.ndarray]:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: torch.nn.Module, parameters: list[np.ndarray]) -> None:
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def format_weights(ndarrays: list[np.ndarray]) -> dict:
    weights_13 = [round(float(w), 4) for w in ndarrays[0].flatten()]
    bias_1 = round(float(ndarrays[1].flatten()[0]), 4)
    return {"weights_13": weights_13, "bias_1": bias_1}

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CUSTOM_DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def load_hospital_data(center_id: int, train: bool, num_features: int = 13):
    datasets = []
    target_dtype_x = torch.float32
    target_dtype_y = torch.float32
    target_y_ndim = 1

    # 1. Baseline FLamby partitions only for centers 0..3
    if center_id in PRETRAIN_HOSPITAL_NAMES:
        base_ds = FedHeartDisease(center=center_id, train=train, pooled=False)
        datasets.append(base_ds)
        sample_x, sample_y = base_ds[0]
        if isinstance(sample_x, torch.Tensor):
            target_dtype_x = sample_x.dtype
        if isinstance(sample_y, torch.Tensor):
            target_dtype_y = sample_y.dtype
        target_y_ndim = int(np.ndim(sample_y))

    # 2. Custom hospital CSV data (required for new hospitals >= 4, optional for 0..3)
    split = "train" if train else "test"
    extra_csv = os.path.join(CUSTOM_DATA_DIR, f"hospital_{center_id}_new_{split}.csv")
    if os.path.exists(extra_csv):
        df = pd.read_csv(extra_csv)
        expected_cols = num_features + 1
        if df.shape[1] != expected_cols:
            raise ValueError(
                f"{extra_csv} has {df.shape[1]} columns; expected {expected_cols} "
                f"({num_features} features + 1 binary target)."
            )
        X = torch.tensor(df.iloc[:, :num_features].values, dtype=target_dtype_x)
        y = torch.tensor(df.iloc[:, num_features].values, dtype=target_dtype_y)
        if target_y_ndim == 1:
            y = y.unsqueeze(1)
        datasets.append(TensorDataset(X, y))
        print(f"[Hospital {center_id}] Loaded {len(df)} {split} rows from {extra_csv}")

    if not datasets:
        raise FileNotFoundError(
            f"No dataset found for center_id={center_id} ({split}). "
            f"Expected CSV at: {extra_csv}"
        )

    return ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]

class HospitalClient(NumPyClient):
    def __init__(self, center_id: int, local_epochs: int, lr: float, proximal_mu: float, batch_size: int):
        self.center_id = center_id
        self.local_epochs = local_epochs
        self.lr = lr
        self.proximal_mu = proximal_mu
        self.model = HeartDiseaseLogReg(input_dim=13, seed=42)

        train_dataset = load_hospital_data(center_id=center_id, train=True)
        test_dataset = load_hospital_data(center_id=center_id, train=False)

        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        global_tensors = [p.detach().clone() for p in self.model.parameters()]
        mu = float(config.get("proximal_mu", self.proximal_mu))

        train_local(
            self.model,
            self.train_loader,
            epochs=self.local_epochs,
            lr=self.lr,
            mu=mu,
            global_params=global_tensors,
        )

        train_metrics = evaluate_model(self.model, self.train_loader)
        train_metrics["center_id"] = self.center_id
        return get_parameters(self.model), len(self.train_loader.dataset), train_metrics

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        metrics = evaluate_model(self.model, self.test_loader)
        loss = 1.0 - (metrics["roc_auc"] if not np.isnan(metrics["roc_auc"]) else 0.0)
        return float(loss), len(self.test_loader.dataset), metrics


def client_fn(context: Context):
    partition_id = int(context.node_config["partition-id"])
    cfg = context.run_config
    return HospitalClient(
        center_id=partition_id,
        local_epochs=int(cfg.get("local-epochs", DEFAULT_LOCAL_EPOCHS)),
        lr=float(cfg.get("learning-rate", DEFAULT_LR)),
        proximal_mu=float(cfg.get("proximal-mu", DEFAULT_MU)),
        batch_size=int(cfg.get("batch-size", DEFAULT_BATCH_SIZE)),
    ).to_client()


def weighted_average(metrics):
    agg = {}
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        valid = [(n, m[key]) for n, m in metrics if key in m and not np.isnan(m[key])]
        if valid:
            valid_total = sum(n for n, _ in valid)
            agg[key] = round(sum(n * val for n, val in valid) / valid_total, 4)
        else:
            agg[key] = float("nan")
    return agg


class SaveWeightsFedProx(FedProx):
    def __init__(
        self,
        num_rounds: int,
        batch_size: int,
        active_hospitals: dict[int, str],
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_rounds = num_rounds
        self.batch_size = batch_size
        self.active_hospitals = active_hospitals

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_parameters is not None:
            global_ndarrays = parameters_to_ndarrays(aggregated_parameters)
            global_w = format_weights(global_ndarrays)

            # Print per-hospital (13 + 1) weights and accumulated global (13 + 1) weights on Round 1 & Final Round
            if server_round in (1, self.num_rounds):
                print(f"\n--- Round {server_round} Weights (13 Features + 1 Bias) ---")
                per_hospital_weights = {}
                for _, fit_res in sorted(results, key=lambda r: r[1].metrics.get("center_id", 0)):
                    cid = int(fit_res.metrics.get("center_id", -1))
                    h_name = self.active_hospitals.get(
                        cid, ALL_HOSPITAL_NAMES.get(cid, f"Center {cid}")
                    )
                    h_w = format_weights(parameters_to_ndarrays(fit_res.parameters))
                    per_hospital_weights[h_name] = h_w
                    print(f"  {h_name:28s} | weights={h_w['weights_13']} | bias={h_w['bias_1']}")

                print(f"  {'Accumulated FedProx Global':28s} | weights={global_w['weights_13']} | bias={global_w['bias_1']}\n")

            # On the final round, evaluate the single global model, save checkpoint & save results
            if server_round == self.num_rounds:
                global_model = HeartDiseaseLogReg(input_dim=13, seed=42)
                set_parameters(global_model, global_ndarrays)

                os.makedirs("models", exist_ok=True)
                os.makedirs("results", exist_ok=True)

                model_path = os.path.join("models", "fedprox_global_model.pt")
                torch.save(global_model.state_dict(), model_path)

                hospital_eval = {}
                all_test_datasets = []
                print("\n==================== FINAL FEDPROX GLOBAL MODEL RESULTS ====================")
                for center_id, name in self.active_hospitals.items():
                    test_ds = load_hospital_data(center_id=center_id, train=False)
                    all_test_datasets.append(test_ds)
                    test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)
                    scores = evaluate_model(global_model, test_loader)
                    hospital_eval[name] = scores
                    print(f"{name:36s} -> {scores}")

                pooled_ds = ConcatDataset(all_test_datasets)
                pooled_loader = DataLoader(pooled_ds, batch_size=self.batch_size, shuffle=False)
                pooled_scores = evaluate_model(global_model, pooled_loader)
                print(f"{'Active Hospitals (Pooled Test)':36s} -> {pooled_scores}")

                results_payload = {
                    "strategy": "FedProx",
                    "num_rounds": self.num_rounds,
                    "proximal_mu": self.proximal_mu,
                    "final_global_weights": global_w,
                    "per_hospital_final_round_weights": per_hospital_weights,
                    "evaluation": {
                        "per_hospital_test": hospital_eval,
                        "pooled_test": pooled_scores,
                    },
                }
                results_path = os.path.join("results", "fedprox_results.json")
                with open(results_path, "w") as f:
                    json.dump(results_payload, f, indent=2)
                print(f"Saved evaluation & weights to: {results_path}\n")

        return aggregated_parameters, aggregated_metrics


def server_fn(context: Context):
    cfg = context.run_config
    num_rounds = int(cfg.get("num-server-rounds", DEFAULT_ROUNDS))
    proximal_mu = float(cfg.get("proximal-mu", DEFAULT_MU))
    batch_size = int(cfg.get("batch-size", DEFAULT_BATCH_SIZE))
    resume = cfg.get("resume-from-checkpoint", False)
    if isinstance(resume, str):
        resume = resume.lower() == "true"

    initial_model = HeartDiseaseLogReg(input_dim=13, seed=42)
    checkpoint_path = os.path.join("models", "fedprox_global_model.pt")

    if resume and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, weights_only=True)
        initial_model.load_state_dict(state_dict)
        print(f"Resuming federated training from checkpoint: {checkpoint_path}")
    else:
        print("Starting federated training from freshly initialized weights.")

    initial_params = ndarrays_to_parameters(get_parameters(initial_model))

    training_stage = context.run_config.get("training-stage", "pretrain")
    active_hospitals = get_active_hospitals(training_stage)

    strategy = SaveWeightsFedProx(
        active_hospitals=active_hospitals,
        num_rounds=num_rounds,
        batch_size=batch_size,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=4,
        min_evaluate_clients=4,
        min_available_clients=4,
        proximal_mu=proximal_mu,
        initial_parameters=initial_params,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)


client_app = ClientApp(client_fn=client_fn)
server_app = ServerApp(server_fn=server_fn)