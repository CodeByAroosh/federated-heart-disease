import json
import os
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from opacus.accountants import RDPAccountant
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from flwr.client import NumPyClient
from flwr.common import Context, ConfigRecord, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig, ServerAppComponents
from flwr.server.strategy import FedProx

try:
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
except ImportError:
    from flwr.client import ClientApp
    from flwr.server import ServerApp

from flamby.datasets.fed_heart_disease import FedHeartDisease
from model import HeartDiseaseLogReg, train_local_dp, evaluate_model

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

DEFAULT_ROUNDS = 10
DEFAULT_LOCAL_EPOCHS = 15
DEFAULT_LR = 0.01
DEFAULT_MU = 0.1
DEFAULT_BATCH_SIZE = 16
TARGET_EPSILON = 3.0
TARGET_DELTA = 1e-5
MAX_GRAD_NORM = 1.0

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CUSTOM_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "models", "fedprox_global_model.pt")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "results", "fedprox_results.json")
# Set FED_HEART_DISEASE_DATA_DIR if FLamby data lives somewhere else.
FLAMBY_DATA_DIR = os.environ.get(
    "FED_HEART_DISEASE_DATA_DIR",
    r"C:\Users\aarus\.codex\federated-heart-disease\data\fed_heart_disease",
)


def get_active_hospitals(stage: str) -> dict[int, str]:
    stage = (stage or "pretrain").strip().lower()
    if stage == "pretrain":
        return PRETRAIN_HOSPITAL_NAMES
    if stage in ("adapt", "new", "post-pretrain"):
        return NEW_HOSPITAL_NAMES
    raise ValueError(f"Unknown training-stage {stage!r}; use 'pretrain' or 'adapt'.")


def get_parameters(model: torch.nn.Module) -> list[np.ndarray]:
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def set_parameters(model: torch.nn.Module, parameters: list[np.ndarray]) -> None:
    state = OrderedDict(
        (key, torch.as_tensor(value))
        for key, value in zip(model.state_dict().keys(), parameters)
    )
    model.load_state_dict(state, strict=True)


def format_weights(arrays: list[np.ndarray]) -> dict:
    return {
        "weights_13": [round(float(value), 4) for value in arrays[0].flatten()],
        "bias_1": round(float(arrays[1].flatten()[0]), 4),
    }


def load_hospital_data(center_id: int, train: bool, num_features: int = 13):
    datasets = []
    x_dtype, y_dtype, y_ndim = torch.float32, torch.float32, 1

    if center_id in PRETRAIN_HOSPITAL_NAMES:
        base = FedHeartDisease(
            center=center_id,
            train=train,
            pooled=False,
            data_path=FLAMBY_DATA_DIR,
        )
        datasets.append(base)
        sample_x, sample_y = base[0]
        if isinstance(sample_x, torch.Tensor):
            x_dtype = sample_x.dtype
        if isinstance(sample_y, torch.Tensor):
            y_dtype = sample_y.dtype
            y_ndim = sample_y.ndim

    split = "train" if train else "test"
    csv_path = os.path.join(CUSTOM_DATA_DIR, f"hospital_{center_id}_new_{split}.csv")
    if os.path.exists(csv_path):
        frame = pd.read_csv(csv_path)
        expected_cols = num_features + 1
        if frame.shape[1] != expected_cols:
            raise ValueError(
                f"{csv_path} has {frame.shape[1]} columns; expected {expected_cols} "
                f"(13 features + 1 binary target)."
            )
        x = torch.tensor(frame.iloc[:, :num_features].to_numpy(), dtype=x_dtype)
        y = torch.tensor(frame.iloc[:, num_features].to_numpy(), dtype=y_dtype)
        if y_ndim == 2:
            y = y.unsqueeze(1)
        datasets.append(TensorDataset(x, y))
        print(f"[Hospital {center_id}] Loaded {len(frame)} CSV {split} rows from {csv_path}")

    if not datasets:
        raise FileNotFoundError(
            f"No {split} data for hospital {center_id}; expected CSV at {csv_path}."
        )
    return ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]


class HospitalClient(NumPyClient):
    def __init__(
        self,
        center_id: int,
        local_epochs: int,
        lr: float,
        proximal_mu: float,
        batch_size: int,
        num_rounds: int,
        client_state,
    ):
        self.center_id = center_id
        self.local_epochs = local_epochs
        self.lr = lr
        self.proximal_mu = proximal_mu
        self.num_rounds = num_rounds
        self.client_state = client_state
        self.accountant_key = f"hospital_{center_id}_dp_accountant"
        self.accountant_state = client_state.get(self.accountant_key)
        if self.accountant_state is None:
            self.accountant_state = ConfigRecord({"history_json": "[]", "mechanism": "rdp"})

        self.model = HeartDiseaseLogReg(input_dim=13, seed=42)
        self.train_loader = DataLoader(
            load_hospital_data(center_id, train=True), batch_size=batch_size, shuffle=True
        )
        self.test_loader = DataLoader(
            load_hospital_data(center_id, train=False), batch_size=batch_size, shuffle=False
        )

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        global_tensors = [parameter.detach().clone() for parameter in self.model.parameters()]
        mu = float(config.get("proximal_mu", self.proximal_mu))

        accountant = RDPAccountant()
        accountant.load_state_dict({
            "history": [tuple(item) for item in json.loads(self.accountant_state["history_json"])],
            "mechanism": self.accountant_state["mechanism"],
        })
        self.model, privacy_info, accountant = train_local_dp(
            self.model,
            self.train_loader,
            epochs=self.local_epochs,
            lr=self.lr,
            mu=mu,
            global_params=global_tensors,
            target_epsilon=TARGET_EPSILON,
            target_delta=TARGET_DELTA,
            max_grad_norm=MAX_GRAD_NORM,
            num_rounds=self.num_rounds,
            accountant=accountant,
            current_round=int(config.get("server_round", 1)),
        )

        state = accountant.state_dict()
        self.accountant_state = ConfigRecord({
            "history_json": json.dumps(state["history"]),
            "mechanism": state["mechanism"],
        })
        self.client_state[self.accountant_key] = self.accountant_state
        print(
            f"Hospital {self.center_id} DP privacy: "
            f"epsilon={privacy_info['epsilon']:.4f}, delta={privacy_info['delta']}"
        )
        return get_parameters(self.model), len(self.train_loader.dataset), {
            "center_id": self.center_id,
            "epsilon": float(privacy_info["epsilon"]),
        }

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        metrics = evaluate_model(self.model, self.test_loader)
        loss = 1.0 - (metrics["roc_auc"] if not np.isnan(metrics["roc_auc"]) else 0.0)
        return float(loss), len(self.test_loader.dataset), metrics


def client_fn(context: Context):
    cfg = context.run_config
    return HospitalClient(
        center_id=int(context.node_config["partition-id"]),
        local_epochs=int(cfg.get("local-epochs", DEFAULT_LOCAL_EPOCHS)),
        lr=float(cfg.get("learning-rate", DEFAULT_LR)),
        proximal_mu=float(cfg.get("proximal-mu", DEFAULT_MU)),
        batch_size=int(cfg.get("batch-size", DEFAULT_BATCH_SIZE)),
        num_rounds=int(cfg.get("num-server-rounds", DEFAULT_ROUNDS)),
        client_state=context.state,
    ).to_client()


def weighted_average(metrics):
    result = {}
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        valid = [(n, values[key]) for n, values in metrics if key in values and not np.isnan(values[key])]
        total = sum(n for n, _ in valid)
        result[key] = round(sum(n * value for n, value in valid) / total, 4) if total else float("nan")
    return result


class SaveWeightsFedProx(FedProx):
    def __init__(self, num_rounds, batch_size, active_hospitals, training_stage, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_rounds = num_rounds
        self.batch_size = batch_size
        self.active_hospitals = active_hospitals
        self.training_stage = training_stage

    def aggregate_fit(self, server_round, results, failures):
        aggregated, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return aggregated, aggregated_metrics

        global_arrays = parameters_to_ndarrays(aggregated)
        global_weights = format_weights(global_arrays)
        per_hospital_weights = {}
        for _, fit_result in sorted(results, key=lambda item: item[1].metrics.get("center_id", -1)):
            center_id = int(fit_result.metrics.get("center_id", -1))
            name = self.active_hospitals.get(center_id, ALL_HOSPITAL_NAMES.get(center_id, f"Center {center_id}"))
            per_hospital_weights[name] = format_weights(parameters_to_ndarrays(fit_result.parameters))

        if server_round in (1, self.num_rounds):
            print(f"\n--- Round {server_round} weights ---")
            for name, weights in per_hospital_weights.items():
                print(f"{name}: weights={weights['weights_13']} bias={weights['bias_1']}")
            print(f"FedProx global: {global_weights}\n")

        if server_round == self.num_rounds:
            model = HeartDiseaseLogReg(input_dim=13, seed=42)
            set_parameters(model, global_arrays)
            os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
            os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)

            hospital_eval = {}
            test_sets = []
            for center_id, name in self.active_hospitals.items():
                test_set = load_hospital_data(center_id, train=False)
                test_sets.append(test_set)
                loader = DataLoader(test_set, batch_size=self.batch_size, shuffle=False)
                hospital_eval[name] = evaluate_model(model, loader)
                print(f"{name}: {hospital_eval[name]}")
            pooled_loader = DataLoader(ConcatDataset(test_sets), batch_size=self.batch_size, shuffle=False)
            pooled_scores = evaluate_model(model, pooled_loader)
            print(f"Active hospitals pooled test: {pooled_scores}")

            payload = {
                "strategy": "FedProx + DP-SGD",
                "training_stage": self.training_stage,
                "num_rounds": self.num_rounds,
                "proximal_mu": self.proximal_mu,
                "dp": {"target_epsilon": TARGET_EPSILON, "target_delta": TARGET_DELTA, "max_grad_norm": MAX_GRAD_NORM},
                "final_global_weights": global_weights,
                "per_hospital_final_round_weights": per_hospital_weights,
                "evaluation": {"per_hospital_test": hospital_eval, "pooled_test": pooled_scores},
            }
            with open(RESULTS_PATH, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2)
            print(f"Saved model to {CHECKPOINT_PATH}; results to {RESULTS_PATH}")
        return aggregated, aggregated_metrics


def server_fn(context: Context):
    cfg = context.run_config
    rounds = int(cfg.get("num-server-rounds", DEFAULT_ROUNDS))
    mu = float(cfg.get("proximal-mu", DEFAULT_MU))
    batch_size = int(cfg.get("batch-size", DEFAULT_BATCH_SIZE))
    resume = cfg.get("resume-from-checkpoint", False)
    if isinstance(resume, str):
        resume = resume.strip().lower() == "true"

    stage = cfg.get("training-stage", "pretrain")
    active_hospitals = get_active_hospitals(stage)
    model = HeartDiseaseLogReg(input_dim=13, seed=42)
    if resume and os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True))
        print(f"Resuming from checkpoint: {CHECKPOINT_PATH}")
    else:
        print("Starting from initialized model weights.")

    strategy = SaveWeightsFedProx(
        num_rounds=rounds,
        batch_size=batch_size,
        active_hospitals=active_hospitals,
        training_stage=stage,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=len(active_hospitals),
        min_evaluate_clients=len(active_hospitals),
        min_available_clients=len(active_hospitals),
        proximal_mu=mu,
        initial_parameters=ndarrays_to_parameters(get_parameters(model)),
        on_fit_config_fn=lambda server_round: {"server_round": server_round, "proximal_mu": mu},
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=rounds))


client_app = ClientApp(client_fn=client_fn)
server_app = ServerApp(server_fn=server_fn)