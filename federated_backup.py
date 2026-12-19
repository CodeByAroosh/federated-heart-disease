import json
import os
import warnings
from collections import OrderedDict

from opacus.accountants import RDPAccountant

import numpy as np
import torch
from torch.utils.data import DataLoader

import flwr as fl
from flwr.client import NumPyClient
from flwr.server import ServerConfig, ServerAppComponents
from flwr.server.strategy import FedProx
from flwr.common import (
    Context,
    ConfigRecord,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

try:
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
except ImportError:
    from flwr.client import ClientApp
    from flwr.server import ServerApp

from flamby.datasets.fed_heart_disease import FedHeartDisease
from model import HeartDiseaseLogReg, train_local, train_local_dp, evaluate_model

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

HOSPITAL_NAMES = {
    0: "Hospital 1 (Cleveland)",
    1: "Hospital 2 (Hungarian)",
    2: "Hospital 3 (Switzerland)",
    3: "Hospital 4 (Long Beach VA)",
}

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
        self.num_rounds = num_rounds
        self.client_state = client_state
        self.accountant_key = f"hospital_{center_id}_dp_accountant"

        saved_accountant = self.client_state.get(self.accountant_key)

        if saved_accountant is not None:
            self.accountant_state = saved_accountant
        else:
            self.accountant_state = ConfigRecord({
                "history_json": "[]",
                "mechanism": "rdp",
            })

        self.local_epochs = local_epochs
        self.lr = lr
        self.proximal_mu = proximal_mu
        self.model = HeartDiseaseLogReg(input_dim=13, seed=42)

        data_path = r"C:\Users\aarus\.codex\federated-heart-disease\data\fed_heart_disease"

        train_dataset = FedHeartDisease(
            center=center_id,
            train=True,
            pooled=False,
            data_path=data_path,
        )

        test_dataset = FedHeartDisease(
            center=center_id,
            train=False,
            pooled=False,
            data_path=data_path,
        )
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)

        global_tensors = [
            p.detach().clone() for p in self.model.parameters()
        ]

        mu = float(config.get("proximal_mu", self.proximal_mu))

        accountant = RDPAccountant()
        accountant.load_state_dict({
            "history": [
                tuple(item)
                for item in json.loads(
                    self.accountant_state["history_json"]
                )
            ],
            "mechanism": self.accountant_state["mechanism"],
        })

        self.model, privacy_info, accountant = train_local_dp(
            self.model,
            self.train_loader,
            epochs=self.local_epochs,
            lr=self.lr,
            mu=mu,
            global_params=global_tensors,
            target_epsilon=3.0,
            target_delta=1e-5,
            max_grad_norm=1.0,
            num_rounds=self.num_rounds,
            accountant=accountant,
        )

        self.accountant_state = ConfigRecord({
            "history_json": json.dumps(accountant.state_dict()["history"]),
            "mechanism": accountant.state_dict()["mechanism"],
        })

        self.client_state[self.accountant_key] = self.accountant_state

        print(
            f"Hospital {self.center_id} DP privacy: "
            f"epsilon={privacy_info['epsilon']:.4f}, "
            f"delta={privacy_info['delta']}"
        )

        return (
            get_parameters(self.model),
            len(self.train_loader.dataset),
            {},
        )

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        metrics = evaluate_model(self.model, self.test_loader)
        loss = 1.0 - (
            metrics["roc_auc"]
            if not np.isnan(metrics["roc_auc"])
            else 0.0
        )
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
        num_rounds=int(cfg.get("num-server-rounds", DEFAULT_ROUNDS)),
        client_state=context.state,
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
    def __init__(self, num_rounds: int, batch_size: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_rounds = num_rounds
        self.batch_size = batch_size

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
                    h_name = HOSPITAL_NAMES.get(cid, f"Center {cid}")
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
                print("\n================ FINAL FEDPROX GLOBAL MODEL RESULTS ================")
                for center_id, name in HOSPITAL_NAMES.items():
                    data_path = r"C:\Users\aarus\.codex\federated-heart-disease\data\fed_heart_disease"
                    test_ds = FedHeartDisease(
                        center=center_id,
                        train=False,
                        pooled=False,
                        data_path=data_path,
                    )
                    test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)
                    scores = evaluate_model(global_model, test_loader)
                    hospital_eval[name] = scores
                    print(f"{name:28s} -> {scores}")

                pooled_ds = FedHeartDisease(
                train=False,
                pooled=True,
                data_path=data_path,
)
                pooled_loader = DataLoader(pooled_ds, batch_size=self.batch_size, shuffle=False)
                pooled_scores = evaluate_model(global_model, pooled_loader)
                print(f"{'All Hospitals (Pooled Test)':28s} -> {pooled_scores}")
                print(f"\nSaved global model to: {model_path}")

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

    initial_model = HeartDiseaseLogReg(input_dim=13, seed=42)
    initial_params = ndarrays_to_parameters(get_parameters(initial_model))

    strategy = SaveWeightsFedProx(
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