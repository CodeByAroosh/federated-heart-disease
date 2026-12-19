import torch
import torch.nn as nn
import numpy as np
import math
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    roc_auc_score,
    recall_score,
    f1_score,
)

class HeartDiseaseLogReg(nn.Module):
    """
    Logistic Regression model for FLamby Fed-Heart-Disease.
    Takes 16 patient features and outputs a probability (0 to 1) of heart disease.
    """
    def __init__(self, input_dim: int = 13, seed: int = 42):
        super().__init__()
        # Set seed so teammates can reproduce the exact same initial random weights if needed
        torch.manual_seed(seed)

        # Single linear layer: 16 feature weights + 1 bias = 17 learnable parameters
        # PyTorch automatically initializes these weights randomly
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Outputs raw scores (logits); sigmoid is applied during loss/prediction
        return self.linear(x)


def train_local(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    epochs: int = 10,
    lr: float = 0.01,
    device: str = "cpu",
    mu: float = 0.0,
    global_params: list | None = None,
) -> nn.Module:
    """
    Trains the model locally on a single hospital's dataset using Gradient Descent.
    When `mu > 0` and `global_params` is provided, adds the FedProx proximal
    regularization term: (mu / 2) * ||w - w_global||^2.
    """
    model.to(device)
    model.train()

    # Binary Cross-Entropy with Logits is the standard loss function for Logistic Regression
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # Keep a frozen copy of the global round weights on the right device for FedProx
    frozen_global = None
    if mu > 0.0 and global_params is not None:
        frozen_global = [p.detach().clone().to(device) for p in global_params]

    for _ in range(epochs):
        for features, labels in train_loader:
            features = features.to(device).float()
            labels = labels.to(device).float().view(-1, 1)

            optimizer.zero_grad()             # 1. Clear old gradients
            logits = model(features)          # 2. Forward pass (make predictions)
            loss = criterion(logits, labels)  # 3. Calculate error

            # 4. Add FedProx proximal penalty if running federated training
            if frozen_global is not None:
                prox_term = 0.0
                for local_w, global_w in zip(model.parameters(), frozen_global):
                    prox_term = prox_term + torch.sum((local_w - global_w) ** 2)
                loss = loss + (mu / 2.0) * prox_term

            loss.backward()                   # 5. Backpropagation (compute weight adjustments)
            optimizer.step()                  # 6. Update the 14 weights

    return model


def evaluate_model(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> dict:
    """
    Evaluates the model on test data and returns Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
    """
    model.to(device)
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device).float()
            logits = model(features)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()

            all_probs.extend(probs)
            all_labels.extend(labels.numpy().flatten())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds = (all_probs >= 0.5).astype(int)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float("nan")

    accuracy = accuracy_score(all_labels, preds)
    precision = precision_score(all_labels, preds, zero_division=0)
    recall = recall_score(all_labels, preds, zero_division=0)
    f1 = f1_score(all_labels, preds, zero_division=0)

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
    }


def _noise_multiplier_with_existing_history(
    accountant: RDPAccountant,
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    steps: int,
) -> float:
    """Choose sigma so prior spend plus the remaining schedule meets the budget."""
    def projected_epsilon(sigma: float) -> float:
        probe = RDPAccountant()
        probe.load_state_dict(accountant.state_dict())
        probe.history.append((sigma, sample_rate, steps))
        return probe.get_epsilon(delta=target_delta)

    low, high = 0.0, 1.0
    while projected_epsilon(high) > target_epsilon:
        high *= 2.0
        if high > 1e6:
            raise ValueError("Existing privacy spend leaves no practical noise level for the remaining schedule.")
    for _ in range(60):
        mid = (low + high) / 2.0
        if projected_epsilon(mid) <= target_epsilon:
            high = mid
        else:
            low = mid
    return high
def train_local_dp(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    epochs: int = 15,
    lr: float = 0.01,
    device: str = "cpu",
    mu: float = 0.1,
    global_params: list | None = None,
    target_epsilon: float = 3.0,
    target_delta: float = 1e-5,
    max_grad_norm: float = 1.0,
    num_rounds: int = 10,
    accountant=None,
    current_round: int = 1,
):
    """
    Patient-level DP-SGD training for one hospital.

    Uses Poisson sampling, per-example gradient clipping,
    Gaussian noise and an RDP privacy accountant.

    IMPORTANT:
    Pass the SAME accountant object to this function
    in every federated round for this hospital.
    """

    if accountant is None:
        accountant = RDPAccountant()

    model.to(device)
    model.train()

    dataset = train_loader.dataset
    n = len(dataset)

    if n == 0:
        raise ValueError("Training dataset is empty.")

    batch_size = train_loader.batch_size or 16

    if not 0 < target_delta < 1:
        raise ValueError("target_delta must be between 0 and 1.")

    if target_epsilon <= 0 or max_grad_norm <= 0:
        raise ValueError("Epsilon and clipping norm must be positive.")

    # Poisson sampling probability
    sample_rate = min(batch_size / n, 1.0)

    # Include prior accountant history and only rounds still planned in this run.
    steps_per_epoch = math.ceil(1.0 / sample_rate)
    steps_per_round = epochs * steps_per_epoch
    if not 1 <= current_round <= num_rounds:
        raise ValueError(f"current_round must be in [1, {num_rounds}], got {current_round}.")
    remaining_steps = steps_per_round * (num_rounds - current_round + 1)
    noise_multiplier = _noise_multiplier_with_existing_history(
        accountant, target_epsilon, target_delta, sample_rate, remaining_steps
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    parameters = list(model.parameters())

    # Frozen global parameters for FedProx
    frozen_global = None

    if mu > 0 and global_params is not None:
        frozen_global = [
            p.detach().clone().to(device)
            for p in global_params
        ]

    for epoch in range(epochs):

        for step in range(steps_per_epoch):

            optimizer.zero_grad(set_to_none=True)

            # Independent Bernoulli sampling of each patient
            selected = torch.rand(n) < sample_rate
            indices = torch.where(selected)[0].tolist()

            # Sum of clipped per-patient gradients
            accumulated_grads = [
                torch.zeros_like(p)
                for p in parameters
            ]

            for idx in indices:

                features, labels = dataset[idx]

                features = torch.as_tensor(
                    features, device=device
                ).float()

                labels = torch.as_tensor(
                    labels, device=device
                ).float().reshape(1, 1)

                if features.ndim == 1:
                    features = features.unsqueeze(0)

                logits = model(features)
                loss = criterion(logits, labels)

                # Calculate this patient's gradients
                per_sample_grads = torch.autograd.grad(
                    loss,
                    parameters,
                )

                # Calculate global L2 norm across all parameters
                grad_norm = torch.sqrt(
                    sum(
                        torch.sum(g.detach() ** 2)
                        for g in per_sample_grads
                    )
                )

                # Clip this patient's gradients
                clip_factor = min(
                    1.0,
                    max_grad_norm / (grad_norm.item() + 1e-6),
                )

                for accumulated, grad in zip(
                    accumulated_grads, per_sample_grads
                ):
                    accumulated.add_(grad.detach(), alpha=clip_factor)

            # Add Gaussian noise and normalize by EXPECTED batch size
            expected_batch_size = sample_rate * n

            for p, accumulated in zip(
                parameters, accumulated_grads
            ):

                noise = torch.randn_like(accumulated) * (
                    noise_multiplier * max_grad_norm
                )

                p.grad = (
                    accumulated + noise
                ) / expected_batch_size

            # Add the FedProx gradient separately.
            # The proximal term depends on the global model,
            # not on an individual patient's record.
            if frozen_global is not None:

                for p, global_p in zip(parameters, frozen_global):

                    if p.grad is None:
                        p.grad = torch.zeros_like(p)

                    p.grad.add_(mu * (p.detach() - global_p))

            optimizer.step()

            # Record this Poisson-sampled DP-SGD step
            accountant.step(
                noise_multiplier=noise_multiplier,
                sample_rate=sample_rate,
            )

    epsilon_spent = accountant.get_epsilon(delta=target_delta)

    privacy_info = {
        "epsilon": float(epsilon_spent),
        "delta": float(target_delta),
        "noise_multiplier": float(noise_multiplier),
        "max_grad_norm": float(max_grad_norm),
        "sample_rate": float(sample_rate),
        "steps_this_call": int(steps_per_round),
        "remaining_planned_steps": int(remaining_steps),
    }

    return model, privacy_info, accountant

# Quick sanity check when running `python model.py` directly
if __name__ == "__main__":
    model = HeartDiseaseLogReg(input_dim=13)
    print("Model initialized successfully!")
    print("Initial random weights:", model.linear.weight.data)
    print("Initial random bias:", model.linear.bias.data)