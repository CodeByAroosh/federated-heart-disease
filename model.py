import torch
import torch.nn as nn
import numpy as np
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


# Quick sanity check when running `python model.py` directly
if __name__ == "__main__":
    model = HeartDiseaseLogReg(input_dim=13)
    print("Model initialized successfully!")
    print("Initial random weights:", model.linear.weight.data)
    print("Initial random bias:", model.linear.bias.data)
