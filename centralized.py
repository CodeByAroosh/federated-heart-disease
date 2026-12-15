import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np

from torch.utils.data import DataLoader
from flamby.datasets.fed_heart_disease import FedHeartDisease

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

import os
import random


# ---------------------------------------
# 1. REPRODUCIBILITY
# ---------------------------------------

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ---------------------------------------
# 2. CONFIGURATION
# ---------------------------------------

BATCH_SIZE = 32
LEARNING_RATE = 0.01
EPOCHS = 100

DEVICE = torch.device("cpu")

print("\nCENTRALIZED HEART DISEASE AI")
print("--------------------------------")

print("Device:", DEVICE)


# ---------------------------------------
# 3. LOAD DATA FROM ALL FOUR HOSPITALS
# ---------------------------------------

print("\nLoading hospital datasets...")

# pooled=True combines all four hospitals
train_dataset = FedHeartDisease(
    train=True,
    pooled=True
)

test_dataset = FedHeartDisease(
    train=False,
    pooled=True
)

print("Total training samples:", len(train_dataset))
print("Total testing samples:", len(test_dataset))

# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------------------------------
# 4. CENTRALIZED LOGISTIC REGRESSION MODEL
# ---------------------------------------

class HeartDiseaseModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.linear = nn.Linear(13, 1)

    def forward(self, x):

        return self.linear(x)


model = HeartDiseaseModel().to(DEVICE)

print("\nCentralized model created successfully.")


# ---------------------------------------
# 5. LOSS FUNCTION AND OPTIMIZER
# ---------------------------------------

criterion = nn.BCEWithLogitsLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE
)


# ---------------------------------------
# 6. TRAINING
# ---------------------------------------

print("\nStarting centralized training...")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for X, y in train_loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE).float()

        optimizer.zero_grad()

        outputs = model(X)

        loss = criterion(outputs, y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f}"
        )


# ---------------------------------------
# 7. EVALUATION
# ---------------------------------------

print("\nEvaluating centralized model...")

model.eval()

all_predictions = []
all_labels = []
all_probabilities = []

with torch.no_grad():

    for X, y in test_loader:

        X = X.to(DEVICE)

        outputs = model(X)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).int()

        all_predictions.extend(
            predictions.cpu().numpy().flatten()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().flatten()
        )

        all_labels.extend(
            y.numpy().flatten()
        )


# ---------------------------------------
# 8. PERFORMANCE METRICS
# ---------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

auc = roc_auc_score(
    all_labels,
    all_probabilities
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)


# ---------------------------------------
# 9. DISPLAY RESULTS
# ---------------------------------------

print("\n================================")
print("CENTRALIZED AI RESULTS")
print("================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {auc:.4f}")

print("\nConfusion Matrix:")
print(cm)


# ---------------------------------------
# 10. SAVE MODEL AND RESULTS
# ---------------------------------------

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/centralized_model.pth"
)

results = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": auc
}

import pandas as pd

pd.DataFrame([results]).to_csv(
    "results/centralized_results.csv",
    index=False
)

print("\nModel saved successfully.")
print("Results saved successfully.")

print("\nCENTRALIZED TRAINING COMPLETED!")