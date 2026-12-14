import sys
import os
import torch
from torch.utils.data import DataLoader

# Add the root project folder to Python's path so we can import from model.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flamby.datasets.fed_heart_disease import FedHeartDisease
from model import HeartDiseaseLogReg, train_local, evaluate_model


def main():
    # 1. Load Hospital 2 (center=1 -> Hungary dataset in FLamby)
    # FLamby automatically downloads and preprocesses the 16 features the first time you run this
    print("Loading Hospital 2 (Hungarian) data from FLamby...")
    train_dataset = FedHeartDisease(center=1, train=True, pooled=False)
    test_dataset = FedHeartDisease(center=1, train=False, pooled=False)

    print(f"Hospital 2 -> Train patients: {len(train_dataset)}, Test patients: {len(test_dataset)}")

    # 1. Load Hospital 1 (center=0 -> Cleveland dataset in FLamby)
    # FLamby automatically downloads and preprocesses the 16 features the first time you run this
    print("Loading Hospital 1 (Cleveland) data from FLamby...")
    train_dataset = FedHeartDisease(center=0, train=True, pooled=False)
    test_dataset = FedHeartDisease(center=0, train=False, pooled=False)

    print(f"Hospital 1 -> Train patients: {len(train_dataset)}, Test patients: {len(test_dataset)}")

    # Wrap datasets in PyTorch DataLoaders so we can feed batches into our model
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 2. Initialize a fresh Logistic Regression model (16 features -> 1 output)
    model = HeartDiseaseLogReg(input_dim=13, seed=42)

    # Grade the untrained model first so you can prove it actually learned!
    initial_metrics = evaluate_model(model, test_loader)
    print(f"Before training (Random Weights) -> {initial_metrics}")

    # 3. Train the model locally on Hospital 2's patient rows
    print("\nTraining Logistic Regression on Hospital 2...")
    model = train_local(model, train_loader, epochs=50, lr=0.01)

    # 4. Evaluate on Hospital 2's test patients
    final_metrics = evaluate_model(model, test_loader)
    print(f"After training  (Hospital 2)     -> {final_metrics}")


if __name__ == "__main__":
    main()