import sys
import os
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flamby.datasets.fed_heart_disease import FedHeartDisease
from model import HeartDiseaseLogReg, train_local, evaluate_model


def main():
    # Hospital 3 = center 2 = Switzerland
    print("Loading Hospital 3 (Switzerland) data from FLamby...")

    train_dataset = FedHeartDisease(center=2, train=True, pooled=False)
    test_dataset = FedHeartDisease(center=2, train=False, pooled=False)

    print(f"Hospital 3 (Switzerland) -> Train patients: {len(train_dataset)}, Test patients: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    model = HeartDiseaseLogReg(input_dim=13, seed=42)

    initial_metrics = evaluate_model(model, test_loader)
    print(f"Before training (Random Weights) -> {initial_metrics}")

    print("\nTraining Logistic Regression on Hospital 3 (Switzerland)...")
    model = train_local(model, train_loader, epochs=50, lr=0.01)

    final_metrics = evaluate_model(model, test_loader)
    print(f"After training (Hospital 3 - Switzerland) -> {final_metrics}")


if __name__ == "__main__":
    main()