import os
import torch
from model import HeartDiseaseLogReg

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "fedprox_global_model.pt")


def load_trained_model(model_path: str = DEFAULT_MODEL_PATH) -> HeartDiseaseLogReg:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No checkpoint found at {model_path}. Run `flwr run . --stream` first."
        )
    model = HeartDiseaseLogReg(input_dim=13)
    state_dict = torch.load(model_path, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_patient(model: HeartDiseaseLogReg, features: list[float]) -> dict:
    if len(features) != 13:
        raise ValueError(f"Expected 13 features, got {len(features)}.")

    x = torch.tensor([features], dtype=torch.float32)
    with torch.no_grad():
        logit = model(x)
        probability = torch.sigmoid(logit).item()

    label = 1 if probability >= 0.5 else 0
    risk_text = "High Risk (1)" if label == 1 else "Low Risk (0)"
    return {
        "logit": round(logit.item(), 4),
        "probability": round(probability, 4),
        "prediction": label,
        "risk_label": risk_text,
    }


if __name__ == "__main__":
    from flamby.datasets.fed_heart_disease import FedHeartDisease

    model = load_trained_model()
    print(f"Loaded model from: {DEFAULT_MODEL_PATH}\n")

    # Test on 10 unseen patients from the pooled FLamby test set
    test_ds = FedHeartDisease(train=False, pooled=True)
    num_to_check = min(10, len(test_ds))
    correct = 0

    print(f"{'Idx':<5} {'Logit':<10} {'Prob':<10} {'Pred':<6} {'True':<6} {'Match'}")
    print("-" * 48)
    for i in range(num_to_check):
        x, y = test_ds[i]
        res = predict_patient(model, x.tolist())
        true_label = int(y.item())
        is_match = res["prediction"] == true_label
        correct += int(is_match)
        status = "YES" if is_match else "NO"
        print(
            f"{i:<5} {res['logit']:<10.4f} {res['probability']*100:<9.2f}% "
            f"{res['prediction']:<6} {true_label:<6} {status}"
        )

    print("-" * 48)
    print(f"Sample Accuracy: {correct}/{num_to_check} ({correct / num_to_check:.1%})")

