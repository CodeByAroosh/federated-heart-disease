from pathlib import Path
import argparse
import csv
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
NAMES = ["Cleveland", "Hungary", "Switzerland", "VA"]
MODELS = ["CatBoost", "TabPFN", "Random Forest", "SVM"]

def run(name):
    data = np.load(HERE.parent / "hospital_splits.npz", allow_pickle=False)
    OUT.mkdir(exist_ok=True)
    rows = []
    for i, hospital in enumerate(NAMES):
        x, y = data[f"h{i}_train_x"], data[f"h{i}_train_y"]
        xt, yt = data[f"h{i}_test_x"], data[f"h{i}_test_y"]
        row = dict(hospital=hospital, model=name, train=len(y), test=len(yt),
                   roc_auc=None, recall=None, f1=None, accuracy=None, precision=None,
                   status="ok", note="")
        if len(np.unique(y)) < 2:
            row.update(status="not_trained", note="Training split contains only one class.")
            rows.append(row)
            continue
        if name == "CatBoost":
            from catboost import CatBoostClassifier
            model = CatBoostClassifier(iterations=200, depth=3, learning_rate=0.05,
                loss_function="Logloss", random_seed=42, thread_count=1,
                verbose=False, allow_writing_files=False)
        elif name == "Random Forest":
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                random_state=42, n_jobs=1)
        elif name == "SVM":
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC
            model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0,
                gamma="scale", probability=True, random_state=42))
        elif name == "TabPFN":
            from tabpfn import TabPFNClassifier
            model = TabPFNClassifier(device="cpu", random_state=42)
        else:
            raise ValueError(name)
        model.fit(x, y)
        p = model.predict_proba(xt)[:, 1]
        pred = (p >= 0.5).astype(int)
        row.update(roc_auc=float(roc_auc_score(yt, p)) if len(np.unique(yt)) > 1 else None,
                   recall=float(recall_score(yt, pred, zero_division=0)),
                   f1=float(f1_score(yt, pred, zero_division=0)),
                   accuracy=float(accuracy_score(yt, pred)),
                   precision=float(precision_score(yt, pred, zero_division=0)))
        rows.append(row)
    filename = name.lower().replace(" ", "_")
    (OUT / f"{filename}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(row, flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    run(p.parse_args().model)
