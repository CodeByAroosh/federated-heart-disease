from pathlib import Path
import argparse
import csv
import json
import re

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NAMES = ["Cleveland", "Hungary", "Switzerland", "VA"]

def export():
    import numpy as np
    from flamby.datasets.fed_heart_disease import FedHeartDisease
    data = {}
    expected = [(199,104),(172,89),(30,16),(85,45)]
    for c in range(4):
        for train in (True, False):
            ds = FedHeartDisease(center=c, train=train, pooled=False)
            split = "train" if train else "test"
            if len(ds) != expected[c][0 if train else 1]:
                raise ValueError(f"Unexpected split size for {c} {split}: {len(ds)}")
            rows = [ds[i] for i in range(len(ds))]
            x = np.stack([a.detach().cpu().numpy() for a,b in rows])
            y = np.array([b.item() for a,b in rows], dtype=int)
            if x.shape[1] != 13 or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
                raise ValueError("Invalid features or labels")
            data[f"h{c}_{split}_x"] = x
            data[f"h{c}_{split}_y"] = y
    np.savez_compressed(HERE / "hospital_splits.npz", **data)
    print("Exported hospital splits.")

def compare():
    import numpy as np
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score, recall_score, f1_score, accuracy_score, precision_score
    data = np.load(HERE / "hospital_splits.npz", allow_pickle=False)
    notes = (ROOT / "project_notes.txt").read_text(encoding="utf-8-sig")
    baseline = []
    for c in range(4):
        heading = f"HOSPITAL {c+1} ("
        section = notes.split(heading, 1)[1]
        row = next(line for line in section.splitlines() if line.strip().startswith("After training"))
        values = [part.strip() for part in row.split("|")][1:]
        if len(values) != 3:
            raise ValueError(f"Invalid baseline metrics {c+1}")
        baseline.append(tuple(map(float, values)))
    results = []
    for c, name in enumerate(NAMES):
        x,y = data[f"h{c}_train_x"], data[f"h{c}_train_y"]
        xt,yt = data[f"h{c}_test_x"], data[f"h{c}_test_y"]
        # Native API supports the single-class Switzerland training split.
        params = dict(objective="binary:logistic", eval_metric="logloss",
            base_score=0.5, max_depth=2, eta=0.05, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.0, seed=42, nthread=1)
        model = xgb.train(params, xgb.DMatrix(x, label=y), num_boost_round=100)
        p = model.predict(xgb.DMatrix(xt))
        pred = (p >= 0.5).astype(int)
        auc = float(roc_auc_score(yt,p)) if len(np.unique(yt)) > 1 else None
        lr_auc,lr_recall,lr_f1 = baseline[c]
        results.append(dict(hospital=name, model="Logistic Regression (recorded)",
            train=len(y), test=len(yt), roc_auc=lr_auc, recall=lr_recall, f1=lr_f1,
            accuracy=None, precision=None))
        results.append(dict(hospital=name, model="XGBoost", train=len(y), test=len(yt),
            roc_auc=auc, recall=float(recall_score(yt,pred,zero_division=0)),
            f1=float(f1_score(yt,pred,zero_division=0)),
            accuracy=float(accuracy_score(yt,pred)),
            precision=float(precision_score(yt,pred,zero_division=0))))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (out / "metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    for r in results:
        print(r)
    print("Results:", out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export","compare"])
    args = parser.parse_args()
    export() if args.action == "export" else compare()



