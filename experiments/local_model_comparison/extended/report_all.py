from pathlib import Path
import csv
import json
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
base = json.loads((HERE.parent / "results" / "metrics.json").read_text(encoding="utf-8"))
for row in base:
    row.setdefault("status", "ok")
    row.setdefault("note", "")
rows = list(base)
for path in sorted(OUT.glob("*.json")):
    if path.name == "all_metrics.json":
        continue
    rows.extend(r for r in json.loads(path.read_text(encoding="utf-8")) if r.get("model") in {"CatBoost", "Random Forest", "SVM"})
# Reconstruct threshold metrics only when the recorded rounded recall and F1
# uniquely determine an integer confusion matrix on the saved test labels.
import numpy as np
with np.load(HERE.parent / "hospital_splits.npz", allow_pickle=False) as data:
    for i, hospital in enumerate(["Cleveland", "Hungary", "Switzerland", "VA"]):
        row = next(r for r in rows if r["hospital"] == hospital and r["model"] == "Logistic Regression (recorded)")
        y = data[f"h{i}_test_y"]
        pos = int(y.sum())
        neg = len(y) - pos
        candidates = [(tp, fp) for tp in range(pos + 1) for fp in range(neg + 1)
                      if pos and round(tp / pos, 4) == row["recall"]
                      and pos + tp + fp and round(2 * tp / (pos + tp + fp), 4) == row["f1"]]
        if len(candidates) != 1:
            row["note"] = "Accuracy and precision cannot be uniquely reconstructed."
            continue
        tp, fp = candidates[0]
        row["accuracy"] = (tp + neg - fp) / len(y)
        row["precision"] = tp / (tp + fp) if tp + fp else 0.0
        row["note"] = "Accuracy and precision reconstructed from rounded recall/F1 and saved test labels; assumes identical historical test split."

names = ["Logistic Regression (recorded)", "XGBoost", "CatBoost", "Random Forest", "SVM"]
hospitals = ["Cleveland", "Hungary", "Switzerland", "VA"]
rows.sort(key=lambda r: (hospitals.index(r["hospital"]), names.index(r["model"])))
fields = ["hospital", "model", "train", "test", "roc_auc", "recall", "f1", "accuracy", "precision", "status", "note"]
with (OUT / "all_metrics.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
(OUT / "all_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
with (OUT / "differences.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["hospital", "model", "metric", "difference_from_recorded_logistic"])
    for h in hospitals:
        group = [r for r in rows if r["hospital"] == h]
        lr = next(r for r in group if r["model"] == names[0])
        for r in group:
            if r["model"] == names[0]:
                continue
            for m in ("roc_auc", "recall", "f1", "accuracy", "precision"):
                a,b = lr.get(m),r.get(m)
                w.writerow([h,r["model"],m,round(b-a,4) if a is not None and b is not None else ""])
colors = ["#376aa0","#d47725","#27936d","#8b62b0","#b04c62","#607d8b"]
for m in ("roc_auc", "recall", "f1", "accuracy", "precision"):
    height = 4*(len(names)*23+35)+65
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}">',
           f'<rect width="720" height="{height}" fill="white"/>',
           f'<text x="18" y="28" font-size="20">{m.upper()} by hospital</text>',
           '<text x="18" y="48" font-size="12">Scores from 0 to 1. Missing values shown as N/A.</text>']
    y = 68
    for h in hospitals:
        svg.append(f'<text x="18" y="{y+14}" font-size="15" font-weight="bold">{escape(h)}</text>')
        y += 22
        for j, name in enumerate(names):
            r = next((r for r in rows if r["hospital"] == h and r["model"] == name), None)
            v = r.get(m) if r else None
            svg.append(f'<text x="25" y="{y+15}" font-size="12">{escape("Logistic Regression" if name == names[0] else name)}</text>')
            if v is None:
                svg.append(f'<text x="265" y="{y+15}" font-size="12">N/A</text>')
            else:
                svg.append(f'<rect x="265" y="{y}" width="{365*v:.1f}" height="17" fill="{colors[j]}"/>')
                svg.append(f'<text x="{270+365*v:.1f}" y="{y+14}" font-size="12">{v:.4f}</text>')
            y += 23
        y += 13
    svg.append("</svg>")
    (OUT / f"{m}.svg").write_text("\n".join(svg), encoding="utf-8")
print("Combined CSV, JSON, differences and charts saved.")




