from pathlib import Path
import csv
import json
from xml.sax.saxutils import escape

out = Path(__file__).resolve().parent / "results"
rows = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
by_hospital = {}
for row in rows:
    by_hospital.setdefault(row["hospital"], {})[row["model"]] = row
metrics = ("roc_auc", "recall", "f1")
with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["hospital", "metric", "logistic_recorded", "xgboost", "xgboost_minus_logistic"])
    for hospital, models in by_hospital.items():
        for metric in metrics:
            a = models["Logistic Regression (recorded)"][metric]
            b = models["XGBoost"][metric]
            writer.writerow([hospital, metric, a, b, round(b-a, 4) if a is not None and b is not None else ""])
for metric in metrics:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="660" height="360" viewBox="0 0 660 360">',
           '<rect width="660" height="360" fill="white"/>',
           f'<text x="20" y="28" font-size="19">{metric.upper()} by hospital</text>',
           '<text x="20" y="48" font-size="12" fill="#376aa0">Blue: recorded logistic</text>',
           '<text x="210" y="48" font-size="12" fill="#d47725">Orange: XGBoost</text>']
    for i, (hospital, models) in enumerate(by_hospital.items()):
        y = 70 + 70*i
        svg.append(f'<text x="15" y="{y+20}" font-size="14">{escape(hospital)}</text>')
        for j, (model, color) in enumerate((("Logistic Regression (recorded)", "#376aa0"), ("XGBoost", "#d47725"))):
            val = models[model][metric]
            if val is None:
                continue
            yy = y + 25*j
            svg.append(f'<rect x="130" y="{yy}" width="{440*val:.1f}" height="19" fill="{color}"/>')
            svg.append(f'<text x="{135+440*val:.1f}" y="{yy+15}" font-size="12">{val:.4f}</text>')
    svg.append('</svg>')
    (out / f"{metric}.svg").write_text("\n".join(svg), encoding="utf-8")
print("Comparison CSV and SVG charts saved.")
