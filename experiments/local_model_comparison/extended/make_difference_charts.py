from pathlib import Path
import csv
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "difference_charts"
OUT.mkdir(parents=True, exist_ok=True)
with (HERE / "results" / "differences.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
hospitals = ["Cleveland", "Hungary", "Switzerland", "VA"]
models = ["XGBoost", "CatBoost", "Random Forest", "SVM"]
metrics = {"roc_auc": "ROC-AUC", "recall": "Recall", "f1": "F1-score",
           "accuracy": "Accuracy", "precision": "Precision"}
values = {}
for row in rows:
    raw = row["difference_from_recorded_logistic"].strip()
    values[row["hospital"], row["model"], row["metric"]] = float(raw) * 100 if raw else None

def color(v, limit):
    if v is None:
        return "#e5e7eb"
    strength = min(abs(v) / limit, 1) if limit else 0
    end = (22, 122, 93) if v >= 0 else (180, 55, 55)
    start = (248, 250, 252)
    return "#" + "".join(f"{round(a + (b-a)*strength):02x}" for a,b in zip(start,end))

for metric, title in metrics.items():
    present = [abs(v) for (h,m,k),v in values.items() if k == metric and v is not None]
    limit = max(present, default=1) or 1
    limit = round(limit + 0.0499999, 1)
    w,h = 850, 425
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         '<g font-family="Arial, sans-serif" fill="#172033">',
         f'<text x="22" y="32" font-size="23" font-weight="bold">{escape(title)} difference vs Logistic Regression</text>',
         '<text x="22" y="55" font-size="14">Percentage points (model score minus Logistic Regression)</text>']
    for j, model in enumerate(models):
        s.append(f'<text x="{210+j*155+74}" y="91" text-anchor="middle" font-size="14" font-weight="bold">{escape(model)}</text>')
    for i, hospital in enumerate(hospitals):
        y = 103+i*52
        s.append(f'<text x="22" y="{y+29}" font-size="15" font-weight="bold">{escape(hospital)}</text>')
        for j, model in enumerate(models):
            x = 210+j*155
            v = values.get((hospital,model,metric))
            fill = color(v,limit)
            label = "N/A" if v is None else ("0.0" if abs(v)<0.05 else f"{v:+.1f}")
            ink = "#ffffff" if v is not None and abs(v)/limit > 0.65 else "#172033"
            s.append(f'<rect x="{x}" y="{y}" width="148" height="46" rx="4" fill="{fill}"/>')
            s.append(f'<text x="{x+74}" y="{y+29}" text-anchor="middle" font-size="16" fill="{ink}">{label}</text>')
    s.append('<text x="22" y="341" font-size="13">Color scale for this metric</text>')
    for j in range(101):
        v = -limit + 2*limit*j/100
        s.append(f'<rect x="{210+j*4.6:.1f}" y="327" width="4.8" height="15" fill="{color(v,limit)}"/>')
    s.extend([f'<text x="210" y="359" font-size="12">−{limit:.1f}</text>',
              '<text x="440" y="359" text-anchor="middle" font-size="12">0</text>',
              f'<text x="674" y="359" text-anchor="end" font-size="12">+{limit:.1f}</text>',
              '<text x="22" y="391" font-size="12">Green = higher · Red = lower · Grey = unavailable. Each chart uses its own scale.</text>',
              '<text x="22" y="410" font-size="12">Exploratory comparison. Logistic accuracy and precision were reconstructed.</text>',
              '</g></svg>'])
    (OUT / f"{metric}_difference.svg").write_text("\n".join(s), encoding="utf-8")
print("Saved five difference heatmaps to", OUT)
