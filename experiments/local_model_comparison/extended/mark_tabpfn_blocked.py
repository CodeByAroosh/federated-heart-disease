from pathlib import Path
import json
p = Path(__file__).resolve().parent / "results"
p.mkdir(exist_ok=True)
rows = [dict(hospital=h, model="TabPFN", train=n, test=t,
             roc_auc=None, recall=None, f1=None, accuracy=None, precision=None,
             status="blocked" if h != "Switzerland" else "not_trained",
             note="Model weights require license acceptance." if h != "Switzerland" else "Training split contains only one class.")
        for h,n,t in [("Cleveland",199,104),("Hungary",172,89),("Switzerland",30,16),("VA",85,45)]]
(p / "tabpfn.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
