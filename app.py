"""Demo dashboard for the Federated Heart-Disease project (HC-07).

Put this file in the project root (next to model.py and federated.py), then run:
    pip install streamlit
    streamlit run app.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
sys.path.append(str(ROOT))

# Same names federated.py uses, so the JSON keys match.
HOSPITALS = [
    "Hospital 1 (Cleveland)",
    "Hospital 2 (Hungarian)",
    "Hospital 3 (Switzerland)",
    "Hospital 4 (Long Beach VA)",
]

# Local-only model scores, copied from project_notes.txt ("After training" rows).
LOCAL_ONLY = {
    HOSPITALS[0]: {"roc_auc": 0.8434, "recall": 0.7083, "f1": 0.7158},
    HOSPITALS[1]: {"roc_auc": 0.8609, "recall": 0.7273, "f1": 0.6857},
    HOSPITALS[2]: {"roc_auc": 0.9333, "recall": 0.8000, "f1": 0.8889},
    HOSPITALS[3]: {"roc_auc": 0.6457, "recall": 0.8571, "f1": 0.8451},
}

METRIC_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                "f1": "F1", "roc_auc": "ROC-AUC"}

st.set_page_config(page_title="Federated Heart-Disease Network", layout="wide")


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def load_centralized():
    try:
        row = pd.read_csv(RESULTS / "centralized_results.csv").iloc[0].to_dict()
        row["f1"] = row.pop("f1_score", row.get("f1"))
        return row
    except Exception:
        return None


def flwr_command():
    exe = shutil.which("flwr")
    if exe:
        return [exe, "run", ".", "--stream"]
    scripts = Path(sys.executable).parent
    for name in ("flwr.exe", "flwr"):
        if (scripts / name).exists():
            return [str(scripts / name), "run", ".", "--stream"]
    return None


@st.cache_resource
def load_model():
    import torch
    from model import HeartDiseaseLogReg
    m = HeartDiseaseLogReg(input_dim=13, seed=42)
    m.load_state_dict(torch.load(MODELS / "fedprox_global_model.pt", map_location="cpu"))
    m.eval()
    return m


@st.cache_resource
def load_test_set(center):
    from flamby.datasets.fed_heart_disease import FedHeartDisease
    return FedHeartDisease(center=center, train=False, pooled=False)


st.title("Privacy-Preserving Federated Healthcare Intelligence Network")
st.caption("HC-07 · Four simulated hospitals train one heart-disease model together without sharing patient records.")

fed = load_json(RESULTS / "fedprox_results.json")
cen = load_centralized()

tab_idea, tab_run, tab_res, tab_w, tab_try, tab_sec = st.tabs(
    ["1 · How it works", "2 · Run training", "3 · Results", "4 · What is shared", "5 · Try a patient", "6 · Security"]
)

# ---------------------------------------------------------------- 1. how it works
with tab_idea:
    c1, c2, c3 = st.columns(3)
    c1.metric("Hospitals", "4")
    c2.metric("Numbers sent per hospital per round", "14")
    c3.metric("Patient records shared", "0")
    st.graphviz_chart(
        """
        digraph G {
          rankdir=TB; bgcolor="transparent";
          node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12];
          S [label="Central server\\nglobal model + FedProx", fillcolor="#1F3A5F", fontcolor="white"];
          H1 [label="Hospital 1\\nCleveland", fillcolor="#E6F4F1"];
          H2 [label="Hospital 2\\nHungary", fillcolor="#E6F4F1"];
          H3 [label="Hospital 3\\nSwitzerland", fillcolor="#E6F4F1"];
          H4 [label="Hospital 4\\nVA Long Beach", fillcolor="#E6F4F1"];
          S -> H1 [dir=both, label="weights only"];
          S -> H2 [dir=both, label="weights only"];
          S -> H3 [dir=both, label="weights only"];
          S -> H4 [dir=both, label="weights only"];
        }
        """
    )
    st.markdown(
        "**One round:** the server sends the global weights down → each hospital trains on its own patients → "
        "each hospital sends back only its updated weights → the server averages them (FedProx). Repeat."
    )

# ---------------------------------------------------------------- 3. results
with tab_res:
    if not fed:
        st.info("No results yet. Run training in tab 2 first (expects results/fedprox_results.json).")
    else:
        ev = fed.get("evaluation", {})
        per_h = ev.get("per_hospital_test", {})
        pooled = ev.get("pooled_test", {})

        st.subheader("Does collaboration help?")
        a, b, c = st.columns(3)
        a.metric("Federated model ROC-AUC (all hospitals)", f"{pooled.get('roc_auc', float('nan')):.3f}")
        if cen:
            b.metric("Centralized model ROC-AUC (data pooled)", f"{cen['roc_auc']:.3f}")
            c.metric("Gap to centralized", f"{pooled.get('roc_auc', 0) - cen['roc_auc']:+.3f}")
        st.caption("Centralized needs every patient record in one place. Federated gets close without moving any.")

        chart = pd.DataFrame(
            {
                "Local-only model": [LOCAL_ONLY[h]["roc_auc"] for h in HOSPITALS],
                "Federated (FedProx) model": [per_h.get(h, {}).get("roc_auc", float("nan")) for h in HOSPITALS],
            },
            index=HOSPITALS,
        )
        st.subheader("ROC-AUC on each hospital's own test patients")
        st.bar_chart(chart)

        rows = {h: per_h.get(h, {}) for h in HOSPITALS}
        rows["All hospitals, federated"] = pooled
        if cen:
            rows["All hospitals, centralized"] = cen
        table = pd.DataFrame(rows).T[list(METRIC_NAMES)].rename(columns=METRIC_NAMES).round(3)
        st.subheader("All scores")
        st.dataframe(table)
        st.caption(f"Strategy: {fed.get('strategy')} · rounds: {fed.get('num_rounds')} · proximal mu: {fed.get('proximal_mu')}")

# ---------------------------------------------------------------- 4. what is shared
with tab_w:
    if not fed:
        st.info("Run training first.")
    else:
        st.write("These 14 numbers (13 feature weights + 1 bias) are **all** a hospital sends. No patient rows leave the hospital.")
        rows = {}
        for name, w in fed.get("per_hospital_final_round_weights", {}).items():
            rows[name] = w["weights_13"] + [w["bias_1"]]
        g = fed.get("final_global_weights")
        if g:
            rows["Global model"] = g["weights_13"] + [g["bias_1"]]
        df = pd.DataFrame(rows, index=[f"Feature {i}" for i in range(1, 14)] + ["Bias"]).round(4)
        st.dataframe(df)
        st.caption("Each hospital's column = what it sent in the final round. The global model is their average.")

# ---------------------------------------------------------------- 5. try a patient
with tab_try:
    st.write("Pick a real test patient from one hospital and see what the federated model predicts.")
    try:
        import torch

        model = load_model()
        h = st.selectbox("Hospital", range(4), format_func=lambda i: HOSPITALS[i])
        ds = load_test_set(h)
        idx = st.slider("Patient number in this hospital's test set", 0, len(ds) - 1, 0)
        x, y = ds[idx]
        with torch.no_grad():
            p = torch.sigmoid(model(x.float().unsqueeze(0))).item()
        c1, c2 = st.columns(2)
        c1.metric("Predicted heart-disease risk", f"{p:.0%}")
        c2.metric("Actual diagnosis", "Heart disease" if int(y) == 1 else "No heart disease")
        st.progress(min(max(p, 0.0), 1.0))
    except Exception as e:
        st.warning(f"Needs models/fedprox_global_model.pt (run training first). Details: {e}")

# ---------------------------------------------------------------- 6. security
with tab_sec:
    sec = load_json(RESULTS / "security_results.json")
    if sec:
        st.json(sec)
    else:
        st.info("Fill this in as the cyber security module is completed. Save its numbers to results/security_results.json.")
        st.table(
            pd.DataFrame(
                {
                    "Check": ["Encrypted channel (TLS)", "Privacy noise (differential privacy)",
                              "Privacy attack test (membership inference)", "Bad or missing hospital"],
                    "What to show": ["Connection works with certificates; plain connection refused",
                                     "Epsilon value and accuracy at each noise level",
                                     "Attack success rate before vs after protection (50% = guessing)",
                                     "Accuracy with a faulty client, with and without robust aggregation"],
                    "Status": ["To do"] * 4,
                }
            )
        )

# ---------------------------------------------------------------- 2. run training (last so the button can stream)
with tab_run:
    st.write("Runs the real Flower simulation (`flwr run . --stream`) and shows its log live. "
             "For the assessment, run it once beforehand so the Results tab is already filled.")
    if st.button("Start federated training (FedProx)", type="primary"):
        cmd = flwr_command()
        if cmd is None:
            st.error("Could not find the `flwr` command. Start Streamlit from the activated .venv.")
        else:
            box, lines = st.empty(), []
            proc = subprocess.Popen(
                cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", bufsize=1,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            for line in proc.stdout:
                lines.append(line.rstrip())
                box.code("\n".join(lines[-25:]))
            proc.wait()
            if proc.returncode == 0:
                st.success("Training finished. Reload the page (press R) to refresh the other tabs.")
            else:
                st.error(f"Training exited with code {proc.returncode}. Check the log above.")