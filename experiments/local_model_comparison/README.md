# Independent local comparison

Run export with the existing project Python, then compare with the experiment Python.
The exporter reads the existing FLamby hospital splits. The comparison trains only
XGBoost and reads the historical logistic regression metrics from project_notes.txt.
No federated training or application code is changed.

From the project root in PowerShell:

    .\.venv\Scripts\python.exe -B experiments\local_model_comparison\experiment.py export
    py -3.12 -m venv experiments\local_model_comparison\.venv
    .\experiments\local_model_comparison\.venv\Scripts\python.exe -m pip install -r experiments\local_model_comparison\requirements.txt
    .\experiments\local_model_comparison\.venv\Scripts\python.exe -B experiments\local_model_comparison\experiment.py compare

Historical baseline scores are rounded and exact patient identity and training
settings cannot be verified from notes alone. Missing baseline metrics are blank.
XGBoost settings are fixed in advance. Do not tune against these test sets.

After comparison, run `.venv\Scripts\python.exe -B report.py` from this folder
to generate comparison.csv and SVG charts. Switzerland's training split has
30 positives and no negatives. XGBoost cannot learn class discrimination there.
The exported split counts match the notes; exact historical patient identities
and baseline settings are unverified. Results are exploratory.
