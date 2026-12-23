# Extended local comparison

Runs use the saved hospital_splits.npz from the parent experiment.
No hospital data is pooled. Recorded logistic scores are read from the parent
experiment results; no logistic model is retrained.

Run run_model.py with CatBoost, Random Forest, or SVM using this folder's .venv.
Run TabPFN using .venv_tabpfn after personally reviewing and accepting the
required model license at https://ux.priorlabs.ai. The official package may
require a valid account token. No license was accepted during this run.
Set TABPFN_MODEL_CACHE_DIR to a local folder if desired. Do not commit tokens.

Run report_all.py with .venv to regenerate all_metrics.csv, differences.csv
and the five SVG charts. TabPFN is currently marked blocked. Replace its
status file with actual results by running run_model.py TabPFN once authorized.
Switzerland has no negative training cases, so these models are not trained there.
Historical logistic accuracy and precision are unavailable. Matching split sizes
does not establish identical historical patient identities or training settings.
All model settings are fixed and exploratory. Do not tune on these test sets.
