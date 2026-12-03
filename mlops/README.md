# MLOps

MLflow Tracking is already implemented as an optional local service. Existing entry points stay at `backend/experiment_tracking.py`, `experiments/import_mlflow_history.py`, `experiments/mlflow_smoke.py`, and `scripts/start_mlflow.ps1` so prior commands remain valid. DVC is not configured in this checkout. Do not mark data as DVC-managed until a remote/storage policy is chosen and a reproducible pipeline is added.
