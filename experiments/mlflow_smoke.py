"""Exercise persistent MLflow logging, artifact upload/download and run search."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from backend.experiment_tracking import MLflowRun, tracking_uri
from mlflow.tracking import MlflowClient


def main() -> None:
    run = MLflowRun("QuestForgeAI/Etapa 37/Smoke", "smoke-persistence-artifact-v1",
        enabled=True, tags={"stage": "37", "kind": "validation"}).start({
            "python": os.sys.version.split()[0], "mlflow_version": __import__("mlflow").__version__,
            "storage": "sqlite + local artifacts"})
    run.log_metrics({"smoke.metric": 1.0, "artifact.recovery_check": 1})
    run.log_history([{"step": 0, "train_loss": 2.0, "validation_loss": 2.5},
                     {"step": 1, "train_loss": 1.5, "validation_loss": 2.0}])
    run.log_text("QuestForgeAI MLflow smoke artifact\n", "smoke/evidence.txt")
    run_id = run.run_id
    run.end()

    client = MlflowClient(tracking_uri=tracking_uri())
    stored = client.get_run(run_id)
    with tempfile.TemporaryDirectory(prefix="questforge-mlflow-smoke-") as temp_dir:
        downloaded = Path(client.download_artifacts(run_id, "smoke/evidence.txt", temp_dir))
        content = downloaded.read_text(encoding="utf-8")
    if stored.info.status != "FINISHED" or stored.data.metrics.get("smoke.metric") != 1.0:
        raise RuntimeError("MLflow run/metric persistence check failed")
    if content != "QuestForgeAI MLflow smoke artifact\n":
        raise RuntimeError("MLflow artifact download check failed")

    stage36 = next((experiment for experiment in client.search_experiments()
                    if "Etapa 36" in experiment.name), None)
    comparable_runs = client.search_runs([stage36.experiment_id], max_results=100) if stage36 else []
    if len(comparable_runs) < 2:
        raise RuntimeError("Expected the imported Etapa 36 training and evaluation runs for comparison")
    print(json.dumps({"tracking_uri": tracking_uri(), "smoke_run_id": run_id,
        "status": stored.info.status, "metric": stored.data.metrics["smoke.metric"],
        "artifact_recovered": content.strip(), "historical_run_comparison_count": len(comparable_runs),
        "comparison_experiment": stage36.name}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
