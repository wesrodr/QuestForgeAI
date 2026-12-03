"""Optional MLflow Tracking helpers for QuestForgeAI training/evaluation runs."""
from __future__ import annotations

import atexit
import argparse
import csv
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# MLflow has an optional GenAI tracing agent hint; this module uses Tracking only.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "1")
_OPEN_RUNS: set["MLflowRun"] = set()


def add_tracking_options(parser: argparse.ArgumentParser, *, experiment: str) -> None:
    """Add an explicit CLI/env switch; tracking remains off by default."""
    default = os.getenv("QUESTFORGE_MLFLOW_ENABLED", "0").strip().casefold() in {"1", "true", "yes", "on"}
    parser.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=default,
                        help="Registra esta execução no MLflow (também: QUESTFORGE_MLFLOW_ENABLED=1).")
    parser.add_argument("--mlflow-experiment", default=experiment)


def start_tracking_from_args(args: argparse.Namespace, *, run_name: str, tags: dict[str, Any] | None = None,
                             params: dict[str, Any] | None = None) -> "MLflowRun":
    run = MLflowRun(args.mlflow_experiment, run_name, enabled=bool(args.mlflow), tags=tags)
    run.start(params)
    return run


def _mlflow_module():
    # This is classic ML experiment tracking, not MLflow tracing.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "MLflow tracking was enabled but mlflow is unavailable in this interpreter. "
            "Use .venv-mlflow or install requirements-mlflow.txt in an isolated environment."
        ) from exc
    return mlflow


def tracking_uri() -> str:
    override = os.getenv("QUESTFORGE_MLFLOW_TRACKING_URI")
    if override:
        return override
    database = (PROJECT_ROOT / "mlflow_data" / "mlflow.db").as_posix()
    return f"sqlite:///{database}"


def artifact_root() -> Path:
    configured = os.getenv("QUESTFORGE_MLFLOW_ARTIFACT_ROOT")
    path = Path(configured) if configured else PROJECT_ROOT / "mlflow_data" / "artifacts"
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _safe_value(value: Any) -> str:
    text = str(value).replace("\x00", "")
    return text if len(text) <= 500 else text[:497] + "..."


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    output: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            output.update(_flatten(child, name))
    elif isinstance(value, (list, tuple)):
        output[prefix] = ",".join(_safe_value(item) for item in value)
    elif prefix:
        output[prefix] = value
    return output


class MLflowRun:
    """Small opt-in wrapper; imports MLflow only when enabled."""

    def __init__(self, experiment: str, run_name: str, *, enabled: bool = False,
                 tags: dict[str, Any] | None = None):
        self.experiment = experiment
        self.run_name = run_name
        self.enabled = enabled
        self.tags = tags or {}
        self.mlflow = None
        self.run_id: str | None = None
        self._ended = False

    def start(self, params: dict[str, Any] | None = None) -> "MLflowRun":
        if not self.enabled:
            return self
        if self.run_id:
            raise RuntimeError("MLflow run already started")
        self.mlflow = _mlflow_module()
        from mlflow.tracking import MlflowClient

        self.mlflow.set_tracking_uri(tracking_uri())
        client = MlflowClient()
        experiment = client.get_experiment_by_name(self.experiment)
        if experiment is None:
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", self.experiment).strip("_")[:80] or "experiment"
            location = (artifact_root() / slug).resolve().as_uri()
            experiment_id = client.create_experiment(self.experiment, artifact_location=location)
        else:
            experiment_id = experiment.experiment_id
        started = self.mlflow.start_run(experiment_id=experiment_id, run_name=self.run_name,
                                        tags={key: _safe_value(value) for key, value in self.tags.items()})
        self.run_id = started.info.run_id
        _OPEN_RUNS.add(self)
        try:
            self.log_params(params or {})
        except BaseException:
            self.end("FAILED")
            raise
        return self

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled or self.mlflow is None:
            return
        flat = _flatten(params)
        items = list(flat.items())
        for start in range(0, len(items), 90):
            batch = items[start:start + 90]
            self.mlflow.log_params({re.sub(r"[^A-Za-z0-9_. /-]+", "_", str(key))[:250]: _safe_value(value)
                                    for key, value in batch})

    def log_metrics(self, metrics: dict[str, Any], *, step: int | None = None) -> None:
        if not self.enabled or self.mlflow is None:
            return
        numeric = {}
        for key, value in _flatten(metrics).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if math.isfinite(float(value)):
                numeric[re.sub(r"[^A-Za-z0-9_./-]+", "_", str(key))[:250]] = float(value)
        if numeric:
            self.mlflow.log_metrics(numeric, step=step)

    def log_dict(self, value: Any, artifact_file: str) -> None:
        if self.enabled and self.mlflow is not None:
            self.mlflow.log_dict(value, artifact_file)

    def log_text(self, text: str, artifact_file: str) -> None:
        if self.enabled and self.mlflow is not None:
            self.mlflow.log_text(text, artifact_file)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if self.enabled and self.mlflow is not None:
            file_path = Path(path)
            if file_path.is_file():
                self.mlflow.log_artifact(str(file_path), artifact_path=artifact_path)

    def log_history(self, rows: list[dict[str, Any]], *, step_key: str = "step",
                    prefix: str = "") -> None:
        if not self.enabled or self.mlflow is None or not rows:
            return
        from mlflow.entities import Metric
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        batch: list[Metric] = []
        for row in rows:
            raw_step = row.get(step_key)
            step = int(raw_step) if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool) else 0
            timestamp = int(time.time() * 1000)
            for key, value in row.items():
                if key == step_key or isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if math.isfinite(float(value)):
                    metric_key = re.sub(r"[^A-Za-z0-9_./-]+", "_", f"{prefix}{key}")[:250]
                    batch.append(Metric(metric_key, float(value), timestamp, step))
            if len(batch) >= 1000:
                client.log_batch(self.run_id, metrics=batch)
                batch = []
        if batch:
            client.log_batch(self.run_id, metrics=batch)
        fields = sorted({key for row in rows for key in row})
        with tempfile.TemporaryDirectory(prefix="questforge-mlflow-") as temp_dir:
            csv_path = Path(temp_dir) / "loss_curve.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            self.log_artifact(csv_path, artifact_path="curves")

    def end(self, status: str = "FINISHED") -> None:
        if not self.enabled or self.mlflow is None or self._ended:
            return
        self.mlflow.end_run(status=status)
        self._ended = True
        _OPEN_RUNS.discard(self)

    def __enter__(self) -> "MLflowRun":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.end("FAILED" if exc_type else "FINISHED")
        return False


def _close_abandoned_runs() -> None:
    for run in tuple(_OPEN_RUNS):
        try:
            run.end("FAILED")
        except Exception:
            pass


atexit.register(_close_abandoned_runs)
