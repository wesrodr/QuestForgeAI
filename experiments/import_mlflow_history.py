"""Idempotently import real QuestForgeAI reports and curves into local MLflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.experiment_tracking import MLflowRun, tracking_uri


def read_json(relative: str) -> Any:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def read_jsonl(relative: str) -> list[dict]:
    path = ROOT / relative
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def flatten_numeric(obj: Any, prefix: str = "") -> dict[str, float]:
    result = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten_numeric(value, name))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        result[prefix] = float(obj)
    return result


def curves_from(obj: Any) -> list[dict]:
    if not isinstance(obj, dict):
        return []
    for key in ("history", "progress", "validation_progress", "training_history"):
        rows = obj.get(key)
        if isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows):
            return rows
    for value in obj.values():
        if isinstance(value, dict):
            rows = curves_from(value)
            if rows:
                return rows
    return []


def checkpoint_metadata(checkpoint: str | None, known_hash: str | None = None) -> dict:
    if not checkpoint:
        return {"path": None, "sha256": known_hash, "exists_in_workspace": False}
    path = Path(checkpoint)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    exists = path.is_file()
    return {"path": str(path.relative_to(ROOT)) if ROOT in path.parents else str(path),
            "sha256": known_hash or (sha256(path) if exists else None),
            "exists_in_workspace": exists}


def log_checkpoint_artifact(client, run_id: str, checkpoint: str | None) -> bool:
    if not checkpoint:
        return False
    path = Path(checkpoint)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    if not path.is_file():
        return False
    artifact_path = "checkpoints"
    existing = client.list_artifacts(run_id, artifact_path)
    if any(item.path.rsplit("/", 1)[-1] == path.name for item in existing):
        return False
    client.log_artifact(run_id, str(path), artifact_path=artifact_path)
    return True


def add_run(*, experiment: str, name: str, source_files: list[str], params: dict,
            metrics: dict, tags: dict, artifacts: list[str] = (), checkpoint: str | None = None,
            known_checkpoint_sha: str | None = None, history: list[dict] | None = None) -> tuple[str, bool]:
    existing = [ROOT / relative for relative in source_files if (ROOT / relative).is_file()]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in existing}
    fingerprint_source = json.dumps(hashes, sort_keys=True, ensure_ascii=False).encode("utf-8")
    fingerprint = hashlib.sha256(fingerprint_source).hexdigest()
    from mlflow.tracking import MlflowClient
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    experiment_obj = client.get_experiment_by_name(experiment)
    checkpoint_info = checkpoint_metadata(checkpoint, known_checkpoint_sha)
    if experiment_obj:
        prior = client.search_runs([experiment_obj.experiment_id], filter_string=f"tags.import_fingerprint = '{fingerprint}'", max_results=1)
        if prior and prior[0].info.status == "FINISHED":
            log_checkpoint_artifact(client, prior[0].info.run_id, checkpoint if checkpoint_info["exists_in_workspace"] else None)
            return prior[0].info.run_id, False
        for stale in prior:
            client.delete_run(stale.info.run_id)

    all_params = dict(params)
    all_params.update({f"source_sha256.{key.replace(chr(92), '/')}": value for key, value in hashes.items()})
    all_params["checkpoint.path"] = checkpoint_info["path"] or "not-recorded"
    if checkpoint_info["sha256"]:
        all_params["checkpoint.sha256"] = checkpoint_info["sha256"]
    full_tags = dict(tags) | {"imported_retrospectively": "true", "import_fingerprint": fingerprint,
                              "checkpoint_file_available": str(checkpoint_info["exists_in_workspace"]).lower()}
    run = MLflowRun(experiment, name, enabled=True, tags=full_tags).start(all_params)
    try:
        run.log_metrics(metrics)
        if history:
            run.log_history(history)
        run.log_dict({"checkpoint": checkpoint_info, "source_files_sha256": hashes,
                      "historical_import": True}, "provenance_manifest.json")
        for relative in artifacts:
            path = ROOT / relative
            run.log_artifact(path, artifact_path="source_artifacts")
        log_checkpoint_artifact(client, run.run_id, checkpoint if checkpoint_info["exists_in_workspace"] else None)
        run.end("FINISHED")
    except BaseException:
        run.end("FAILED")
        raise
    return run.run_id or "", True


def import_all() -> list[dict]:
    registered = []

    # Original V4-A final lineage; retain pretraining and mission specialization metrics separately.
    summary_rel = "artifacts/etapa_11_4_2026-11-26/training_metrics_summary.json"
    summary = read_json(summary_rel)
    for key, phase_name in (("pretraining", "pré-treinamento"), ("specialization", "especialização de missões")):
        phase = summary[key]
        source = [summary_rel]
        metrics = flatten_numeric(phase, key)
        checkpoint = phase.get("checkpoint")
        history_rel = ("artifacts/etapa_11_4_2026-11-26/pretraining_summary.json" if key == "pretraining"
                       else "artifacts/etapa_11_4_2026-11-26/specialization_summary.json")
        history_obj = read_json(history_rel) if (ROOT / history_rel).is_file() else {}
        source.append(history_rel)
        phase_progress = ("artifacts/etapa_19_21_run_2026-11-29/19_pretraining/progress.jsonl" if key == "pretraining" else "")
        if phase_progress:
            source.append(phase_progress)
        history = curves_from(history_obj) or read_jsonl(phase_progress)
        registered.append(add_run(experiment="QuestForgeAI — Etapa 11.4 BPE pré-V4-A",
            name=f"Etapa 11.4 — {phase_name}", source_files=source,
            params={"phase": key, "tokenizer": summary.get("tokenizer"),
                    "tokenizer_vocabulary": summary.get("tokenizer_vocabulary"),
                    "test_split_used": summary.get("test_split_used"),
                    "architecture_parameter_count": phase.get("parameter_count")},
            metrics=metrics, tags={"stage": "11.4", "protocol": "training-validation-loss",
                "data_version": "etapa_11_4_2026-11-26", "architecture_parameter_count": phase.get("parameter_count")},
            artifacts=[summary_rel, history_rel], checkpoint=checkpoint, history=history))

    # Actual 15.97M V4-A lineage from the sequential 19/20/21 training pipeline.
    lineage_root = "artifacts/etapa_19_21_run_2026-11-29"
    pipeline_rel = f"{lineage_root}/pipeline_report.json"
    for phase_id in ("19_pretraining", "20_instruction", "21_missions"):
        phase_rel = f"{lineage_root}/{phase_id}/phase_report.json"
        phase = read_json(phase_rel)
        progress_rel = f"{lineage_root}/{phase_id}/progress.jsonl"
        progress = read_jsonl(progress_rel)
        registered.append(add_run(experiment="QuestForgeAI — Transformer V4-A original Etapas 19–21",
            name=f"V4-A original — {phase_id}", source_files=[phase_rel, progress_rel, pipeline_rel],
            params={k: v for k, v in phase.items() if not isinstance(v, (dict, list))},
            metrics=flatten_numeric(phase), tags={"stage": phase_id.split("_")[0], "protocol": "sequential-v4a-phases",
                "dataset_pools": phase.get("training_pools"), "phase_status": phase.get("status"),
                "checkpoint_role": "official-lineage"},
            artifacts=[phase_rel, progress_rel, pipeline_rel], checkpoint=phase.get("best_checkpoint"),
            history=progress))

    # Stage 30, evaluation only: all 96 no-fallback neural realization attempts.
    rel = "artifacts/etapa_30_neural_realizer/summary.json"
    d = read_json(rel)
    registered.append(add_run(experiment="QuestForgeAI — Etapa 30 avaliação neural",
        name="Etapa 30 — 96 realizações integrais/campo sem fallback", source_files=[rel],
        params={"protocol": "96 cases; checkpoint stages x integral/constrained/fieldwise",
                "device": d.get("device"), "test_split_used": "not-recorded"},
        metrics=flatten_numeric(d), tags={"stage": "30", "protocol": "neural-realizer-no-fallback-96",
            "kind": "evaluation", "checkpoint_role": "pretraining-instruction-missions"},
        artifacts=[rel, "artifacts/etapa_30_neural_realizer/neural_realizer_raw.jsonl",
                   "artifacts/etapa_30_neural_realizer/seed_sensitivity.json"]))

    # Stage 31 fieldwise fine-tune + separate eight-row quality evaluation protocol.
    train_rel = "artifacts/etapa_31_finetune/run_2026-11-30_fieldwise/fieldwise/training_summary.json"
    train = read_json(train_rel)
    manifest_rel = "artifacts/etapa_31_finetune/run_2026-11-30_fieldwise/overall_training_summary.json"
    manifest = read_json(manifest_rel)
    registered.append(add_run(experiment="QuestForgeAI — Etapa 31 fine-tuning",
        name="Etapa 31 — fine-tuning fieldwise 240 updates", source_files=[train_rel, manifest_rel],
        params={k: v for k, v in train.items() if not isinstance(v, (list, dict))},
        metrics=flatten_numeric(train), tags={"stage": "31", "protocol": "fieldwise-training-v1",
            "kind": "training", "dataset_version": "stage31-authored-conditioned"},
        artifacts=[train_rel, manifest_rel, "artifacts/etapa_31_finetune/run_2026-11-30_fieldwise/fieldwise/progress.jsonl"],
        checkpoint=train.get("best_by_loss"),
        history=read_jsonl("artifacts/etapa_31_finetune/run_2026-11-30_fieldwise/fieldwise/progress.jsonl")))
    eval_rel = "artifacts/etapa_31_finetune/evaluation_validation8/summary.json"
    ev = read_json(eval_rel)
    registered.append(add_run(experiment="QuestForgeAI — Etapa 31 fine-tuning",
        name="Etapa 31 — avaliação pareada validação-8", source_files=[eval_rel],
        params={"n_validation_rows": ev.get("n_validation_rows"), "same_seed_base": ev.get("same_seed_base"),
                "fallback_used": ev.get("fallback_used")}, metrics=flatten_numeric(ev),
        tags={"stage": "31", "protocol": "validation8-paired-same-seed-no-fallback", "kind": "evaluation"},
        artifacts=[eval_rel, "artifacts/etapa_31_finetune/evaluation_validation8/reproducibility.json"]))

    # Stage 32: two training compositions and two distinct held-out evaluation protocols.
    train32_rel = "reports/03_treinamento.json"
    train32 = read_json(train32_rel)
    for key, label in (("volume_run", "volume authoral + synthetic + replay"),
                       ("authored_polish_run", "polimento autoral")):
        phase = train32[key]
        phase_checkpoint = Path(phase["best_checkpoint"]) if phase.get("best_checkpoint") else None
        if phase_checkpoint is not None and not phase_checkpoint.is_absolute():
            phase_checkpoint = ROOT / phase_checkpoint
        phase_summary = phase_checkpoint.parent / "training_summary.json" if phase_checkpoint else None
        phase_sources = [train32_rel]
        phase_artifacts = [train32_rel]
        if key == "authored_polish_run" and phase_summary and phase_summary.is_file():
            phase_sources.append(str(phase_summary.relative_to(ROOT)))
            phase_artifacts.append(str(phase_summary.relative_to(ROOT)))
        registered.append(add_run(experiment="QuestForgeAI — Etapa 32 plan-to-mission",
            name=f"Etapa 32 — treino {label}", source_files=phase_sources,
            params={"training_variant": key, **{k: v for k, v in phase.items() if not isinstance(v, (dict, list))}},
            metrics=flatten_numeric(phase), tags={"stage": "32", "protocol": key, "kind": "training",
                "dataset_composition": label, "retrospective": "true"},
            artifacts=phase_artifacts, checkpoint=phase.get("best_checkpoint"),
            known_checkpoint_sha=phase.get("best_checkpoint_sha256"), history=phase.get("progress", [])))
    for rel in ("artifacts/etapa32/evaluation/evaluation.json",
                "artifacts/etapa32/evaluation/evaluation_polished.json"):
        ev = read_json(rel)
        variant = "polished-authored" if "polished" in rel else "volume"
        registered.append(add_run(experiment="QuestForgeAI — Etapa 32 plan-to-mission",
            name=f"Etapa 32 — avaliação held-out synthetic families {variant}", source_files=[rel],
            params={"n": ev.get("n"), "sampling": ev.get("sampling"), "test_source": ev.get("test_source"),
                    "seed_protocol": "paired seeds stored per record"}, metrics=flatten_numeric(ev.get("summaries", {})),
            tags={"stage": "32", "protocol": f"synthetic-heldout-{variant}", "kind": "evaluation",
                  "reserved_authored_test_opened": "false"}, artifacts=[rel]))

    # Stages 33 and 34: do not merge evaluation protocols or imply candidate dataset quality.
    for stage, train_rel, eval_rel, experiment, label in (
        ("33", "reports/etapa33_treinamento.json", "reports/etapa33_avaliacao.json",
         "QuestForgeAI — Etapa 33 candidato 1000", "candidate_1000"),
        ("34", "reports/etapa34_treinamento_dataset2.json", "reports/etapa34_avaliacao_dataset2.json",
         "QuestForgeAI — Etapa 34 dataset2", "dataset2"),
    ):
        train = read_json(train_rel); ev = read_json(eval_rel)
        registered.append(add_run(experiment=experiment, name=f"Etapa {stage} — fine-tuning {label}",
            source_files=[train_rel], params={k: v for k, v in train.items() if not isinstance(v, (dict, list))},
            metrics=flatten_numeric(train), tags={"stage": stage, "kind": "training", "dataset_version": label,
                "candidate_not_approved": "true"}, artifacts=[train_rel],
            checkpoint=train.get("best_checkpoint"), known_checkpoint_sha=train.get("best_checkpoint_sha256"),
            history=train.get("progress", [])))
        registered.append(add_run(experiment=experiment,
            name=f"Etapa {stage} — avaliação paired validation-20 {label}", source_files=[eval_rel],
            params={"n": ev.get("n"), "paired_seed_base": ev.get("paired_seed_base"),
                    "decode": ev.get("decode"), "validation_source": ev.get("source") or ev.get("validation_source"),
                    "reserved_test_opened": ev.get("candidate_test_split_and_project_authored_test_opened")},
            metrics=flatten_numeric(ev.get("summaries", {})), tags={"stage": stage,
                "protocol": f"candidate-validation-paired-20-{label}", "kind": "evaluation",
                "candidate_not_approved": "true"}, artifacts=[eval_rel]))

    # Stage 36 final consolidated fieldwise training and paired 32-record evaluation.
    train_rel = "checkpoints/etapa36/consolidated_fieldwise_v1/training_summary.json"
    eval_rel = "artifacts/etapa36/evaluation_consolidated_fieldwise.json"
    train = read_json(train_rel); ev = read_json(eval_rel)
    registered.append(add_run(experiment="QuestForgeAI — Etapa 36 recuperação V4-A",
        name="Etapa 36 — treino consolidado fieldwise 400 updates", source_files=[train_rel],
        params={k: v for k, v in train.items() if not isinstance(v, (dict, list))},
        metrics=flatten_numeric(train), tags={"stage": "36", "kind": "training", "protocol": "fieldwise-v2",
            "dataset_version": "consolidated_plan_pairs_v2", "promoted": "false"},
        artifacts=[train_rel], checkpoint=train.get("best_checkpoint"),
        known_checkpoint_sha="4fb2a3c3f1e38f677837f6039689ed556f5a121a3849604e1827c92fc39a7ac3",
        history=train.get("validation_progress", [])))
    registered.append(add_run(experiment="QuestForgeAI — Etapa 36 recuperação V4-A",
        name="Etapa 36 — comparação pareada validation-32 low-temp", source_files=[eval_rel],
        params={"n": ev.get("n"), "mode": ev.get("decoding", {}).get("modes"),
                "decode_profile": ev.get("decoding", {}).get("profile"), "seed_base": ev.get("seed_base"),
                "fallbacks": 0}, metrics=flatten_numeric(ev.get("summaries", {})),
        tags={"stage": "36", "kind": "evaluation", "protocol": "authored-validation-32-paired-low-temp-no-fallback",
              "candidate_not_approved": "true"}, artifacts=[eval_rel]))

    return [{"run_id": run_id, "created": created} for run_id, created in registered]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print("Sources historicas configuradas: V4-A original, Etapas 30, 31, 32, 33, 34 e 36.")
        return
    runs = import_all()
    print(json.dumps({"tracking_uri": tracking_uri(), "runs": len(runs),
                      "created": sum(item["created"] for item in runs), "details": runs},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
