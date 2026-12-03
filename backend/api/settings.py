"""Configuração local do serviço HTTP."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"
DEFAULT_KNOWLEDGE = PROJECT_ROOT / "backend" / "hybrid" / "world_knowledge.json"
DEFAULT_V4A_TOKENIZER = PROJECT_ROOT / "artifacts" / "etapa_11_4_2026-11-26" / "tokenizer_bpe_4096.json"
DEFAULT_V5_MISSION_CHECKPOINT = PROJECT_ROOT / "artifacts" / "v5" / "mission_distillation" / "v58_distillation_lr1e4_run02" / "checkpoint_best.pt"
DEFAULT_V5_TRAIN_GOLD = PROJECT_ROOT / "dataset" / "gold" / "combinatorial" / "supervised_pairs.jsonl"


def configured_transformer_experimental() -> Path | None:
    value = os.getenv("QUESTFORGE_V4A_EXPERIMENTAL_CHECKPOINT")
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def configured_v5_mission_checkpoint() -> Path | None:
    value = os.getenv("QUESTFORGE_V5_MISSION_CHECKPOINT")
    path = Path(value) if value else DEFAULT_V5_MISSION_CHECKPOINT
    if not path.is_absolute(): path = PROJECT_ROOT / path
    return path if path.is_file() else None


def configured_checkpoint() -> Path:
    value = os.getenv("QUESTFORGE_CHECKPOINT")
    if not value:
        return DEFAULT_CHECKPOINT
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
