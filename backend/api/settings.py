"""Configuração local do serviço HTTP."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"
DEFAULT_KNOWLEDGE = PROJECT_ROOT / "backend" / "hybrid" / "world_knowledge.json"


def configured_checkpoint() -> Path:
    value = os.getenv("QUESTFORGE_CHECKPOINT")
    if not value:
        return DEFAULT_CHECKPOINT
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
