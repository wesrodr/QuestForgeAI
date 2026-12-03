"""Canonical compact prompt shared by V4-A training and inference."""
from __future__ import annotations

from collections.abc import Mapping


PLAN_KEYS = ("intencao", "evento", "alvo", "local", "obstaculo")
PLAN_LABELS = {
    "intencao": "intenção",
    "evento": "evento",
    "alvo": "alvo",
    "local": "local",
    "obstaculo": "obstáculo",
}


def render_plan_prompt(theme: str, difficulty: str, mission_type: str,
                       slots: Mapping[str, object], *, require_all: bool = True) -> str:
    """Render stable conditioning without a source marker that differs at runtime."""
    values = []
    keys = PLAN_KEYS if require_all else tuple(key for key in PLAN_KEYS if key in slots)
    if not keys:
        raise ValueError("empty_plan_slots")
    for key in keys:
        value = " ".join(str(slots.get(key, "")).split())
        if not value:
            raise ValueError(f"missing_plan_slot:{key}")
        if "|" in value:
            raise ValueError(f"invalid_plan_slot:{key}")
        values.append(f"{PLAN_LABELS[key]}: {value}")
    return (
        f"[TEMA] {theme} [DIFICULDADE] {difficulty} [TIPO] {mission_type}\n"
        f"[PLANO] {' | '.join(values)}\n"
    )
