"""Restrições gerais e verificáveis do plano narrativo."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from backend.hybrid.knowledge_base import INTENTS, OBSTACLES, REWARDS


@dataclass
class NarrativePlan:
    intent: str
    target: str
    setting: str
    conflict: str
    obstacle: str
    success: str
    reward: str
    difficulty: str
    features: tuple[str, ...]
    secondary_intent: str | None = None
    secondary_target: str = ""
    secondary_success: str = ""

    def to_dict(self) -> dict:
        result = asdict(self)
        result["features"] = list(self.features)
        return result


def validate_plan(plan: NarrativePlan) -> list[str]:
    errors = []
    if plan.intent not in {"investigar", "localizar", "recuperar", "proteger", "transportar", "reparar", "negociar", "impedir", "explorar", "criar"}:
        errors.append("intent_without_supported_relations")
    if not plan.target.strip(): errors.append("target_empty")
    if not plan.setting.strip(): errors.append("setting_empty")
    if not plan.conflict.strip(): errors.append("conflict_empty")
    if not plan.obstacle.strip(): errors.append("obstacle_empty")
    if not plan.success.strip(): errors.append("success_empty")
    if not plan.reward.strip(): errors.append("reward_empty")
    # Contextual plans may express an intent-specific success, obstacle, and reward
    # in their own terms. Their semantic links are checked after realization.
    if plan.secondary_intent is not None:
        if plan.secondary_intent not in {"investigar", "localizar", "recuperar", "proteger", "transportar", "reparar", "negociar", "impedir", "explorar", "criar"}:
            errors.append("secondary_intent_without_supported_relations")
        if not plan.secondary_target.strip() or not plan.secondary_success.strip():
            errors.append("secondary_objective_incomplete")
        if plan.secondary_success != INTENTS.get(plan.secondary_intent, {}).get("success"):
            errors.append("secondary_success_incompatible_with_intent")
    if plan.success.casefold() == plan.reward.casefold(): errors.append("success_reward_circular")
    return errors
