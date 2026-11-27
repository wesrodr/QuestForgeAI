"""Validação estrutural flexível e verificações simbólicas da missão."""

from __future__ import annotations

from backend.generation.validation import FIELD_TAGS
from backend.hybrid.constraints import NarrativePlan, validate_plan


def validate_mission(text: str, requested_theme: str | None = None, requested_type: str | None = None, plan: NarrativePlan | None = None) -> dict:
    lines = text.splitlines()
    fields = {}
    errors = []
    if len(lines) != 9 or lines[-1:] != ["[FIM]"]:
        errors.append("invalid_line_count_or_fim")
    for index, name in enumerate(FIELD_TAGS):
        prefix = f"[{name}] "
        if index >= len(lines) or not lines[index].startswith(prefix) or not lines[index][len(prefix):].strip():
            errors.append(f"invalid_field:{name}")
        else:
            fields[name] = lines[index][len(prefix):]
    if requested_theme is not None and fields.get("TEMA") != requested_theme:
        errors.append("requested_theme_not_preserved")
    if requested_type is not None and fields.get("TIPO") != requested_type:
        errors.append("requested_type_not_preserved")
    plan_errors = validate_plan(plan) if plan is not None else []
    errors.extend(plan_errors)
    return {"valid": not errors, "errors": errors, "fields": fields, "plan_errors": plan_errors}
