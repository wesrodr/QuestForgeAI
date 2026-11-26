"""Validacao estrita do formato de uma missao gerada."""

from typing import Dict, List


FIELD_TAGS = (
    "TEMA", "DIFICULDADE", "TIPO", "TITULO",
    "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA",
)


def validate_generated_quest(text: str) -> Dict[str, object]:
    """Rejeita campos ausentes/duplicados, linhas extras e tags quebradas.

    A validacao nao corrige nem normaliza a entrada; `fields` e devolvido apenas
    quando a respectiva linha tem o prefixo esperado e um valor nao vazio.
    """
    errors: List[str] = []
    if not isinstance(text, str):
        return {"valid": False, "errors": ["text_not_string"], "fields": {}}

    lines = text.splitlines()
    expected_line_count = len(FIELD_TAGS) + 1
    if len(lines) != expected_line_count:
        errors.append(f"line_count:{len(lines)}:expected:{expected_line_count}")

    fields: Dict[str, str] = {}
    for index, tag in enumerate(FIELD_TAGS):
        if index >= len(lines):
            errors.append(f"missing_line:{tag}")
            continue
        prefix = f"[{tag}] "
        line = lines[index]
        if not line.startswith(prefix):
            errors.append(f"unexpected_line:{index + 1}")
            continue
        value = line[len(prefix):]
        if not value.strip():
            errors.append(f"empty_field:{tag}")
        if "[" in value or "]" in value:
            errors.append(f"unexpected_bracket_in_field:{tag}")
        fields[tag] = value

    if len(lines) >= expected_line_count and lines[expected_line_count - 1] != "[FIM]":
        errors.append("missing_or_misplaced_fim")
    elif len(lines) < expected_line_count:
        errors.append("missing_or_misplaced_fim")

    # A tag-like line or extra content anywhere after the eight fields is invalid.
    for index, line in enumerate(lines[expected_line_count:], start=expected_line_count + 1):
        errors.append(f"unexpected_line:{index}")

    return {"valid": not errors, "errors": errors, "fields": fields}
