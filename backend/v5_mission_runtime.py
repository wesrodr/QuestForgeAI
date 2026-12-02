"""Experimental no-fallback MiniGPT V5 mission realization and basic checks."""
from __future__ import annotations

import re
import torch

from backend.hybrid.combinatorial_planner import _agreement_error

VALUE_FIELDS = ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")


def prompt_for(theme: str, mission_type: str, difficulty: str, context_in: str) -> str:
    return (f"[BOS][TEMA] {theme}\n[TIPO] {mission_type}\n[DIFICULDADE] {difficulty}\n"
            f"[CONTEXTO_IN] {context_in}\n")


def generate_raw(model, tokenizer, prompt: str, *, seed: int, max_new_tokens: int = 192,
                 temperature: float = 0.75, top_k: int = 40, repetition: float = 1.08) -> tuple[str, int]:
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) >= model.block_size:
        raise ValueError("prompt_exceeds_transformer_context")
    sequence = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    emitted: list[int] = []
    rng = torch.Generator(device=device).manual_seed(int(seed))
    fim = tokenizer.special_ids["[FIM]"]
    with torch.inference_mode():
        for _ in range(min(max_new_tokens, model.block_size - len(prompt_ids))):
            logits, _ = model(sequence[:, -model.block_size:])
            scores = logits[0, -1].float() / max(temperature, 1e-5)
            for token_id in set(emitted):
                if token_id not in tokenizer.special_ids.values():
                    scores[token_id] = scores[token_id] * repetition if scores[token_id] < 0 else scores[token_id] / repetition
            if top_k:
                cutoff = torch.topk(scores, min(top_k, scores.numel())).values[-1]
                scores[scores < cutoff] = -torch.inf
            token = int(torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=rng).item())
            emitted.append(token)
            sequence = torch.cat((sequence, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
            if token == fim:
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return tokenizer.decode(emitted), len(emitted)


def parse_and_validate(raw: str, theme: str, mission_type: str, difficulty: str) -> dict:
    fields = {"TEMA": theme, "TIPO": mission_type, "DIFICULDADE": difficulty}
    for tag in VALUE_FIELDS:
        match = re.search(rf"\[{tag}\]\s*(.*?)(?=\n\[(?:{'|'.join(VALUE_FIELDS)}|FIM)\]|\Z)", raw, re.S)
        if match:
            fields[tag] = " ".join(match.group(1).strip().split())
    errors = []
    missing = [tag for tag in VALUE_FIELDS if not fields.get(tag)]
    if missing:
        errors.append("missing_fields:" + ",".join(missing))
    if "[FIM]" not in raw:
        errors.append("fim_missing_or_truncated")
    prose = " ".join(fields.get(tag, "") for tag in VALUE_FIELDS)
    if "\ufffd" in prose:
        errors.append("invalid_unicode_replacement")
    if _agreement_error(prose):
        errors.append("agreement_heuristic_flag")
    if any(re.search(rf"\b([\wÀ-ÿ]+)(?:\s+\1)+\b", fields.get(tag, ""), re.I) for tag in VALUE_FIELDS):
        errors.append("repeated_word")
    if any(len(fields.get(tag, "")) > 900 for tag in VALUE_FIELDS):
        errors.append("field_too_long")
    # Lexical anchors are diagnostics, not semantic truth; expose them to the caller.
    def words(value: str) -> set[str]:
        return {w.casefold() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", value)}
    context, objective = words(fields.get("CONTEXTO", "")), words(fields.get("OBJETIVO", ""))
    goal, obstacle = words(fields.get("OBJETIVO", "")), words(fields.get("OBSTACULO", ""))
    anchors = {"objective_context_overlap": bool(context & objective),
               "obstacle_objective_overlap": bool(goal & obstacle)}
    return {"fields": fields, "errors": sorted(set(errors)), "accepted": not errors,
            "schema_complete": not missing, "fim_emitted": "[FIM]" in raw,
            "lexical_anchor_diagnostics": anchors,
            "warning": "Validadores automáticos não comprovam qualidade gramatical ou causal."}
