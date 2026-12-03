"""Experimental no-fallback MiniGPT V5 mission realization and conservative checks."""
from __future__ import annotations

import re
import torch
from backend.hybrid.combinatorial_planner import _agreement_error

VALUE_FIELDS = ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")


def _valid_utf8_prefix(data: bytes) -> bool:
    try:
        data.decode("utf-8", errors="strict")
        return True
    except UnicodeDecodeError as exc:
        return exc.reason == "unexpected end of data" and exc.end == len(data)


def _content_mask(tokenizer, prefix: bytes, device, vocab_size: int, *, single_line: bool = True) -> torch.Tensor:
    """Allow ordinary tokens that preserve UTF-8 and do not inject controls."""
    special = set(tokenizer.special_ids.values())
    allowed = []
    for token_id in range(vocab_size):
        if token_id in special or token_id not in tokenizer.token_bytes:
            allowed.append(False)
            continue
        candidate = prefix + tokenizer.token_bytes[token_id]
        if not _valid_utf8_prefix(candidate) or b"\xef\xbf\xbd" in candidate:
            allowed.append(False)
            continue
        try:
            text = candidate.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            text = ""
        # A field may terminate only by emitting one complete newline.
        allowed.append("\r" not in text and (not single_line or "\n" not in text or
                                               (text.count("\n") == 1 and text.endswith("\n"))))
    return torch.tensor(allowed, dtype=torch.bool, device=device)


def prompt_for(theme: str, mission_type: str, difficulty: str, context_in: str) -> str:
    return (f"[BOS][TEMA] {theme}\n[TIPO] {mission_type}\n[DIFICULDADE] {difficulty}\n"
            f"[CONTEXTO_IN] {context_in}\n")


def _sample(scores, *, temperature, top_k, repetition, emitted, special_ids, rng):
    scores = scores.float() / max(temperature, 1e-5)
    for token_id in set(emitted):
        if token_id not in special_ids.values():
            scores[token_id] = scores[token_id] * repetition if scores[token_id] < 0 else scores[token_id] / repetition
    if top_k:
        cutoff = torch.topk(scores, min(top_k, scores.numel())).values[-1]
        scores[scores < cutoff] = -torch.inf
    if not torch.isfinite(scores).any():
        return None
    return int(torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=rng).item())


def generate_free_detailed(model, tokenizer, prompt: str, *, seed: int, max_new_tokens: int | None = None,
                           temperature: float = 0.75, top_k: int = 40,
                           repetition: float = 1.08) -> dict:
    """Free autoregressive decode, budgeted by the actual remaining context window."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) >= model.block_size:
        return {"raw": "", "tokens": 0, "termination_reason": "prompt_exceeds_transformer_context"}
    limit = model.block_size - len(prompt_ids)
    if max_new_tokens is not None:
        limit = min(limit, max_new_tokens)
    sequence = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    emitted: list[int] = []
    prose_bytes = bytearray()
    rng = torch.Generator(device=device).manual_seed(int(seed))
    ids = tokenizer.special_ids
    was_training = bool(model.training)
    model.eval()
    reason = "token_budget_exhausted"
    with torch.inference_mode():
        for _ in range(limit):
            logits, _ = model(sequence[:, -model.block_size:])
            scores = logits[0, -1].float()
            scores[ids["[PAD]"]] = -torch.inf
            scores[ids["[BOS]"]] = -torch.inf
            # Free prose still preserves valid UTF-8 and cannot inject field/control tags.
            allowed = _content_mask(tokenizer, bytes(prose_bytes), device, scores.numel(), single_line=False)
            complete_utf8 = False
            try:
                prose_bytes.decode("utf-8", errors="strict")
                complete_utf8 = True
            except UnicodeDecodeError:
                pass
            if complete_utf8:
                allowed[ids["[FIM]"]] = True
                allowed[ids["[EOS]"]] = True
            for field in VALUE_FIELDS:
                allowed[ids[f"[{field}]"]] = True
            scores[~allowed] = -torch.inf
            token = _sample(scores, temperature=temperature, top_k=top_k, repetition=repetition,
                            emitted=emitted, special_ids=ids, rng=rng)
            if token is None:
                reason = "no_valid_token"
                break
            emitted.append(token)
            sequence = torch.cat((sequence, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
            if token not in (ids["[FIM]"], ids["[EOS]"]):
                prose_bytes.extend(tokenizer.token_bytes[token])
            if token == ids["[FIM]"]:
                reason = "fim"
                break
            if token == ids["[EOS]"]:
                reason = "eos_before_fim"
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if was_training:
        model.train()
    return {"raw": tokenizer.decode(emitted), "tokens": len(emitted), "termination_reason": reason,
            "context_token_budget": model.block_size - len(prompt_ids), "effective_generation_budget": limit}


def generate_structured_detailed(model, tokenizer, prompt: str, *, seed: int,
                                 max_new_tokens: int | None = None, temperature: float = 0.75,
                                 top_k: int = 40, repetition: float = 1.08) -> dict:
    """Constrain only field order; a field must generate its own newline to end."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) >= model.block_size:
        return {"raw": "", "tokens": 0, "termination_reason": "prompt_exceeds_transformer_context"}
    limit = model.block_size - len(prompt_ids)
    if max_new_tokens is not None:
        limit = min(limit, max_new_tokens)
    emitted: list[int] = []
    sequence = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(int(seed))
    ids = tokenizer.special_ids
    newline_ids = tokenizer.encode("\n")
    # Begin with [TITULO] only; the model emits the leading space with its first text token.
    # Training tokenizes the field tag followed by content whose first BPE token
    # normally contains its leading space. Injecting a standalone space changes IDs.
    preamble = [ids["[TITULO]"]]
    if len(preamble) > limit:
        return {"raw": "", "tokens": 0, "termination_reason": "context_budget_too_small"}
    was_training = bool(model.training)
    model.eval()
    reason = "token_budget_exhausted"
    consumed = 0
    with torch.inference_mode():
        for token in preamble:
            emitted.append(token)
            sequence = torch.cat((sequence, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
            consumed += 1
        for field_index, field in enumerate(VALUE_FIELDS):
            field_bytes = bytearray()
            newline_seen = False
            while consumed < limit:
                logits, _ = model(sequence[:, -model.block_size:])
                scores = logits[0, -1].float() / max(temperature, 1e-5)
                allowed = _content_mask(tokenizer, bytes(field_bytes), device, scores.numel())
                scores[~allowed] = -torch.inf
                token = _sample(scores, temperature=1.0, top_k=top_k, repetition=repetition,
                                emitted=emitted, special_ids=ids, rng=rng)
                if token is None:
                    reason = "no_valid_content_token"
                    break
                emitted.append(token)
                sequence = torch.cat((sequence, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
                consumed += 1
                field_bytes.extend(tokenizer.token_bytes[token])
                try:
                    newline_seen = field_bytes.decode("utf-8", errors="strict").endswith("\n")
                except UnicodeDecodeError:
                    newline_seen = False
                if newline_seen:
                    break
            if not newline_seen:
                reason = "token_budget_exhausted" if consumed >= limit else reason
                break
            if field_index + 1 < len(VALUE_FIELDS):
                tag = ids[f"[{VALUE_FIELDS[field_index + 1]}]"]
                for token in [tag]:
                    if consumed >= limit:
                        reason = "token_budget_exhausted"
                        break
                    emitted.append(token)
                    sequence = torch.cat((sequence, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
                    consumed += 1
                else:
                    continue
                break
            fim = ids["[FIM]"]
            if consumed < limit:
                emitted.append(fim)
                sequence = torch.cat((sequence, torch.tensor([[fim]], dtype=torch.long, device=device)), dim=1)
                consumed += 1
                reason = "fim"
                # EOS is optional after a complete FIM; do not spend context on an artificial completion.
                if consumed + len(newline_ids) < limit:
                    for nl in newline_ids:
                        emitted.append(nl)
                        sequence = torch.cat((sequence, torch.tensor([[nl]], dtype=torch.long, device=device)), dim=1)
                        consumed += 1
                    eos = ids["[EOS]"]
                    emitted.append(eos)
                    sequence = torch.cat((sequence, torch.tensor([[eos]], dtype=torch.long, device=device)), dim=1)
                    consumed += 1
                    reason = "fim_eos"
            else:
                reason = "token_budget_exhausted"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if was_training:
        model.train()
    return {"raw": tokenizer.decode(emitted), "tokens": len(emitted), "termination_reason": reason,
            "context_token_budget": model.block_size - len(prompt_ids), "effective_generation_budget": limit}


def generate_raw(model, tokenizer, prompt: str, *, seed: int, max_new_tokens: int | None = None,
                 temperature: float = 0.75, top_k: int = 40, repetition: float = 1.08) -> tuple[str, int]:
    """Backward-compatible tuple wrapper for the structured decoder."""
    result = generate_structured_detailed(model, tokenizer, prompt, seed=seed,
        max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, repetition=repetition)
    return result["raw"], result["tokens"]


def _words(value: str) -> set[str]:
    stop = {"para", "pela", "pelo", "com", "uma", "sobre", "entre", "depois", "antes",
            "durante", "quando", "onde", "essa", "este", "esta", "eles", "elas", "seus", "suas"}
    return {w.casefold() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", value) if w.casefold() not in stop}


def _suspicious_word_forms(value: str) -> list[str]:
    """Very conservative shape heuristic; candidates are warnings, not lexicon verdicts."""
    candidates = []
    for word in re.findall(r"[A-Za-zÀ-ÿ]{7,}", value):
        folded = word.casefold()
        letters = re.sub(r"[^a-z]", "", folded)
        vowels = sum(ch in "aeiou" for ch in letters)
        if re.search(r"([a-z])\1{2,}", letters) or (len(letters) >= 8 and vowels / max(1, len(letters)) < 0.22):
            candidates.append(word)
    return sorted(set(candidates), key=str.casefold)


def _excessive_ngram(value: str) -> bool:
    words = re.findall(r"[\wÀ-ÿ]+", value.casefold())
    bigrams = [tuple(words[i:i+2]) for i in range(max(0, len(words)-1))]
    return any(count >= 3 for count in (bigrams.count(item) for item in set(bigrams)))


def parse_and_validate(raw: str, theme: str, mission_type: str, difficulty: str,
                       *, termination_reason: str | None = None, context_in: str | None = None) -> dict:
    """Deterministic structural checks plus explicitly limited lexical diagnostics."""
    fields = {"TEMA": theme, "TIPO": mission_type, "DIFICULDADE": difficulty}
    errors: list[str] = []
    ordered = list(VALUE_FIELDS)
    tags = re.findall(r"\[(PAD|BOS|EOS|TITULO|CONTEXTO|OBJETIVO|OBSTACULO|RECOMPENSA|FIM)\]", raw)
    controls = re.findall(r"\[([A-Z_]+)\]", raw)
    allowed = set(ordered) | {"FIM", "EOS"}
    if any(tag not in allowed | {"BOS", "PAD"} for tag in controls):
        errors.append("unexpected_control_token")
    for tag in ordered:
        count = tags.count(tag)
        if count == 0: errors.append(f"missing_field:{tag}")
        elif count > 1: errors.append(f"duplicate_field:{tag}")
    fim_count, eos_count = tags.count("FIM"), tags.count("EOS")
    expected_order = ordered + (["FIM", "EOS"] if eos_count else ["FIM"])
    if tags != expected_order:
        errors.append("field_order_or_unexpected_control_token")
    if "[BOS]" in raw: errors.append("bos_in_mission_output")
    if "[PAD]" in raw: errors.append("pad_in_mission_output")
    if eos_count > 1 or (eos_count and (not fim_count or raw.index("[EOS]") < raw.index("[FIM]"))):
        errors.append("premature_or_repeated_eos")
    lines = raw.splitlines()
    terminal = ["[FIM]", "[EOS]"] if eos_count else ["[FIM]"]
    if not fim_count:
        errors.append("fim_missing_or_truncated")
    elif lines[-len(terminal):] != terminal:
        errors.append("fim_or_eos_not_terminal")
    if termination_reason in {"token_budget_exhausted", "prompt_exceeds_transformer_context", "context_budget_too_small"}:
        errors.append("generation_truncated")
    expected_line_count = len(ordered) + len(terminal)
    if len(lines) != expected_line_count:
        errors.append("mission_line_count_mismatch")
    for index, tag in enumerate(ordered):
        prefix = f"[{tag}] "
        if index < len(lines) and lines[index].startswith(prefix):
            value = " ".join(lines[index][len(prefix):].strip().split())
            if value:
                if re.search(r"\[(?:PAD|BOS|EOS|TEMA|TIPO|DIFICULDADE|CONTEXTO_IN|TITULO|CONTEXTO|OBJETIVO|OBSTACULO|RECOMPENSA|FIM)\]", value):
                    errors.append(f"internal_marker_in_field:{tag}")
                else: fields[tag] = value
            else: errors.append(f"empty_field:{tag}")
    for tag in ordered:
        value = fields.get(tag, "")
        if len(value.split()) < (2 if tag == "TITULO" else 4):
            errors.append(f"field_too_short_or_fragment:{tag}")
        if len(value) > 900: errors.append(f"field_too_long:{tag}")
        # Conservative fragment indicators: dangling connector/preposition or no terminal punctuation
        # in sentence fields. Title punctuation is intentionally exempt.
        if tag != "TITULO" and value and not re.search(r"[.!?…][\"'’”)]?$", value):
            errors.append(f"sentence_incomplete_or_unpunctuated:{tag}")
        if re.search(r"\b(?:de|do|da|dos|das|para|por|com|e|que|um|uma|o|a)\s*$", value, re.I):
            errors.append(f"dangling_phrase:{tag}")
        if re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1)+\b", value, re.I): errors.append(f"repeated_word:{tag}")
        if _excessive_ngram(value): errors.append(f"excessive_repetition:{tag}")
        if re.search(r"\b([\wÀ-ÿ]+)(?:\s+[\wÀ-ÿ]+){0,2}\s+\1\b", value, re.I):
            # Repetition beyond immediate adjacent words is diagnostic only below.
            pass
        if re.search(r"\ufffd", value): errors.append("unicode_replacement_character")
    if any(_agreement_error(fields.get(tag, "")) for tag in VALUE_FIELDS):
        errors.append("agreement_heuristic_flag")
    # Lexical overlap remains a diagnostic, never a claim of causal validity.
    context_words, objective_words = _words(fields.get("CONTEXTO", "")), _words(fields.get("OBJETIVO", ""))
    goal_words, obstacle_words = _words(fields.get("OBJETIVO", "")), _words(fields.get("OBSTACULO", ""))
    reward_words = _words(fields.get("RECOMPENSA", ""))
    source_words = _words(context_in or "")
    exact_context_copy = bool(context_in and " ".join(fields.get("CONTEXTO", "").casefold().split()) == " ".join(context_in.casefold().split()))
    anchors = {"objective_context_overlap": bool(context_words & objective_words),
               "obstacle_objective_overlap": bool(goal_words & obstacle_words),
               "reward_obstacle_overlap": bool(reward_words & obstacle_words),
               "requested_context_anchor_overlap": bool(source_words & (context_words | objective_words)),
               "context_exact_copy_of_input": exact_context_copy,
               "context_adherence_warning": bool(context_in and not source_words.intersection(context_words | objective_words)),
               "possible_pseudoword_candidates": {tag: _suspicious_word_forms(fields.get(tag, ""))
                                                  for tag in VALUE_FIELDS if _suspicious_word_forms(fields.get(tag, ""))}}
    semantic_warnings = []
    if not anchors["objective_context_overlap"]: semantic_warnings.append("objective_context_has_no_lexical_anchor")
    if not anchors["obstacle_objective_overlap"]: semantic_warnings.append("obstacle_objective_has_no_lexical_anchor")
    if not reward_words.intersection(goal_words | context_words): semantic_warnings.append("reward_has_no_resolution_anchor")
    reward_overlap = reward_words & obstacle_words
    if len(reward_overlap) >= 2 and len(reward_overlap) / max(1, min(len(reward_words), len(obstacle_words))) >= 0.6:
        errors.append("reward_repeats_obstacle_without_resolution_signal")
    if context_in and not source_words.intersection(context_words | objective_words):
        errors.append("context_input_mismatch")
    return {"fields": fields, "errors": sorted(set(errors)), "accepted": not errors,
            "schema_complete": not any(x.startswith(("missing_field:", "empty_field:", "missing_or_empty")) for x in errors),
            "fim_emitted": fim_count > 0, "termination_reason": termination_reason,
            "lexical_anchor_diagnostics": anchors,
            "semantic_warnings": semantic_warnings,
            "warning": "Validadores automáticos detectam falhas estruturais e sinais lexicais; não comprovam coerência narrativa."}
