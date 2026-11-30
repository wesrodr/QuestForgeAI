"""Fast offline Etapa 22 evaluation; never trains or reads reserved test splits."""

from __future__ import annotations

import hashlib
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.generation.validation import validate_generated_quest
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.model.architecture_presets import REFERENCE_V3, V4_A
from experiments.train_v4_sequential import (
    MISSION_TAGS,
    _ngrams,
    load_tokenizer,
)

RUN = ROOT / "artifacts/etapa_19_21_run_2026-11-29/21_missions"
OUT = ROOT / "artifacts/etapa_22_2026-11-29"
RAW = RUN / "evaluation/generations_raw.jsonl"
MISSION_TRAIN = ROOT / "dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/supervised/authored_missions/train.jsonl"
BEST = RUN / "checkpoints/21_missions_best_00001200.pt"
FINAL = RUN / "checkpoints/21_missions_step_00001269.pt"
V3 = ROOT / "checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_000600.pt"
HYBRID = ROOT / "checkpoints/hybrid/narrative_planner_best_v2.pt"
STOP = 264
NL = 10
ALL_TAG_IDS = set(range(256, 265))

UNSEEN = [
    {"theme": "Matemática", "type": "Investigação", "difficulty": "Média",
     "description": "Durante a feira escolar, o placar exibe resultados impossíveis; confira três cálculos antes da cerimônia.",
     "universe": "Uma escola pública atual", "constraints": "Sem violência; o sucesso precisa ser verificável."},
    {"theme": "Futebol", "type": "Sabotagem", "difficulty": "Difícil",
     "description": "Alguém adulterou a lista de jogadores antes da final; descubra quem e impeça nova interferência.",
     "universe": "Campeonato municipal", "constraints": "Não transformar a missão em proteção genérica."},
    {"theme": "Terror psicológico", "type": "Fuga", "difficulty": "Difícil",
     "description": "O rádio repete uma conversa que ainda não aconteceu.",
     "universe": "Hospital desativado", "constraints": "Sem explicar o fenômeno como magia confirmada."},
    {"theme": "Corrida", "type": "Competição", "difficulty": "Fácil",
     "description": "A equipe precisa concluir duas voltas e registrar tempos válidos.",
     "universe": "Pista comunitária", "constraints": "Sem ferimentos graves."},
    {"theme": "Investigação policial", "type": "Investigação", "difficulty": "Média",
     "description": "Uma testemunha mudou o horário em que viu o veículo; compare os registros disponíveis.",
     "universe": "Cidade contemporânea", "constraints": "Não declarar culpado sem evidência."},
    {"theme": "Exploração espacial", "type": "Exploração", "difficulty": "Difícil",
     "description": "Mapeie uma rota segura até a antena e retorne com coordenadas verificáveis.",
     "universe": "Lua oceânica sob gelo", "constraints": "O oxigênio da equipe é limitado."},
    {"theme": "Mistério escolar", "type": "Resgate", "difficulty": "Média",
     "description": "Um aluno ficou preso no auditório trancado durante uma tempestade.",
     "universe": "Internato histórico", "constraints": "Priorizar diálogo e segurança."},
    {"theme": "Cozinha submarina", "type": "Construção", "difficulty": "Fácil",
     "description": "Construa um filtro de água funcional antes do turno da noite.",
     "universe": "Civilização submarina movida por cristais", "constraints": "Usar materiais locais e demonstrar o fluxo de água."},
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(directory: Path, name: str, records: list[dict]) -> None:
    (directory / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def load_v4(path: Path, device: torch.device):
    from experiments.train_v4_sequential import _load_parent  # noqa: F401
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("architecture") != V4_A.to_dict():
        raise ValueError(f"V4-A architecture mismatch: {path}")
    model = V4_A.build().to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, state


def load_v3(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = REFERENCE_V3.build().to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, state


def _sample_logits(model, sequence, generated, generator, temperature, top_k, top_p, repetition_penalty, special_ids):
    logits, _ = model(sequence[:, -model.block_size:])
    logits = logits[0, -1].float() / temperature
    if repetition_penalty != 1.0:
        for token_id in set(generated):
            if token_id not in special_ids:
                logits[token_id] = logits[token_id] * repetition_penalty if logits[token_id] < 0 else logits[token_id] / repetition_penalty
    if top_k:
        threshold = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < threshold] = -torch.inf
    if top_p is not None:
        sorted_logits, sorted_ids = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
        logits[sorted_ids[remove]] = -torch.inf
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def neural_generate(model, tok, instruction: str, seed: int, *, temperature=.8, top_k=40,
                    top_p=None, repetition_penalty=1.0, max_new_tokens=256, constrained=False):
    prompt = f"TASK=authored_mission_generation\nINSTRUCTION:\n{instruction}\nRESPONSE:\n"
    ids = tok.encode(prompt)
    device = next(model.parameters()).device
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    output: list[int] = []
    trims = 0
    started = time.perf_counter()
    if constrained:
        tag_ids = [tok.encode(f"[{tag}] ") for tag in MISSION_TAGS]
        per_field = max(1, (max_new_tokens - sum(map(len, tag_ids)) - 9) // len(MISSION_TAGS))
        for index, field_prefix in enumerate(tag_ids):
            for forced in field_prefix:
                seq = torch.cat((seq, torch.tensor([[forced]], dtype=torch.long, device=device)), dim=1)
                output.append(forced)
            field_tokens = 0
            while field_tokens < per_field and len(output) < max_new_tokens - 1:
                if seq.size(1) > model.block_size:
                    trims += 1
                token = _sample_logits(model, seq, output, generator, temperature, top_k, top_p,
                                       repetition_penalty, ALL_TAG_IDS)
                if token in ALL_TAG_IDS:
                    token = NL
                if token == NL:
                    seq = torch.cat((seq, torch.tensor([[NL]], dtype=torch.long, device=device)), dim=1)
                    output.append(NL)
                    break
                seq = torch.cat((seq, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
                output.append(token)
                field_tokens += 1
            else:
                if not output or output[-1] != NL:
                    seq = torch.cat((seq, torch.tensor([[NL]], dtype=torch.long, device=device)), dim=1)
                    output.append(NL)
        fim = tok.encode("[FIM]")
        for token in fim:
            if len(output) < max_new_tokens:
                seq = torch.cat((seq, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
                output.append(token)
    else:
        for _ in range(max_new_tokens):
            if seq.size(1) > model.block_size:
                trims += 1
            token = _sample_logits(model, seq, output, generator, temperature, top_k, top_p,
                                   repetition_penalty, ALL_TAG_IDS)
            seq = torch.cat((seq, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
            output.append(token)
            if token == STOP:
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return tok.decode(output), {"latency_seconds": elapsed, "new_tokens": len(output),
                                "context_trim_steps": trims, "fim_emitted": STOP in output,
                                "fim_forced": bool(constrained)}


def generation_metrics(rows: list[dict], training_texts: list[str]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "structural_complete": sum(bool(r["validation"]["valid"]) for r in rows),
        "structural_rate": sum(bool(r["validation"]["valid"]) for r in rows) / max(n, 1),
        "fim_rate": sum(r["fim_emitted"] for r in rows) / max(n, 1),
        "exact_theme_rate": sum(r.get("theme_match", False) for r in rows) / max(n, 1),
        "exact_type_rate": sum(r.get("type_match", False) for r in rows) / max(n, 1),
        "exact_difficulty_rate": sum(r.get("difficulty_match", False) for r in rows) / max(n, 1),
        "distinct_outputs": len({r["raw_generation"] for r in rows}),
        "repeat_rate": 1 - len({r["raw_generation"] for r in rows}) / max(n, 1),
        "mean_latency_seconds": statistics.mean(r["latency_seconds"] for r in rows) if rows else 0.0,
        "mean_new_tokens": statistics.mean(r["new_tokens"] for r in rows if isinstance(r.get("new_tokens"), (int, float))) if any(isinstance(r.get("new_tokens"), (int, float)) for r in rows) else None,
        "mean_context_trim_steps": statistics.mean(r["context_trim_steps"] for r in rows if isinstance(r.get("context_trim_steps"), (int, float))) if any(isinstance(r.get("context_trim_steps"), (int, float)) for r in rows) else None,
        "mean_max_train_trigram_jaccard": statistics.mean(r["max_training_trigram_jaccard"] for r in rows) if rows else 0.0,
    }


def decorate(raw: str, info: dict, *, item: dict, training_texts: list[str], constrained=False) -> dict:
    checked_text = raw
    if "[FIM]" in checked_text:
        checked_text = checked_text[:checked_text.index("[FIM]") + len("[FIM]")]
    validation = validate_generated_quest(checked_text)
    fields = validation["fields"]
    grams = _ngrams(checked_text)
    similarity = max((len(grams & other) / max(1, len(grams | other)) for other in map(_ngrams, training_texts)), default=0.0)
    return {**item, "raw_generation": raw, "validation": validation, **info,
            "constrained_structure": constrained, "max_training_trigram_jaccard": similarity,
            "theme_match": fields.get("TEMA", "").casefold() == item.get("theme", "").casefold(),
            "type_match": fields.get("TIPO", "").casefold() == item.get("type", "").casefold(),
            "difficulty_match": fields.get("DIFICULDADE", "").casefold() == item.get("difficulty", "").casefold()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer()
    original = load_jsonl(RAW)
    training = load_jsonl(MISSION_TRAIN)
    training_texts = [row["response"] for row in training]
    val = {row["record_id"]: row for row in original}
    models = {}
    states = {}
    for name, path in (("v4_best", BEST), ("v4_final", FINAL)):
        models[name], states[name] = load_v4(path, device)
    v3_model, v3_state = load_v3(V3, device)
    models["v3_neural"] = v3_model

    # Reproduce the original V4 evaluation exactly: same checkpoint, validation prompts, seeds and decoder.
    reproduction = []
    originals_by_key = {(row["record_id"], row["seed"]): row for row in original}
    for name in ("v4_best", "v4_final"):
        for row in original:
            raw, info = neural_generate(models[name], tok, row["instruction"], row["seed"])
            record = decorate(raw, info, item={"record_id": row["record_id"], "seed": row["seed"],
                "instruction": row["instruction"], "theme": row["structure"]["fields"].get("TEMA", ""),
                "type": row["structure"]["fields"].get("TIPO", ""),
                "difficulty": row["structure"]["fields"].get("DIFICULDADE", "")},
                training_texts=training_texts)
            record["model"] = name
            record["matches_original_raw"] = raw == originals_by_key[(row["record_id"], row["seed"])]["raw_generation"]
            reproduction.append(record)
    write_jsonl(OUT, "original_12_reproduced.jsonl", reproduction)
    print("Reproduced original 12-prompt baseline for best/final.", flush=True)

    # Small 12-cell temperature/top-k grid on 4 original validation prompts; no test split.
    search_rows = []
    search_prompts = [original[i] for i in (0, 3, 6, 9)]
    grid = list(itertools.product((0.3, 0.5, 0.7, 0.9), (10, 20, 40)))
    for model_name in ("v4_best", "v4_final"):
        for temperature, top_k in grid:
            for row in search_prompts:
                raw, info = neural_generate(models[model_name], tok, row["instruction"], row["seed"],
                    temperature=temperature, top_k=top_k, max_new_tokens=128)
                search_rows.append(decorate(raw, info, item={"model": model_name, "record_id": row["record_id"],
                    "seed": row["seed"], "instruction": row["instruction"],
                    "theme": row["structure"]["fields"].get("TEMA", ""),
                    "type": row["structure"]["fields"].get("TIPO", ""),
                    "difficulty": row["structure"]["fields"].get("DIFICULDADE", ""),
                    "temperature": temperature, "top_k": top_k}, training_texts=training_texts))
    write_jsonl(OUT, "validation_grid_raw.jsonl", search_rows)
    print("Completed temperature/top-k grid.", flush=True)

    # Rank by structural validity, then semantic-label adherence, lower training similarity and latency.
    config_scores = []
    for model_name in ("v4_best", "v4_final"):
        for temperature, top_k in grid:
            rows = [r for r in search_rows if r["model"] == model_name and r["temperature"] == temperature and r["top_k"] == top_k]
            m = generation_metrics(rows, training_texts)
            config_scores.append({"model": model_name, "temperature": temperature, "top_k": top_k,
                                  **m, "label_adherence": statistics.mean(
                                      (r["theme_match"] + r["type_match"] + r["difficulty_match"]) / 3 for r in rows)})
    selected_base = sorted(config_scores, key=lambda r: (-r["structural_rate"], -r["label_adherence"],
        r["mean_max_train_trigram_jaccard"], r["mean_latency_seconds"]))[0]
    selected = {"temperature": selected_base["temperature"], "top_k": selected_base["top_k"],
                "top_p": None, "repetition_penalty": 1.0}

    # Probe optional nucleus and repetition penalty on the tuning prompts only.
    option_rows = []
    option_grid = [(None, 1.0), (0.9, 1.0), (None, 1.1), (0.9, 1.1)]
    for model_name in ("v4_best", "v4_final"):
        for top_p, penalty in option_grid:
            for row in search_prompts:
                raw, info = neural_generate(models[model_name], tok, row["instruction"], row["seed"],
                    temperature=selected["temperature"], top_k=selected["top_k"],
                    top_p=top_p, repetition_penalty=penalty, max_new_tokens=128)
                option_rows.append(decorate(raw, info, item={"model": model_name, "record_id": row["record_id"],
                    "seed": row["seed"], "instruction": row["instruction"],
                    "theme": row["structure"]["fields"].get("TEMA", ""),
                    "type": row["structure"]["fields"].get("TIPO", ""),
                    "difficulty": row["structure"]["fields"].get("DIFICULDADE", ""),
                    "top_p": top_p, "repetition_penalty": penalty}, training_texts=training_texts))
    write_jsonl(OUT, "optional_decoder_grid_raw.jsonl", option_rows)
    optional_scores = []
    for top_p, penalty in option_grid:
        rows = [r for r in option_rows if r["model"] == "v4_best" and r["top_p"] == top_p and r["repetition_penalty"] == penalty]
        m = generation_metrics(rows, training_texts)
        optional_scores.append({"top_p": top_p, "repetition_penalty": penalty, **m})
    chosen_optional = sorted(optional_scores, key=lambda r:(-r["structural_rate"],r["mean_max_train_trigram_jaccard"],r["mean_latency_seconds"]))[0]
    selected.update({"top_p": chosen_optional["top_p"], "repetition_penalty": chosen_optional["repetition_penalty"]})
    print("Completed nucleus/repetition probes.", flush=True)

    # Untouched prompt set: 8 new requests x 2 seeds, paired for best/final/V3/neuro-symbolic.
    hybrid = QuestForgeHybrid(load_planner(HYBRID))
    heldout_rows = []
    for item_index, request_data in enumerate(UNSEEN):
        for seed in (4200 + item_index * 2, 4201 + item_index * 2):
            instruction = (f"Gere uma missão. Tema: {request_data['theme']}. Tipo: {request_data['type']}. "
                           f"Dificuldade: {request_data['difficulty']}. Descrição: {request_data['description']} "
                           f"Universo: {request_data['universe']}. Restrições: {request_data['constraints']}")
            item = {**request_data, "seed": seed, "instruction": instruction, "heldout": True}
            for model_name in ("v4_best", "v4_final", "v3_neural"):
                raw, info = neural_generate(models[model_name], tok, instruction, seed,
                    temperature=selected["temperature"], top_k=selected["top_k"],
                    top_p=selected["top_p"], repetition_penalty=selected["repetition_penalty"],
                    max_new_tokens=128)
                heldout_rows.append(decorate(raw, info, item={**item, "model": model_name},
                                             training_texts=training_texts))
            start = time.perf_counter()
            result = hybrid.generate_one(MissionRequest(request_data["theme"], request_data["type"],
                request_data["difficulty"], request_data["description"], request_data["universe"],
                request_data["constraints"], seed))
            latency = time.perf_counter() - start
            val_result = validate_generated_quest(result["text"])
            fields = result["fields"]
            hrow = {**item, "model": "neuro_symbolic_v2", "raw_generation": result["text"],
                "validation": val_result, "fim_emitted": "[FIM]" in result["text"],
                "fim_forced": False, "new_tokens": None, "context_trim_steps": 0,
                "latency_seconds": latency,
                "theme_match": fields.get("TEMA", "").casefold() == request_data["theme"].casefold(),
                "type_match": fields.get("TIPO", "").casefold() == request_data["type"].casefold(),
                "difficulty_match": fields.get("DIFICULDADE", "").casefold() == request_data["difficulty"].casefold(),
                "description_lexical_hit": any(term.casefold() in result["text"].casefold()
                    for term in request_data["description"].split() if len(term) >= 6),
                "semantic_validation": result.get("semantic_validation"),
                "causal_validation": result.get("causal_validation"),
                "max_training_trigram_jaccard": max((len(_ngrams(result["text"]) & _ngrams(t)) /
                    max(1,len(_ngrams(result["text"]) | _ngrams(t))) for t in training_texts),default=0.0)}
            heldout_rows.append(hrow)
        print(f"Held-out request {item_index + 1}/{len(UNSEEN)} completed.", flush=True)
    write_jsonl(OUT, "heldout_generalization_raw.jsonl", heldout_rows)

    # Structural-only decoding on held-out requests: tags/newlines are constrained, prose is still sampled.
    constrained_rows = []
    for model_name in ("v4_best", "v4_final"):
        for item_index, request_data in enumerate(UNSEEN):
            seed = 5200 + item_index
            instruction = (f"Gere uma missão. Tema: {request_data['theme']}. Tipo: {request_data['type']}. "
                           f"Dificuldade: {request_data['difficulty']}. Descrição: {request_data['description']} "
                           f"Universo: {request_data['universe']}. Restrições: {request_data['constraints']}")
            raw, info = neural_generate(models[model_name], tok, instruction, seed, **selected,
                                        constrained=True, max_new_tokens=128)
            constrained_rows.append(decorate(raw, info, item={**request_data, "model": model_name,
                "seed": seed, "instruction": instruction, "heldout": True},
                training_texts=training_texts, constrained=True))
    write_jsonl(OUT, "heldout_constrained_raw.jsonl", constrained_rows)

    # compact metrics by model, with raw strings preserved separately.
    metric_table = {}
    for model_name in ("v3_neural", "v4_best", "v4_final", "neuro_symbolic_v2"):
        rows = [r for r in heldout_rows if r["model"] == model_name]
        metric_table[model_name] = generation_metrics(rows, training_texts)
        metric_table[model_name]["description_lexical_hits"] = sum(r.get("description_lexical_hit", False) for r in rows)
        metric_table[model_name]["description_lexical_rate"] = metric_table[model_name]["description_lexical_hits"] / max(1, len(rows))
    constrained_metrics = {name: generation_metrics([r for r in constrained_rows if r["model"] == name], training_texts)
                           for name in ("v4_best", "v4_final")}

    summary = {
        "stage": "QuestForgeAI Etapa 22 offline inference evaluation",
        "device": str(device), "reserved_test_splits_opened": False, "training_performed": False,
        "checkpoints_modified": False, "external_services": False,
        "checkpoint_hashes": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
                               (("v4_best", BEST), ("v4_final", FINAL), ("v3", V3), ("hybrid_v2", HYBRID))},
        "v4_best_training_step": states["v4_best"].get("step"),
        "v4_final_training_step": states["v4_final"].get("step"),
        "v3_training_iteration": v3_state.get("iteration"),
        "original_reproduction": {name: {"matches_exact_raw": sum(r["matches_original_raw"] for r in reproduction if r["model"] == name),
                                          "n": len(original)} for name in ("v4_best", "v4_final")},
        "original_failures": [{"record_id": r["record_id"], "seed": r["seed"], "errors": r["structure"]["errors"],
                               "raw_generation": r["raw_generation"]} for r in original if not r["structure"]["valid"]],
        "search": {"validation_record_ids": [r["record_id"] for r in search_prompts],
                   "grid_cells": len(grid), "samples_per_cell_per_checkpoint": len(search_prompts),
                   "scores": config_scores, "selected_base": selected_base,
                   "optional_decoder_scores": optional_scores, "selected": selected},
        "heldout": {"request_count": len(UNSEEN), "seeds_per_request": 2, "rows_per_model": len(UNSEEN)*2,
                    "metrics": metric_table, "request_prompts": UNSEEN},
        "constrained_decoding": {"description": "forces only ordered field tags, newlines and final [FIM]; does not insert field prose",
                                 "metrics": constrained_metrics},
        "caveats": ["Structural validation is not grammatical or causal quality evaluation.",
                    "Exact tag matching does not prove narrative adherence.",
                    "Description lexical hits are a weak automated proxy; qualitative review is reported separately.",
                    "V3 has context 256; V4-A has context 512; decoder crops left context when needed."],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status":"completed", "out":str(OUT), "device":str(device),
        "reproduction":summary["original_reproduction"], "failures":summary["original_failures"],
        "selected":selected, "heldout_metrics":metric_table, "constrained_metrics":constrained_metrics},
        ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
