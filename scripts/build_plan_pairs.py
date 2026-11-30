"""Build plan-conditioned targets from authored and QuestForge-native missions.

Reserved authored test records are never opened. Synthetic test rows are split
and written separately for final evaluation only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import difflib
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api.settings import DEFAULT_CHECKPOINT
from backend.generation.validation import FIELD_TAGS, validate_generated_quest
from backend.hybrid.combinatorial_planner import _agreement_error
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from backend.hybrid.semantic_planner import extract_description_facts
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.conditioned import encode_conditioned_example
from experiments.etapa31_finetune import read_allowed_rows, parse_response

PILOT = ROOT / "dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738"
MISSION_DIR = PILOT / "supervised/authored_missions"
TOKENIZER_PATH = ROOT / "artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json"
GENERAL_CORPORA = (PILOT / "corpora/wikipedia_pt/train.jsonl", PILOT / "corpora/historinhas/train.jsonl")
TAGS = tuple(FIELD_TAGS)
OUTPUT_FIELDS = TAGS[3:]
PROMPT_VERSION = "plan2mission-prompt-v1"
INTENT_VERBS = {
    "investigar": ("investig", "analis", "examinar", "comparar", "verificar", "apurar"),
    "localizar": ("localiz", "encontr", "identific", "rastre", "busc"),
    "recuperar": ("recuper", "resgat", "retir", "recolh"),
    "proteger": ("proteg", "salvaguard", "defend", "preserv"),
    "transportar": ("transport", "conduz", "acompan", "escolt", "transfer"),
    "reparar": ("repar", "restaur", "corrig", "reestabelec"),
    "negociar": ("negoci", "medi", "acord", "concili"),
    "impedir": ("imped", "interromp", "conter", "bloque", "evit"),
    "explorar": ("explor", "map", "percorr", "cartograf"),
    "criar": ("cri", "estabelec", "planej", "organ", "prepar", "desenvolv"),
}
STOP = {"a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "e", "ou", "por", "para", "com", "que", "se", "ao", "aos", "à", "às", "foi", "ser", "são", "está", "estão", "fica", "ficam", "será", "serão", "um", "uma", "mais", "menos"}
EVENT_PT = {"damage": "dano", "threat": "ameaça", "discovery": "descoberta", "missing": "desaparecimento",
            "dispute": "disputa", "failure": "falha", "control": "controle", "rebellion": "rebelião",
            "alteration": "alteração", "obstruction": "bloqueio", "isolation": "isolamento",
            "communication_loss": "perda de contato", "state": "condição ativa", "content": "articulação", "unspecified": "evento não especificado"}


def norm(value: str) -> str:
    return " ".join(re.findall(r"[\wÀ-ÿ]+", str(value).casefold(), flags=re.UNICODE))


def slot(value: str, fallback: str, max_words: int = 2) -> str:
    words = re.findall(r"[\wÀ-ÿ-]+", str(value), flags=re.UNICODE)
    words = [word.strip("-_") for word in words if word.casefold() not in STOP and len(word.strip("-_")) > 1]
    result = " ".join(words[:max_words]).strip()
    return result or fallback


def infer_intent(objective: str, mission_type: str) -> str:
    folded = objective.casefold()
    for intent, fragments in INTENT_VERBS.items():
        if any(fragment in folded for fragment in fragments):
            return intent
    return {"Exploração": "explorar", "Combate": "impedir", "Investigação": "investigar",
            "Sobrevivência": "proteger", "Diplomacia e intriga social": "negociar"}.get(mission_type, "responder")


def plan_slots(fields: dict[str, str], *, motor: dict | None = None) -> dict[str, str]:
    if motor:
        plan = motor["plan"]
        narrative = motor["narrative_plan"]
        facts = narrative.get("facts", {}) or {}
        causal = motor.get("causal_plan", {}) or {}
        difficulty_plan = narrative.get("difficulty_plan", {}) or {}
        event_kind = facts.get("event_kind") or narrative.get("predefined_context_event_kind") or "unspecified"
        slots = {
            "intencao": slot(plan.get("intent", ""), "responder"),
            "evento": slot(EVENT_PT.get(event_kind, event_kind), "evento ativo"),
            "alvo": slot(plan.get("target", ""), "alvo da missão"),
            "local": slot(narrative.get("location") or plan.get("setting", ""), "local não especificado"),
            "obstaculo": slot(plan.get("obstacle") or narrative.get("obstacle", ""), "obstáculo ativo"),
            "risco": slot(difficulty_plan.get("risk") or causal.get("consequence", ""), "risco operacional"),
        }
    else:
        facts = extract_description_facts(fields["CONTEXTO"])
        intent = infer_intent(fields["OBJETIVO"], fields["TIPO"])
        event_kind = facts.get("event_kind", "unspecified")
        # Use compact fact labels and nouns rather than copying the source
        # context sentence into the prompt.
        slots = {
            "intencao": intent,
            "evento": slot(EVENT_PT.get(event_kind, ""), "evento não especificado"),
            "alvo": slot(facts.get("object") or fields["OBJETIVO"], "alvo da missão"),
            "local": slot(facts.get("place") or facts.get("object") or fields["CONTEXTO"], "local não especificado"),
            "obstaculo": slot(fields["OBSTACULO"], "obstáculo ativo"),
            "risco": slot(fields["OBSTACULO"], "risco operacional"),
        }
    if any(not value or len(value.split()) > 5 for value in slots.values()):
        raise ValueError("plan_slot_outside_limit")
    return slots


def prompt_for(fields: dict[str, str], source: str, slots: dict[str, str], *, dropped: set[str] = frozenset()) -> str:
    labels = {"intencao": "intenção", "evento": "evento", "alvo": "alvo", "local": "local", "obstaculo": "obstáculo", "risco": "risco"}
    plan = " | ".join(f"{labels[key]}: {value}" for key, value in slots.items() if key not in dropped)
    return (f"[TEMA] {fields['TEMA']} [DIFICULDADE] {fields['DIFICULDADE']} [TIPO] {fields['TIPO']} "
            f"[FONTE] {source}\n[PLANO] {plan}\n")


def answer_for(fields: dict[str, str]) -> str:
    return "\n".join(f"[{tag}] {fields[tag]}" for tag in OUTPUT_FIELDS) + "\n[FIM]"


def no_answer_leak(prompt: str, fields: dict[str, str]) -> bool:
    p = norm(prompt)
    for tag in OUTPUT_FIELDS:
        value = norm(fields[tag])
        if value and value in p:
            return False
        words = value.split()
        # Reject long copied phrases while allowing short semantic anchors.
        for n in (6, 7, 8):
            if len(words) >= n and any(" ".join(words[i:i+n]) in p for i in range(len(words)-n+1)):
                return False
    return True


def text_issues(fields: dict[str, str], request: dict, plan: dict, narrative: dict) -> list[str]:
    errors = []
    raw = "\n".join(f"[{tag}] {fields[tag]}" for tag in TAGS) + "\n[FIM]"
    if not validate_generated_quest(raw)["valid"]:
        errors.append("structure")
    if fields["TEMA"] != request["theme"] or fields["TIPO"] != request["mission_type"] or fields["DIFICULDADE"] != request["difficulty"]:
        errors.append("request_mismatch")
    prose = " ".join(fields[tag] for tag in OUTPUT_FIELDS)
    if _agreement_error(prose): errors.append("known_agreement_rule")
    if "\ufffd" in prose: errors.append("invalid_utf8")
    if re.search(r"\b(?:um plano para um plano|um acordo sobre um acordo|uma proposta para uma proposta|um objetivo de um objetivo)\b", prose, re.I):
        errors.append("nested_redundancy")
    if any(re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1)+\b", fields[tag], re.I) for tag in OUTPUT_FIELDS):
        errors.append("repeated_word")
    if len(fields["TITULO"]) > 72 or re.search(r"\b(?:de|para|sobre|em|no|na|por|com|entre|até|ao|à)$|:$", fields["TITULO"], re.I):
        errors.append("incomplete_title")
    return errors


def _normalized_mission(fields: dict[str, str]) -> str:
    return "|".join(norm(fields[tag]) for tag in TAGS)


def _plan_signature(record: dict) -> str:
    data = {key: record["slots"][key] for key in sorted(record["slots"])}
    data.update({"family": record["family"], "context": record.get("context_id"),
                 "theme": record["theme"], "type": record["mission_type"], "difficulty": record["difficulty"]})
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def authored_records(rows: dict[str, list[dict]], tokenizer) -> tuple[list[dict], list[dict]]:
    result = {"train": [], "validation": []}
    for split in result:
        for row in rows[split]:
            fields = parse_response(row["response"])
            slots = plan_slots(fields)
            prompt = prompt_for(fields, "autoral", slots)
            if not no_answer_leak(prompt, fields):
                raise ValueError(f"target leak in authored {split}/{row['source_record']}")
            target = answer_for(fields)
            encoded = encode_conditioned_example(row["source_record"], split, prompt, target, tokenizer.encode, 512)
            record = {"source": "autoral", "family": row["family"], "source_record": row["source_record"],
                      "split": split, "theme": fields["TEMA"], "difficulty": fields["DIFICULDADE"],
                      "mission_type": fields["TIPO"], "slots": slots, "prompt": prompt, "target": target,
                      "fields": {tag: fields[tag] for tag in OUTPUT_FIELDS}, "normalized_sha256": row["normalized_sha256"],
                      "input_tokens": encoded.input_tokens, "target_tokens": encoded.target_tokens,
                      "complete_authored_answer_in_prompt": False}
            record["plan_signature"] = _plan_signature(record)
            result[split].append(record)
    return result["train"], result["validation"]


def build_engine(checkpoint: Path) -> QuestForgeHybrid:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Narrative Planner local checkpoint missing: {checkpoint}")
    planner = load_planner(checkpoint)
    planner.eval()
    return QuestForgeHybrid(planner, composition_mode="combinatorial")


def family_splits(seed: int) -> dict[str, set[str]]:
    families = [f"{theme}:{ctx['id']}" for theme, entries in CONTEXTS_BY_THEME.items() for ctx in entries]
    random.Random(seed).shuffle(families)
    n_train = round(len(families) * .8)
    n_val = max(1, round(len(families) * .1))
    return {"train": set(families[:n_train]), "validation": set(families[n_train:n_train+n_val]),
            "test": set(families[n_train+n_val:])}


def generate_motor(limit: int, seed: int, attempt_multiplier: int, tokenizer,
                   checkpoint: Path) -> tuple[dict[str, list[dict]], dict]:
    engine = build_engine(checkpoint)
    contexts = [(theme, ctx) for theme, entries in CONTEXTS_BY_THEME.items() for ctx in entries]
    ctx_split = family_splits(seed)
    types = ["Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social"]
    difficulties = ["Fácil", "Médio", "Difícil"]
    rng = random.Random(seed)
    output = {"train": [], "validation": [], "test": []}
    exact_seen = set()
    plan_outputs = defaultdict(list)
    filters = Counter()
    attempts = 0
    max_attempts = limit * attempt_multiplier
    while sum(len(rows) for rows in output.values()) < limit and attempts < max_attempts:
        index = attempts
        theme, ctx = contexts[index % len(contexts)]
        mission_type = types[(index // len(contexts)) % len(types)]
        difficulty = difficulties[(index // (len(contexts) * len(types))) % len(difficulties)]
        mission_seed = seed * 100000 + index
        attempts += 1
        request = {"theme": theme, "mission_type": mission_type, "difficulty": difficulty}
        try:
            with torch.inference_mode():
                result = engine.generate_one(MissionRequest(theme, mission_type, difficulty, seed=mission_seed, context_id=ctx["id"]))
        except Exception:
            filters["engine_exception"] += 1
            continue
        fields = result["fields"]
        if not result.get("validation", {}).get("valid") or not result.get("causal_validation", {}).get("valid") or not result.get("semantic_validation", {}).get("valid") or not result.get("combinatorial_validation", {}).get("valid"):
            filters["engine_validator"] += 1; continue
        issues = []
        prose = " ".join(fields[tag] for tag in OUTPUT_FIELDS)
        if _agreement_error(prose): issues.append("known_agreement_rule")
        if "\ufffd" in prose: issues.append("invalid_utf8")
        if re.search(r"\b(?:um plano para um plano|um acordo sobre um acordo|uma proposta para uma proposta|um objetivo de um objetivo)\b", prose, re.I): issues.append("nested_redundancy")
        if any(re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1)+\b", fields[tag], re.I) for tag in OUTPUT_FIELDS): issues.append("repeated_word")
        if len(fields["TITULO"]) > 72 or re.search(r"\b(?:de|para|sobre|em|no|na|por|com|entre|até|ao|à)$|:$", fields["TITULO"], re.I): issues.append("incomplete_title")
        if issues:
            filters.update(issues); continue
        slots = plan_slots(fields, motor=result)
        prompt = prompt_for(fields, "motor", slots)
        if not no_answer_leak(prompt, fields): filters["target_phrase_leak"] += 1; continue
        target = answer_for(fields)
        try:
            encoded = encode_conditioned_example(f"motor:{mission_seed}", "motor", prompt, target, tokenizer.encode, 512)
        except ValueError:
            filters["context_overflow"] += 1; continue
        normalized = _normalized_mission(fields)
        if normalized in exact_seen:
            filters["exact_duplicate"] += 1; continue
        record = {"source": "motor_sintetico_proprio", "family": f"context:{theme}:{ctx['id']}",
                  "context_id": ctx["id"], "source_record": f"motor:{mission_seed}",
                  "theme": theme, "difficulty": difficulty, "mission_type": mission_type,
                  "seed": mission_seed, "slots": slots, "prompt": prompt, "target": target,
                  "fields": {tag: fields[tag] for tag in OUTPUT_FIELDS},
                  "frame_id": result.get("narrative_plan", {}).get("frame_id"),
                  "intent": result.get("plan", {}).get("intent"),
                  "causal_route": result.get("causal_plan", {}).get("causal_route", []),
                  "input_tokens": encoded.input_tokens, "target_tokens": encoded.target_tokens,
                  "validator_status": "passed_engine_causal_semantic_combinatorial_grammar",
                  "complete_mission_hardcoded": False}
        record["plan_signature"] = _plan_signature(record)
        family = f"{theme}:{ctx['id']}"
        split = next(name for name, family_set in ctx_split.items() if family in family_set)
        signature = record["plan_signature"]
        # Same plan may have multiple text realizations, but reject near-copy
        # generations and cap repetitions to keep the training set balanced.
        if len(plan_outputs[signature]) >= 8:
            filters["plan_realization_cap"] += 1; continue
        shape = norm(target)
        if any(difflib.SequenceMatcher(None, shape, prior).ratio() >= .965 for prior in plan_outputs[signature]):
            filters["superficial_duplicate"] += 1; continue
        record["split"] = split
        output[split].append(record)
        exact_seen.add(normalized); plan_outputs[signature].append(shape)
        filters["accepted"] += 1
    meta = {"attempts": attempts, "attempt_limit": max_attempts, "accepted": sum(map(len, output.values())),
            "counts_by_split": {name: len(value) for name, value in output.items()},
            "counts_by_context_family": {name: len(value) for name, value in ctx_split.items()},
            "plan_signatures_with_multiple_realizations": sum(len(v) > 1 for v in plan_outputs.values()),
            "max_realizations_for_a_plan": max((len(v) for v in plan_outputs.values()), default=0),
            "filter_counts": dict(filters), "family_splits": {k: sorted(v) for k, v in ctx_split.items()}}
    return output, meta


def replay_records(target_count: int, seed: int, tokenizer) -> list[dict]:
    rng = random.Random(seed + 991)
    candidates = []
    for path in GENERAL_CORPORA:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            if row.get("split") != "train": raise ValueError(f"Non-train general text in {path}")
            text = str(row.get("text", ""))
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if 30 <= len(sentence.split()) <= 120:
                    candidates.append((path.name.split(".")[0], sentence.strip()))
    rng.shuffle(candidates)
    result = []
    for i, (source_name, text) in enumerate(candidates):
        prompt = "[FONTE] replay\n[PLANO] prosa geral em português\n"
        target = text
        try:
            encoded = encode_conditioned_example(f"replay:{i}", "replay", prompt, target, tokenizer.encode, 512)
        except ValueError:
            continue
        result.append({"source": f"replay_geral:{source_name}", "family": f"replay:{source_name}",
                       "source_record": f"replay:{i}", "split": "train", "prompt": prompt,
                       "target": target, "input_tokens": encoded.input_tokens,
                       "target_tokens": encoded.target_tokens, "plan_signature": None})
        if len(result) >= target_count: break
    return result


def eightgrams(records: list[dict]) -> set[tuple[str, ...]]:
    result = set()
    for record in records:
        words = norm(record["target"]).split()
        result.update(tuple(words[i:i+8]) for i in range(max(0, len(words)-7)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5000, help="accepted motor pairs; target range 5000–20000")
    parser.add_argument("--seed", type=int, default=322026)
    parser.add_argument("--max-attempts-multiplier", type=int, default=12)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/etapa32/plan_pairs_2026-11-30")
    args = parser.parse_args()
    if not 1 <= args.limit <= 20000: parser.error("--limit deve estar entre 1 e 20000")
    out_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    out_dir = out_dir.resolve()
    if ROOT / "artifacts" not in out_dir.parents: parser.error("output-dir deve ficar em artifacts/")
    if out_dir.exists() and any(out_dir.iterdir()): parser.error("output-dir já contém arquivos")
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    tokenizer_state = json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))
    tokenizer = ByteBPETokenizer.from_state(tokenizer_state)
    rows = read_allowed_rows()
    authored_train, authored_val = authored_records(rows, tokenizer)
    motor, motor_meta = generate_motor(args.limit, args.seed, args.max_attempts_multiplier, tokenizer, args.checkpoint)
    train = authored_train + motor["train"]
    val = authored_val + motor["validation"]
    test = motor["test"]
    replay_count = max(1, round(len(train) * .1 / .9))
    replay = replay_records(replay_count, args.seed, tokenizer)
    train.extend(replay)
    # Slot dropout is an on-the-fly transformation of training prompts only.
    rng = random.Random(args.seed)
    for record in train:
        if record.get("slots"):
            dropped = {key for key in record["slots"] if rng.random() < .15}
            fields = record.get("fields", {})
            if fields:
                record["training_prompt"] = prompt_for({"TEMA": record["theme"], "DIFICULDADE": record["difficulty"], "TIPO": record["mission_type"]},
                    "autoral" if record["source"] == "autoral" else "motor", record["slots"], dropped=dropped)
            else:
                record["training_prompt"] = record["prompt"]
            record["slot_dropout_fields"] = sorted(dropped)
    # Validation and synthetic-test prompts never receive slot dropout.
    for record in val + test:
        record["training_prompt"] = record["prompt"]
        record["slot_dropout_fields"] = []
    splits = {"train": train, "validation": val, "test": test}
    split_counts = {name: Counter(row["source"] for row in values) for name, values in splits.items()}
    train_families = {r["family"] for r in train if r.get("source") != "replay_geral"}
    val_families = {r["family"] for r in val}
    test_families = {r["family"] for r in test}
    train_signatures = {r["plan_signature"] for r in train if r.get("plan_signature")}
    val_signatures = {r["plan_signature"] for r in val if r.get("plan_signature")}
    test_signatures = {r["plan_signature"] for r in test if r.get("plan_signature")}
    metrics = {"seed": args.seed, "tokenizer_sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest(),
        "planner_checkpoint": str(args.checkpoint), "output_dir": str(out_dir.relative_to(ROOT)),
        "prompt_version": PROMPT_VERSION, "source_manifest_sha256": hashlib.sha256((PILOT / "source_manifest.json").read_bytes()).hexdigest(),
        "authored_missions": {"train": len(authored_train), "validation": len(authored_val), "reserved_test_text_opened": False,
                              "authored_family_overlap_train_validation": len({r['family'] for r in authored_train} & {r['family'] for r in authored_val})},
        "motor": motor_meta,
        "counts_by_split_and_source": {split: dict(counts) for split, counts in split_counts.items()},
        "motor_families_overlap": {"train_validation": len(train_families & val_families),
                                   "train_test": len(train_families & test_families),
                                   "validation_test": len(val_families & test_families)},
        "plan_signature_overlap": {"train_validation": len(train_signatures & val_signatures),
                                   "train_test": len(train_signatures & test_signatures),
                                   "validation_test": len(val_signatures & test_signatures)},
        "eightgram_overlap": {"train_validation": len(eightgrams(train) & eightgrams(val)),
                              "train_test": len(eightgrams(train) & eightgrams(test)),
                              "validation_test": len(eightgrams(val) & eightgrams(test))},
        "replay": {"requested_examples": replay_count, "accepted_examples": len(replay),
                   "sampling_fraction_target": .10, "slot_dropout_probability_train_only": .15},
        # input_tokens is the complete model sequence length minus its final
        # target token; target_tokens is a supervised subset, not an extra span.
        "tokens": {split: {"input": sum(r["input_tokens"] for r in items), "supervised_target": sum(r["target_tokens"] for r in items),
                           "mean_sequence": round(sum(r["input_tokens"] for r in items)/max(1,len(items)),2),
                           "over_512": sum(r["input_tokens"] > 512 for r in items)} for split,items in splits.items()},
        "complete_mission_hardcoded": False, "synthetic_source_notice": "motor examples are generated by this repository's own QuestForgeHybrid combinatorial engine; not human-authored/external",
        "elapsed_seconds": time.perf_counter()-start}
    for split, records in splits.items():
        (out_dir / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in records), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "samples.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in (motor["train"][:5]+motor["validation"][:2])), encoding="utf-8")
    report_dir = ROOT / "reports"; report_dir.mkdir(exist_ok=True)
    report_path = report_dir / "02_dados.json"
    report_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Fase 2 — Pares plano→missão", "", f"- Seed: `{args.seed}`", f"- Motor sintético aceito: **{motor_meta['accepted']} / {args.limit}**",
          f"- Tentativas: {motor_meta['attempts']} / {motor_meta['attempt_limit']}",
          f"- Teste autoral lido: **não**; 50 registros reservados pelo manifesto.",
          "- Os exemplos `motor_sintetico_proprio` são dados sintéticos destilados do motor QuestForgeAI local.",
          "", "```json", json.dumps(metrics, ensure_ascii=False, indent=2), "```", ""]
    (report_dir / "02_dados.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"motor_accepted": motor_meta["accepted"], "target": args.limit,
                      "filter_counts": motor_meta["filter_counts"], "elapsed_seconds": metrics["elapsed_seconds"],
                      "report": str(report_path.relative_to(ROOT))}, ensure_ascii=True))
    return 0 if motor_meta["accepted"] >= 5000 and len(replay) == replay_count else 2


if __name__ == "__main__":
    raise SystemExit(main())
