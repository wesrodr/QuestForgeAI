"""Generate and quality-gate deterministic supervision from the local planner.

No language model, external service, training run, or checkpoint write occurs here.
The neural Narrative Planner participates in intent selection; the local causal and
combinatorial components produce the structured plan and the symbolic realization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from backend.hybrid.realization import serialize_text

THEMES = ("Fantasia", "Medieval", "Ficção científica", "Futurista")
TYPES = ("Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social")
DIFFICULTIES = ("Fácil", "Médio", "Difícil")
CHECKPOINT = ROOT / "checkpoints/hybrid/narrative_planner_best_v2.pt"
BASE_SEED = 2_028_120_200
TARGET_PAIRS = 6_000
MAX_PAIRS = 8_000
MAX_ATTEMPTS = 30_000
EVENT_COMPATIBLE_INTENTS = {
    "state": {"explorar", "investigar"},
    "threat": {"impedir", "proteger", "investigar", "negociar", "transportar"},
    "discovery": {"explorar", "investigar", "localizar", "recuperar", "proteger"},
    "dispute": {"impedir", "proteger", "investigar", "negociar", "criar"},
    "missing": {"investigar", "localizar", "recuperar", "proteger", "transportar"},
    "content": {"investigar", "negociar", "criar", "proteger"},
    "alteration": {"explorar", "investigar", "proteger", "reparar", "impedir"},
    "failure": {"investigar", "reparar", "proteger", "impedir"},
    "exploration": {"explorar", "investigar", "localizar", "proteger", "transportar"},
    "rebellion": {"proteger", "impedir", "investigar", "negociar"},
    "control": {"investigar", "proteger", "impedir", "negociar", "reparar", "criar"},
    "isolation": {"explorar", "investigar", "localizar", "proteger", "transportar", "recuperar"},
}
TYPE_COMPATIBLE_EVENT_KINDS = {
    "exploracao": {"state", "discovery", "exploration", "isolation", "missing"},
    "combate": {"threat", "dispute", "rebellion", "control"},
    "investigacao": {"state", "threat", "discovery", "dispute", "missing", "content",
                     "alteration", "failure", "exploration", "rebellion", "control", "isolation"},
    "sobrevivencia": {"threat", "failure", "alteration", "isolation"},
    "diplomacia e intriga social": {"dispute", "content", "control", "threat", "rebellion"},
}
TYPE_EVENT_CONTEXT_OVERRIDES = {
    ("sobrevivencia", "missing"): {"corte-desaparecimento", "caravana-desaparecida", "nave-desaparecida"},
    ("sobrevivencia", "discovery"): {"portal-dimensional"},
}


def canonical(value: object) -> str:
    text = unicodedata.normalize("NFD", str(value or "").casefold())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def target_text(fields: dict) -> str:
    return "\n".join(f"[{tag}] {fields[tag]}" for tag in
                      ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")) + "\n[FIM]"


def five_shingles(text: str) -> set[str]:
    words = canonical(text).split()
    return {" ".join(words[i:i + 5]) for i in range(max(0, len(words) - 4))}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def context_families() -> dict[str, str]:
    """Assign whole contexts per theme to a deterministic 6:1:1 family split."""
    mapping = {}
    for theme in THEMES:
        contexts = sorted(CONTEXTS_BY_THEME[theme], key=lambda item: item["id"])
        order = sorted(contexts, key=lambda item: digest("v58-family-split:" + item["id"]))
        for index, context in enumerate(order):
            partition = "train" if index < 6 else ("validation" if index == 6 else "test")
            mapping[context["id"]] = partition
    return mapping


def result_components(result: dict) -> dict:
    plan = result["plan"]
    narrative = result["narrative_plan"]
    causal = result["causal_plan"]
    return {
        "context_id": result["context_id"],
        "theme": result["fields"]["TEMA"],
        "mission_type": result["fields"]["TIPO"],
        "difficulty": result["fields"]["DIFICULDADE"],
        "intent": plan.get("intent"),
        "target": plan.get("target"),
        "event": narrative.get("event"),
        "event_kind": (narrative.get("causal_structure") or {}).get("event_kind"),
        "strategy": narrative.get("causal_strategy"),
        "route": [step.get("action", step.get("name", "")) if isinstance(step, dict) else str(step)
                  for step in causal.get("actions", [])] or result["composition"].get("causal_route", []),
        "objective": narrative.get("objective"),
        "obstacle": narrative.get("obstacle"),
        "difficulty_plan": narrative.get("difficulty_plan", {}),
        "consequence": narrative.get("consequence"),
        "reward_condition": (narrative.get("causal_structure") or {}).get("reward_condition"),
        "reward": narrative.get("reward"),
    }


def plan_key(components: dict) -> str:
    # Title wording is intentionally excluded: changing it alone is not a new plan.
    return digest(stable_json(components))


def causal_key(components: dict) -> str:
    return digest(stable_json({key: components.get(key) for key in (
        "context_id", "event_kind", "intent", "strategy", "route", "obstacle", "consequence"
    )}))


def quality_errors(result: dict, request: MissionRequest) -> list[str]:
    errors = []
    fields = result.get("fields", {})
    wanted = ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")
    if any(not str(fields.get(key, "")).strip() for key in wanted):
        errors.append("missing_required_field")
    if [line.split("]", 1)[0] + "]" for line in result.get("text", "").splitlines()] != [
            "[TEMA]", "[DIFICULDADE]", "[TIPO]", "[TITULO]", "[CONTEXTO]", "[OBJETIVO]", "[OBSTACULO]", "[RECOMPENSA]", "[FIM]"]:
        errors.append("serialized_field_order_or_count")
    if any("\ufffd" in str(fields.get(key, "")) for key in wanted):
        errors.append("replacement_character")
    if any(re.search(r"\{[^}]+\}|\[[A-Z_]+\]", str(fields.get(key, ""))) for key in wanted):
        errors.append("unresolved_placeholder_or_control_tag")
    if len(fields.get("TITULO", "").split()) < 2:
        errors.append("title_too_short")
    for key in ("CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"):
        if len(fields.get(key, "").split()) < 7:
            errors.append("field_too_short:" + key)
    if fields.get("TEMA") != request.theme or fields.get("TIPO") != request.mission_type or fields.get("DIFICULDADE") != request.difficulty:
        errors.append("conditioning_mismatch")
    for check in ("validation", "causal_validation", "semantic_validation", "combinatorial_validation"):
        value = result.get(check)
        if not value or value.get("valid") is not True:
            errors.append("validator_failed:" + check)
    diff_plan = result.get("narrative_plan", {}).get("difficulty_plan", {})
    expected_steps = {"Fácil": 2, "Médio": 3, "Difícil": 4}.get(request.difficulty)
    if diff_plan.get("step_count") != expected_steps:
        errors.append("difficulty_steps_mismatch")
    structure = result.get("narrative_plan", {}).get("causal_structure", {})
    event_kind = structure.get("event_kind")
    intent = result.get("plan", {}).get("intent")
    type_key = canonical(request.mission_type)
    compatible_kinds = TYPE_COMPATIBLE_EVENT_KINDS.get(type_key, set())
    context_id = result.get("context_id")
    override = TYPE_EVENT_CONTEXT_OVERRIDES.get((type_key, event_kind))
    if event_kind not in compatible_kinds and override is None:
        errors.append(f"mission_type_incompatible_with_context_event:{type_key}:{event_kind}")
    if override is not None and context_id not in override:
        errors.append(f"context_does_not_support_mission_type:{type_key}:{context_id}")
    if event_kind in EVENT_COMPATIBLE_INTENTS and intent not in EVENT_COMPATIBLE_INTENTS[event_kind]:
        errors.append(f"intent_incompatible_with_context_event:{event_kind}:{intent}")
    return errors


def sft_realization(result: dict) -> tuple[dict, str, list[str]]:
    """Use planned reward directly, omitting a boilerplate success prefix that duplicates it."""
    fields = dict(result["fields"])
    reward = str(result["narrative_plan"].get("reward", "")).strip().rstrip(" .")
    if reward:
        fields["RECOMPENSA"] = reward[0].upper() + reward[1:] + "."
    return fields, serialize_text(fields), (["removed_redundant_success_prefix; retained planned reward clause"] if reward else [])


def generate(args) -> dict:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"official planner checkpoint missing: {CHECKPOINT}")
    if not 3_000 <= args.target_pairs <= args.max_pairs <= MAX_PAIRS:
        raise ValueError(f"target-pairs must be between 3000 and max-pairs (at most {MAX_PAIRS})")
    if args.max_attempts > MAX_ATTEMPTS:
        raise ValueError(f"max-attempts cannot exceed bounded limit {MAX_ATTEMPTS}")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    engine = QuestForgeHybrid(load_planner(CHECKPOINT), composition_mode="combinatorial")
    split_by_context = context_families()
    request_grid = [(theme, context, mission_type, difficulty)
                    for theme in THEMES for context in CONTEXTS_BY_THEME[theme]
                    for mission_type in TYPES for difficulty in DIFFICULTIES]
    raw_rows = []
    attempts = 0
    failures = Counter()
    rejected = Counter()
    exact_seen = set()
    near_seen: dict[str, list[set[str]]] = defaultdict(list)
    near_index: dict[str, dict[str, set[int]]] = defaultdict(dict)
    plan_counts = Counter()
    started = time.perf_counter()
    request_index = 0
    round_index = 0
    while attempts < args.max_attempts and len(raw_rows) < args.target_pairs:
        grid_order = sorted(request_grid, key=lambda entry: digest(
            f"v58-round:{round_index}:{entry[1]['id']}:{entry[2]}:{entry[3]}"))
        for theme, context, mission_type, difficulty in grid_order:
            if attempts >= args.max_attempts or len(raw_rows) >= args.target_pairs:
                break
            seed = args.base_seed + request_index
            request_index += 1
            attempts += 1
            req = MissionRequest(theme, mission_type, difficulty, seed=seed, context_id=context["id"])
            try:
                result = engine.generate_one(req)
            except Exception as exc:  # bounded failures are counted for the report
                failures[type(exc).__name__ + ":" + str(exc).split(":", 1)[0][:100]] += 1
                continue
            errors = quality_errors(result, req)
            if errors:
                rejected.update(errors)
                continue
            sft_fields, sft_text, realization_changes = sft_realization(result)
            components = result_components(result)
            key = plan_key(components)
            if plan_counts[key] >= args.max_realizations_per_plan:
                rejected["plan_realization_cap"] += 1
                continue
            text = result["text"]
            training_target = target_text(sft_fields)
            normalized = canonical(training_target)
            if normalized in exact_seen:
                rejected["exact_text_duplicate"] += 1
                continue
            shingles = five_shingles(training_target)
            family_id = "context:" + context["id"]
            family_index = near_index[family_id]
            near_duplicate = False
            possible_prior = set().union(*(family_index.get(shingle, set()) for shingle in shingles)) if shingles else set()
            for prior_index in possible_prior:
                prior = near_seen[family_id][prior_index]
                union = shingles | prior
                if union and len(shingles & prior) / len(union) >= args.near_duplicate_jaccard:
                    near_duplicate = True
                    break
            if near_duplicate:
                rejected["near_surface_duplicate_jaccard_0.90"] += 1
                continue
            exact_seen.add(normalized)
            row_index = len(near_seen[family_id])
            near_seen[family_id].append(shingles)
            for shingle in shingles:
                family_index.setdefault(shingle, set()).add(row_index)
            plan_counts[key] += 1
            family = family_id
            raw_rows.append({
                "example_id": "comb:" + digest(f"{seed}:{key}")[:16],
                "seed": seed,
                "seed_mode": "generated_deterministically; no manual seed was altered",
                "family_id": family,
                "split": split_by_context[context["id"]],
                "plan_id": "plan:" + key[:16],
                "plan_realization_index": plan_counts[key],
                "causal_signature": "causal:" + causal_key(components),
                "request": {"theme": theme, "mission_type": mission_type, "difficulty": difficulty,
                            "context_id": context["id"], "context_label": context["label"],
                            "context_in": context["event"]},
                "text": text,
                "training_text": sft_text,
                "training_target": training_target,
                "fields": result["fields"],
                "training_fields": sft_fields,
                "training_realization_changes": realization_changes,
                "plan": result["plan"],
                "causal_plan": result["causal_plan"],
                "narrative_plan": result["narrative_plan"],
                "composition": result["composition"],
                "validated_components": components,
                "validation": {key: result[key] for key in (
                    "validation", "causal_validation", "semantic_validation", "combinatorial_validation")},
            })
        round_index += 1

    elapsed = time.perf_counter() - started
    inventory = {
        "stage": "V5.8 Etapa 2 combinatorial supervision data preparation",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "capacity_target_reached" if len(raw_rows) >= args.target_pairs else "bounded_search_exhausted",
        "motor": "local QuestForgeHybrid composition_mode=combinatorial; neural NarrativePlanner V2 selects intent; local symbolic and causal planners compose and validate",
        "external_ai_or_models": False,
        "training_started": False,
        "architecture_tokenizer_checkpoint_modified": False,
        "checkpoint": "checkpoints/hybrid/narrative_planner_best_v2.pt",
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "seed_policy": {"base_seed": args.base_seed, "manual_seed_changed": False,
                        "reproducibility": "same code, source checkpoint, knowledge/context files and deterministic generation order"},
        "universe": {"themes": list(THEMES), "mission_types": list(TYPES), "difficulties": list(DIFFICULTIES),
                     "predefined_contexts": len(request_grid) // (len(TYPES) * len(DIFFICULTIES)),
                     "context_type_difficulty_conditions": len(request_grid)},
        "search": {"attempts": attempts, "generation_failures": sum(failures.values()),
                   "generation_failure_reasons": dict(failures), "quality_or_dedup_rejections": dict(rejected),
                   "target_pairs": args.target_pairs, "max_attempts": args.max_attempts,
                   "max_realizations_per_plan": args.max_realizations_per_plan,
                   "near_duplicate_jaccard_threshold": args.near_duplicate_jaccard,
                   "elapsed_seconds": round(elapsed, 3)},
        "dataset": {"accepted_raw_pairs": len(raw_rows), "unique_plans": len(plan_counts),
                    "unique_causal_signatures": len({row["causal_signature"] for row in raw_rows}),
                    "unique_context_families": len({row["family_id"] for row in raw_rows}),
                    "maximum_realizations_per_plan": max(plan_counts.values(), default=0),
                    "split_pairs": dict(Counter(row["split"] for row in raw_rows)),
                    "split_families": {name: sorted({row["family_id"] for row in raw_rows if row["split"] == name})
                                        for name in ("train", "validation", "test")}},
        "prior_capacity_reference": {"historical_stage28_1": "480 contexts/types/difficulties; 458 distinct causal structures in prior sample",
                                     "interpretation": "historical count is not the capacity limit; this run measures bounded capacity over multiple deterministic seeds"},
    }
    write_jsonl(args.raw_out, raw_rows)
    write_json(args.inventory_out, inventory)
    write_json(args.provenance_out, {
        "dataset_id": "questforgeai_combinatorial_mission_supervision",
        "dataset_version": "0.1-experimental",
        "origin": "synthetic_local_engine_generated",
        "creator": "QuestForgeAI local combinatorial narrative engine",
        "neural_component": "authorial Narrative Planner V2 selects intent only",
        "text_realizer": "local symbolic realization; no external API, model, or LLM",
        "academic_authorization": {
            "status": "confirmed_by_user_declaration",
            "scope": "user reports that the professor permits missions generated by the author's own combinatorial engine as supervised data for the authorial Transformer",
            "evidence_document": None,
            "note": "No documentary evidence was supplied; this records the user's declaration only."
        },
        "training_intent": "future supervised fine-tuning; training has not started",
        "limits": ["synthetic output is not a human reference", "automatic validation is not qualitative certification"],
        "generation": {"accepted_raw_pairs": len(raw_rows), "unique_plans": inventory["dataset"]["unique_plans"],
                       "unique_causal_signatures": inventory["dataset"]["unique_causal_signatures"],
                       "max_realizations_per_plan": inventory["dataset"]["maximum_realizations_per_plan"],
                       "source_checkpoint": inventory["checkpoint"],
                       "source_checkpoint_sha256": inventory["checkpoint_sha256"],
                       "seed_base": args.base_seed, "attempts": inventory["search"]["attempts"]}
    })
    return inventory


def five_gram_jaccard(a: str, b: str) -> float:
    wa, wb = canonical(a).split(), canonical(b).split()
    sa = {" ".join(wa[i:i + 5]) for i in range(max(0, len(wa) - 4))}
    sb = {" ".join(wb[i:i + 5]) for i in range(max(0, len(wb) - 4))}
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def prepare(args) -> dict:
    rows = read_jsonl(args.raw_in)
    split_by_context = context_families()
    gold_rows, silver_rows = [], []
    reason_counts = Counter()
    seen_texts = set()
    counts_by_plan = Counter()
    for source in rows:
        request = source["request"]
        context_id = request["context_id"]
        errors = []
        if source["split"] != split_by_context.get(context_id):
            errors.append("family_split_assignment_mismatch")
        if source["family_id"] != "context:" + context_id:
            errors.append("family_id_mismatch")
        if source["plan_realization_index"] > 2:
            errors.append("more_than_two_realizations_for_plan")
        fields = source.get("training_fields", source["fields"])
        normalized = canonical(target_text(fields))
        if normalized in seen_texts:
            errors.append("exact_duplicate")
        seen_texts.add(normalized)
        expected = ["TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"]
        if any(not fields.get(name) for name in expected):
            errors.append("empty_field")
        if any(not check.get("valid") for check in source["validation"].values()):
            errors.append("validator_not_accepted")
        if errors:
            reason_counts.update(errors)
            continue
        counts_by_plan[source["plan_id"]] += 1
        text = source.get("training_text", source["text"])
        context_in = (f"[TEMA] {request['theme']}\n[TIPO] {request['mission_type']}\n"
                      f"[DIFICULDADE] {request['difficulty']}\n[CONTEXTO_IN] {request['context_in']}")
        target = target_text(fields)
        row = {
            "example_id": source["example_id"], "plan_id": source["plan_id"],
            "plan_realization_index": source["plan_realization_index"],
            "family_id": source["family_id"], "causal_signature": source["causal_signature"],
            "split": source["split"], "seed": source["seed"],
            "theme": request["theme"], "mission_type": request["mission_type"],
            "difficulty": request["difficulty"], "context_id": context_id,
            "context_in": context_in, "target": target,
            "target_sha256": digest(target), "context_sha256": digest(context_in),
            "source": {"kind": "synthetic_planner_derived", "motor": "QuestForgeAI QuestForgeHybrid combinatorial",
                       "version": source["narrative_plan"].get("composition_version"),
                       "planner_checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                       "academic_authorization": "user_declaration_professor_permits_own_combinatorial_missions_for_supervision",
                       "not_human_authored_reference": True,
                       "no_external_api_or_model": True},
            "validator_labels": {name: "weak_automatic_pipeline_validation" for name in source["validation"]},
        }
        silver_rows.append({**row, "raw_text": source["text"], "training_text": text,
                            "training_realization_changes": source.get("training_realization_changes", []),
                            "raw_components": source["validated_components"],
                            "raw_plan": source["plan"], "raw_causal_plan": source["causal_plan"]})
        gold_rows.append(row)

    # Leakage checks at context-family level; five-word shingles are an additional audit,
    # not a claim of semantic independence.
    split_families = {split: {row["family_id"] for row in gold_rows if row["split"] == split}
                      for split in ("train", "validation", "test")}
    family_overlaps = {f"{a}:{b}": sorted(split_families[a] & split_families[b])
                       for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    shingles = {split: set() for split in split_families}
    for row in gold_rows:
        words = canonical(row["target"]).split()
        shingles[row["split"]].update(" ".join(words[i:i + 5]) for i in range(max(0, len(words) - 4)))
    overlap_shingles = {f"{a}:{b}": len(shingles[a] & shingles[b])
                        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    tokenizer_path = ROOT / "artifacts/v5/tokenizer/tokenizer.json"
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if args.expected_tokenizer_sha256 and tokenizer_hash != args.expected_tokenizer_sha256:
        raise RuntimeError("Frozen tokenizer hash differs from the declared V5.8 accounting input.")
    token_report = {"method": "frozen V5 byte-BPE tokenizer encode(); no weights/model loaded or changed",
                    "tokenizer_path": "artifacts/v5/tokenizer/tokenizer.json",
                    "tokenizer_sha256": tokenizer_hash}
    try:
        from backend.training.v5_tokenizer import V5ByteBPETokenizer
        tokenizer = V5ByteBPETokenizer.load(ROOT / "artifacts/v5/tokenizer/tokenizer.json")
        by_split = {}
        for split in ("train", "validation", "test"):
            part = [row for row in gold_rows if row["split"] == split]
            prompts = sum(len(tokenizer.encode(row["context_in"])) for row in part)
            targets = sum(len(tokenizer.encode(row["target"] + "\n[EOS]")) for row in part)
            over = sum(len(tokenizer.encode(row["context_in"])) + len(tokenizer.encode(row["target"] + "\n[EOS]")) > 512 for row in part)
            by_split[split] = {"examples": len(part), "conditioning_tokens": prompts,
                               "supervised_target_tokens_including_fim_eos": targets,
                               "combined_tokens_max_512_violations": over}
        token_report["splits"] = by_split
        token_report["total_examples"] = len(gold_rows)
        token_report["total_supervised_target_tokens"] = sum(v["supervised_target_tokens_including_fim_eos"] for v in by_split.values())
        token_report["note"] = "Counts are for accounting only; no training was started."
    except Exception as exc:
        token_report["tokenizer_count_error"] = f"{type(exc).__name__}: {exc}"

    report = {
        "stage": "V5.8 Etapa 2 Silver/Gold preparation",
        "academic_authorization": {"status": "recorded_from_user_declaration",
                                   "scope": "the professor permits locally generated missions from the author's own combinatorial engine as supervision for the authorial Transformer",
                                   "documentary_evidence": None,
                                   "note": "No professor document or independent proof was supplied; this is not represented as one."},
        "provenance": {"origin": "synthetic_local_engine_generated", "external_apis": False,
                       "external_models_or_llms": False, "human_reference": False,
                       "engine_uses_neural_planner_v2_for_intent": True,
                       "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()},
        "deterministic_quality_rules": {"context_event_intent_compatibility": "explicit allow-list by source context event kind; no complete mission templates added",
                                        "reward_realization": "use the planner's reward proposition directly; remove repeated generic success preamble",
                                        "original_motor_output_preserved_in_silver": True},
        "counts": {"bronze_generated": len(rows), "silver_accepted": len(silver_rows), "gold_pairs": len(gold_rows),
                   "rejected": len(rows) - len(silver_rows), "rejection_reasons": dict(reason_counts),
                   "unique_plans": len({row["plan_id"] for row in gold_rows}),
                   "unique_causal_signatures": len({row["causal_signature"] for row in gold_rows}),
                   "max_pairs_per_plan": max(counts_by_plan.values(), default=0),
                   "text_distinct": len({canonical(row["target"]) for row in gold_rows})},
        "partition": {split: {"pairs": sum(row["split"] == split for row in gold_rows),
                              "families": len(split_families[split]),
                              "contexts": sorted({row["context_id"] for row in gold_rows if row["split"] == split})}
                      for split in ("train", "validation", "test")},
        "leakage_audit": {"context_family_overlap": family_overlaps,
                          "overlapping_five_word_shingles_between_partitions": overlap_shingles,
                          "interpretation": "Context families are split as groups. Cross-partition n-gram overlap reflects shared engine phrasing and is reported as a limitation; it is not evidence of source-record leakage."},
        "token_accounting": token_report,
        "limitations": ["The generated outputs are synthetic, not human-approved reference prose.",
                        "Automatic validators are weak filters and do not substitute for qualitative review.",
                        "The planner's source context relation is not a human-verified causal fact.",
                        "A context-held-out split does not prove generalization to unseen causal mechanisms."],
        "training_started": False,
    }
    write_jsonl(args.silver_out, silver_rows)
    write_jsonl(args.gold_out, gold_rows)
    write_json(args.report_out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    generation = sub.add_parser("generate")
    generation.add_argument("--target-pairs", type=int, default=None)
    generation.add_argument("--max-pairs", type=int, default=None)
    generation.add_argument("--max-attempts", type=int, default=None)
    generation.add_argument("--max-realizations-per-plan", type=int, default=None)
    generation.add_argument("--base-seed", type=int, default=None)
    generation.add_argument("--near-duplicate-jaccard", type=float, default=None)
    generation.add_argument("--raw-out", type=Path, default=ROOT / "dataset/bronze_combinatorial/missions/generated_raw.jsonl")
    generation.add_argument("--inventory-out", type=Path, default=ROOT / "reports/v58_combinatorial_inventory.json")
    generation.add_argument("--provenance-out", type=Path, default=ROOT / "dataset/bronze_combinatorial/missions/provenance.json")
    processing = sub.add_parser("prepare")
    processing.add_argument("--raw-in", type=Path, default=ROOT / "dataset/bronze_combinatorial/missions/generated_raw.jsonl")
    processing.add_argument("--expected-tokenizer-sha256", default=None)
    processing.add_argument("--silver-out", type=Path, default=ROOT / "dataset/silver/combinatorial/approved.jsonl")
    processing.add_argument("--gold-out", type=Path, default=ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl")
    processing.add_argument("--report-out", type=Path, default=ROOT / "reports/v58_combinatorial_quality_leakage_tokens.json")
    args = parser.parse_args()
    import yaml
    pipeline_params = yaml.safe_load((ROOT / "params_v58_combinatorial.yaml").read_text(encoding="utf-8"))["combinatorial_supervision"]
    if args.phase == "generate":
        args.target_pairs = args.target_pairs if args.target_pairs is not None else pipeline_params["target_pairs"]
        args.max_pairs = args.max_pairs if args.max_pairs is not None else pipeline_params["max_pairs"]
        args.max_attempts = args.max_attempts if args.max_attempts is not None else pipeline_params["max_attempts"]
        args.max_realizations_per_plan = (args.max_realizations_per_plan if args.max_realizations_per_plan is not None
                                          else pipeline_params["max_realizations_per_plan"])
        args.base_seed = args.base_seed if args.base_seed is not None else pipeline_params["base_seed"]
        args.near_duplicate_jaccard = (args.near_duplicate_jaccard if args.near_duplicate_jaccard is not None
                                       else pipeline_params["near_duplicate_jaccard"])
    elif args.expected_tokenizer_sha256 is None:
        args.expected_tokenizer_sha256 = (ROOT / "configs/v58_tokenizer.sha256").read_text(encoding="ascii").strip()
    result = generate(args) if args.phase == "generate" else prepare(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
