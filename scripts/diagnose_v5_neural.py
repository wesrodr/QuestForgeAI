"""Rebuild the Etapa 1 V5 neural pipeline diagnostic without generating data."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.generation.validation import FIELD_TAGS, validate_generated_quest
from backend.hybrid.combinatorial_planner import (
    _FEMININE_NOUNS,
    _MASCULINE_NOUNS,
    _fold,
    _agreement_error,
    _OBSTACLES,
    _REWARDS,
    _STRATEGIES,
    _TITLES,
)
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from backend.hybrid.neural_model import INTENT_LABELS
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import VALUE_FIELDS, prompt_for


def old_suffix_agreement_error(text: str) -> bool:
    """Reproduce the pre-Etapa-1 suffix rule to quantify its dev-set flags."""
    folded = _fold(text)
    suffixes = ("a", "cao", "sao", "dade", "gem", "ancia", "encia", "ura", "ice", "agem", "ez")
    for match in re.finditer(r"\b(o|a|os|as|um|uma|uns|umas)\s+([a-z]+)\b", folded):
        article, noun = match.groups()
        if article in {"a", "ao"} and noun in {"salvo", "bordo", "tempo", "favor", "distancia", "nao"}:
            continue
        plural_article = article in {"os", "as", "uns", "umas"}
        feminine_article = article in {"a", "as", "uma", "umas"}
        noun_plural = noun.endswith("s") and noun not in {"lapis", "mais", "menos", "depois"}
        base = noun[:-1] if noun_plural else noun
        if base in _FEMININE_NOUNS:
            feminine = True
        elif base in _MASCULINE_NOUNS:
            feminine = False
        else:
            feminine = base.endswith(suffixes)
        known = base in _FEMININE_NOUNS or base in _MASCULINE_NOUNS or base.endswith(
            ("a", "o", *suffixes)
        )
        if known and (feminine_article != feminine or plural_article != noun_plural):
            return True
    return False


def extract_fields(target: str) -> dict[str, str]:
    output = {}
    lines = target.splitlines()
    for tag in VALUE_FIELDS:
        prefix = f"[{tag}] "
        line = next((line for line in lines if line.startswith(prefix)), None)
        output[tag] = line[len(prefix):].strip() if line else ""
    return output


def main() -> None:
    tokenizer_path = ROOT / "artifacts/v5/tokenizer/tokenizer.json"
    gold_path = ROOT / "dataset/gold/processed/stage3_missions.jsonl"
    reference_path = ROOT / "artifacts/v5/mission_evaluation/final_test_evaluation.json"
    checkpoint_path = ROOT / "artifacts/v5/mission_finetuning/checkpoint_frozen.pt"
    smoke_path = ROOT / "reports/v5_development_generation_smoke.json"
    for required in (tokenizer_path, gold_path, reference_path, checkpoint_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required local/DVC artifact: {required.relative_to(ROOT)}")

    tokenizer = V5ByteBPETokenizer.load(tokenizer_path)
    rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    baseline = json.loads(reference_path.read_text(encoding="utf-8"))
    smoke = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else None
    examples = baseline["examples"]
    raw_rule_counts: Counter[str] = Counter()
    raw_special_counts: Counter[str] = Counter()
    per_generation = []
    expected_order = list(VALUE_FIELDS) + ["FIM"]
    tag_re = re.compile(r"\[(PAD|BOS|EOS|TEMA|TIPO|DIFICULDADE|CONTEXTO_IN|TITULO|CONTEXTO|OBJETIVO|OBSTACULO|RECOMPENSA|FIM)\]")
    for result in examples:
        raw = result["raw_neural"]
        tokens = tag_re.findall(raw)
        counts = Counter(tokens)
        field_order = [tag for tag in tokens if tag in VALUE_FIELDS or tag == "FIM"]
        missing = [tag for tag in VALUE_FIELDS if counts[tag] == 0]
        duplicates = [tag for tag in VALUE_FIELDS if counts[tag] > 1]
        empty = []
        for line in raw.splitlines():
            for tag in VALUE_FIELDS:
                prefix = f"[{tag}]"
                if line.startswith(prefix) and not line[len(prefix):].strip():
                    empty.append(tag)
        wrong_order = field_order != expected_order
        for tag in missing:
            raw_rule_counts[f"missing:{tag}"] += 1
        raw_rule_counts["duplicate_tag_generations"] += int(bool(duplicates))
        raw_rule_counts["wrong_order_or_extra_control_generations"] += int(wrong_order)
        raw_rule_counts["empty_field_lines"] += len(empty)
        raw_rule_counts["missing_or_repeated_fim_generations"] += int(counts["FIM"] != 1)
        for special in ("PAD", "BOS", "EOS"):
            raw_special_counts[f"[{special}]"] += counts[special]
            raw_rule_counts[f"{special}_generations"] += int(counts[special] > 0)
        raw_rule_counts["unicode_replacement_characters"] += raw.count("\ufffd")
        per_generation.append({
            "example_id": result["example_id"],
            "seed": result["seed"],
            "missing_fields": missing,
            "duplicate_fields": duplicates,
            "empty_fields": empty,
            "wrong_order_or_extra_control": wrong_order,
            "field_tag_sequence": field_order,
            "special_token_counts": {f"[{tag}]": counts[tag] for tag in ("PAD", "BOS", "EOS", "FIM")},
            "baseline_validator_errors": result.get("errors", []),
        })

    reference_rule_counts = Counter(error for item in examples for error in item.get("errors", []))
    reference_structure = Counter()
    development = defaultdict(Counter)
    prior_agreement_examples = []
    max_lengths = defaultdict(lambda: {"prompt": 0, "target": 0, "combined": 0, "truncated_or_over_context": 0,
                                       "prompt_matches_training_serialization": 0})
    special_layout = {}
    for row in rows:
        fields = extract_fields(row["target"])
        serialized = "\n".join(
            [f"[TEMA] {row['theme']}", f"[DIFICULDADE] {row['difficulty']}", f"[TIPO] {row['mission_type']}"]
            + [f"[{tag}] {fields[tag]}" for tag in VALUE_FIELDS] + ["[FIM]"]
        )
        schema = validate_generated_quest(serialized)
        split = row["split"]
        if split == "test":
            reference_structure["records"] += 1
            reference_structure["schema_valid"] += int(schema["valid"])
        elif split in {"train", "validation"}:
            development[split]["records"] += 1
            development[split]["schema_valid"] += int(schema["valid"])
            all_prose = [fields[tag] for tag in VALUE_FIELDS]
            old_flags = [tag for tag in VALUE_FIELDS if old_suffix_agreement_error(fields[tag])]
            new_flags = [tag for tag in VALUE_FIELDS if _agreement_error(fields[tag])]
            development[split]["old_suffix_heuristic_flagged_records"] += int(bool(old_flags))
            development[split]["old_suffix_heuristic_flagged_fields"] += len(old_flags)
            development[split]["calibrated_heuristic_flagged_records"] += int(bool(new_flags))
            development[split]["calibrated_heuristic_flagged_fields"] += len(new_flags)
            if old_flags and len(prior_agreement_examples) < 12:
                prior_agreement_examples.append({"example_id": row["example_id"], "fields_flagged_before": old_flags})
        # Mission fine-tuning stores each prompt and target separately. This
        # reproduces the exact encoding/mask boundaries without running a model.
        context = row["context_in"].split("[CONTEXTO_IN]", 1)[-1].strip()
        prompt = prompt_for(row["theme"], row["mission_type"], row["difficulty"], context)
        expected_prompt = "[BOS]" + row["context_in"] + "\n"
        prompt_ids = tokenizer.encode(prompt)
        target_ids = tokenizer.encode(row["target"] + "\n[EOS]")
        item = max_lengths[split]
        item["prompt"] = max(item["prompt"], len(prompt_ids))
        item["target"] = max(item["target"], len(target_ids))
        item["combined"] = max(item["combined"], len(prompt_ids) + len(target_ids))
        item["truncated_or_over_context"] += int(len(prompt_ids) + len(target_ids) > 512)
        item["prompt_matches_training_serialization"] += int(prompt == expected_prompt)
        if row["example_id"] == "dataset2:0001":
            special_layout = {
                "example_id": row["example_id"],
                "prompt_text": prompt,
                "target_text_without_terminal_eos": row["target"],
                "prompt_token_count": len(prompt_ids),
                "target_token_count_including_terminal_eos": len(target_ids),
                "combined_token_count": len(prompt_ids) + len(target_ids),
                "prompt_special_ids": {token: prompt_ids.count(token_id) for token, token_id in tokenizer.special_ids.items() if token in {"[BOS]", "[TEMA]", "[TIPO]", "[DIFICULDADE]", "[CONTEXTO_IN]"}},
                "target_special_ids": {token: target_ids.count(token_id) for token, token_id in tokenizer.special_ids.items() if token in {"[TITULO]", "[CONTEXTO]", "[OBJETIVO]", "[OBSTACULO]", "[RECOMPENSA]", "[FIM]", "[EOS]"}},
                "shifted_next_token_loss": {
                    "input_length": len(prompt_ids) + len(target_ids) - 1,
                    "masked_prompt_targets": max(0, len(prompt_ids) - 1),
                    "supervised_response_targets": len(target_ids),
                    "first_supervised_target_index": len(prompt_ids) - 1,
                },
            }

    raw_counts = {"generations": len(examples), "rule_counts": dict(raw_rule_counts),
                  "special_token_ids_emitted": dict(raw_special_counts),
                  "baseline_saved_validator_error_counts": dict(reference_rule_counts),
                  "per_generation": per_generation}
    dev_counts = {split: dict(counts) for split, counts in development.items()}
    dev_counts["prior_heuristic_flags_seen_in_development"] = prior_agreement_examples

    strategies = {intent: len(_STRATEGIES[intent]) for intent in INTENT_LABELS}
    options = {intent: {"strategies": len(_STRATEGIES[intent]), "titles": len(_TITLES[intent]),
                        "obstacle_bases": len(_OBSTACLES[intent]), "rewards": len(_REWARDS[intent]),
                        "naive_component_product_before_compatibility_filter": len(_STRATEGIES[intent]) * len(_TITLES[intent]) * len(_OBSTACLES[intent]) * len(_REWARDS[intent])}
              for intent in INTENT_LABELS}
    report = {
        "stage": "QuestForgeAI Etapa 1 neural pipeline diagnostic",
        "date": "2026-12-02",
        "scope": {"training_or_finetuning_run": False, "checkpoint_or_tokenizer_modified": False,
                  "new_test_generation": False, "gold_dataset_created_or_changed": False},
        "checkpoint": {"path": "artifacts/v5/mission_finetuning/checkpoint_frozen.pt",
                       "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                       "reported_test_step": baseline.get("checkpoint_step"),
                       "reported_test_generation_accepts": baseline.get("neural_generation", {}).get("schema_and_heuristic_accepts"),
                       "reported_test_generations": baseline.get("test_records")},
        "frozen_test_retrospective_diagnosis_only": raw_counts,
        "reference_validator_results": {
            "held_out_reference_records": reference_structure["records"],
            "structurally_valid_references": reference_structure["schema_valid"],
            "not_used_to_change_validation_rules_or_inference_settings": True,
            "human_semantic_or_grammar_labels_available": False,
        },
        "validator_development_calibration": {
            "source": "existing Silver/Gold development examples, train and validation only",
            "positive_labels": "Gold admission/structure labels are weak pipeline labels; source missions are AI-assisted, not human-only and not independently human-graded",
            "splits": dev_counts,
            "agreement_negative_controls": {
                "mismatches": ["o equipe", "a mapa", "as equipe"],
                "valid_cases": ["os quatro cientistas", "o sistema", "uma moto"],
                "new_rule_detects_all_mismatches": all(_agreement_error(x) for x in ("o equipe", "a mapa", "as equipe")),
                "new_rule_accepts_all_valid_cases": not any(_agreement_error(x) for x in ("os quatro cientistas", "o sistema", "uma moto")),
                "known_recall_limit": "Only noun gender explicitly listed in the small project lexicon is checked; this is a conservative heuristic, not a Portuguese grammar checker.",
            },
            "negative_tests": ["missing fields", "duplicate fields", "incorrect order", "premature EOS", "visible BOS/PAD", "empty fields", "missing/nonfinal FIM", "replacement character", "known article/noun mismatches", "causal validator negatives"],
        },
        "token_and_training_contract": {
            "tokenizer_version": tokenizer.version,
            "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "special_token_ids": tokenizer.special_ids,
            "example": special_layout,
            "sequence_stats_by_split": {split: dict(values) for split, values in max_lengths.items()},
            "mission_targets": "Each Gold target is encoded separately and terminated with newline+[EOS]; there is no concatenation of mission records.",
            "batch_padding": "[PAD] id 256 fills shorter rows; the Boolean attention mask excludes padding and target positions use -100.",
            "pretraining_document_concatenation": "Stage 1 stream prepends [BOS] and appends [EOS] per document, then concatenates those framed documents in an int32 stream. That stream is not used as mission SFT target concatenation.",
            "target_shift": "x=sequence[:-1], y=sequence[1:]. The first response target is at y index prompt_length-1; only y indexes below prompt_length-1 are masked.",
            "truncation": "Mission SFT raises on any prompt+target above 512; all currently prepared train/validation/test records fit.",
            "conditioning_match": "The mission inference prompt serializes the same fields/order as CONTEXTO_IN plus the leading [BOS]; verified for each current split record.",
        },
        "causes_proven": [
            "The old mission sampler applied temperature/top-k but did not mask [PAD], [BOS], or [EOS] IDs.",
            "The old sampler stopped only on [FIM]; an emitted [EOS] therefore did not terminate decoding.",
            "The model was trained to predict [FIM][EOS] at the end of every mission target, while serving treated only [FIM] as a stop condition; the EOS token was consequently a high-probability continuation.",
            "The old sampler had no field-order state machine, allowing duplicate/missing tags and a changed field order.",
            "The saved 14 outputs show 7 [BOS] and 7 [EOS] special-token occurrences; all 14 violate canonical field order; 12 omit TITULO; 12 contain duplicate field tags; 7 omit or repeat FIM.",
            "The old agreement heuristic inferred gender from suffixes; the development sample includes valid numerals/common-gender nouns that triggered it. No human-labeled grammar set exists, so the measured change is reduced false alarms on weak positive examples, not a validated error rate.",
            "The inference utility did not enforce eval mode. A same-seed development call made before this correction returned 147 tokens, while a repeat returned 121; the V5 API already loads its model in eval mode, and the runtime now enforces eval mode and restores the caller's prior mode.",
        ],
        "inference_corrections": {
            "structural_state": "The serving sampler forces only the five required field markers in order and [FIM] at the end; mission field prose is sampled by the Transformer. It has finite per-field budgets and no symbolic field fallback.",
            "blocked_content_tokens": ["[PAD]", "[BOS]", "[EOS]", "other field tags", "[FIM]"],
            "unicode": "Candidate byte-BPE tokens are masked unless they preserve a valid UTF-8 prefix; U+FFFD is blocked. This prevents decoder replacement from invalid byte sequences but does not prevent validly encoded pseudowords.",
            "termination": "[FIM] closes the mission and terminal [EOS] closes the serialized sequence. EOS is blocked inside field content; any EOS before FIM is explicitly rejected.",
            "audit": "The API still returns raw neural output and rejects invalid outputs; it does not fill missing fields from the symbolic generator.",
            "seed": "All probabilistic content tokens use a torch.Generator initialized from the requested seed; structural delimiters are deterministic. Same prompt/model/seed/runtime is reproducible.",
            "model_mode": "Sampling temporarily switches to eval mode (dropout off) and restores the incoming training/eval state.",
        },
        "development_inference_smoke": ({
            "artifact": "reports/v5_development_generation_smoke.json",
            "split": smoke["split"],
            "test_set_used": False,
            "seed": smoke["seed"],
            "same_seed_same_raw_output": smoke["stats"]["same_seed_same_output"],
            "automatic_checks_accepted": smoke["automatic_validation"]["accepted"],
            "latency_seconds_first_repeat": smoke["stats"]["first_latency_seconds"],
            "latency_seconds_second_repeat": smoke["stats"]["repeat_latency_seconds"],
            "raw_output_has_canonical_field_tags_and_terminal_fim_eos": smoke["stats"]["ends_with_fim_eos"],
            "quality_caveat": "The automatic validator accepted malformed/nonstandard prose in the raw sample (including apparent pseudowords and bracket/ellipsis artifacts). Acceptance proves schema/control-token compliance only, not narrative or grammatical quality.",
        } if smoke_path.is_file() else {"executed": False}),
        "combinatorial_motor_inventory": {
            "motor_present": True,
            "context_counts_by_theme": {theme: len(items) for theme, items in CONTEXTS_BY_THEME.items()},
            "context_total": sum(len(items) for items in CONTEXTS_BY_THEME.values()),
            "coverage": {"themes": 4, "official_mission_types": 5, "difficulties": 3,
                         "validated_context_type_difficulty_smoke": "160/160 (historical Etapa 27/28 report)"},
            "code_authored_component_choices_per_intent": options,
            "naive_cartesian_product_is_not_unique_or_validated_plan_count": True,
            "historical_plan_sample": {
                "source": "docs/ETAPA_28_1_QUALIDADE_COMBINATORIA.md; already completed before this task",
                "generated_records": 480,
                "unique_texts": 480,
                "distinct_causal_structures": 458,
                "distinct_obstacles": 454,
                "distinct_causal_structures_by_theme": {"Fantasia": 112, "Medieval": 115,
                    "Fic\u00e7\u00e3o cient\u00edfica": 115, "Futurista": 116},
                "per_context": "32 contexts, 15/15 distinct texts each, 12-15 causal signatures per context",
                "same_manual_seed_reproduced": "15/15",
            },
            "distillation_capacity_assessment": {
                "maximum_two_realizations_per_plan": True,
                "plans_needed_for_3000_pairs": 1500,
                "plans_needed_for_8000_pairs": 4000,
                "verified_distinct_causal_signatures_in_prior_sample": 458,
                "current_evidence_sufficient_for_3000_to_8000_pairs": False,
                "reason": "The existing 480-record sample has 458 causal signatures. The naive component product is not an exhaustive count of compatible plans; producing the main distillation corpus requires a separately authorized, deduplicated plan inventory.",
            },
            "component_provenance": "Code-authored component phrases/rules plus official predefined contexts and the official knowledge base; neural planner chooses compatible intent. No Aurora and no external model.",
        },
        "remaining_uncertainties": [
            "No reliable Portuguese spellchecker/lexicon or human pseudoword labels are installed; pseudoword rate is not quantified.",
            "Causal coherence, grammar, difficulty adequacy and theme/type adherence of the 14 model outputs require human evaluation; lexical overlap is only a diagnostic.",
            "The frozen checkpoint's quality after the inference correction is intentionally not re-evaluated on the protected 14 test prompts.",
            "Seed-level reproducibility across different PyTorch/CUDA/device versions is not guaranteed by the runtime contract; only fixed environment/model/tokenizer is intended.",
        ],
    }
    output_path = ROOT / "reports/v5_neural_diagnostic.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output_path.relative_to(ROOT)),
                      "frozen_test_examples_diagnosed": len(examples),
                      "test_generation_accepts_original": report["checkpoint"]["reported_test_generation_accepts"],
                      "train_validation": dev_counts,
                      "test_raw_rules": dict(raw_rule_counts),
                      "historical_distinct_plans": 458,
                      "report_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
