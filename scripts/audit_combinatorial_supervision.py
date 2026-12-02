"""Read-only distribution and integrity report for the V5.8 generated pairs."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
THEMES = ("Fantasia", "Medieval", "Ficção científica", "Futurista")
TYPES = ("Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social")
DIFFICULTIES = ("Fácil", "Médio", "Difícil")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def counts(rows: list[dict], key: str) -> dict[str, int]:
    return dict(sorted(collections.Counter(str(row.get(key, "")) for row in rows).items()))


def main() -> None:
    raw_path = ROOT / "dataset/bronze_combinatorial/missions/generated_raw.jsonl"
    silver_path = ROOT / "dataset/silver/combinatorial/approved.jsonl"
    gold_path = ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl"
    inventory_path = ROOT / "reports/v58_combinatorial_inventory.json"
    quality_path = ROOT / "reports/v58_combinatorial_quality_leakage_tokens.json"
    raw, silver, gold = read_jsonl(raw_path), read_jsonl(silver_path), read_jsonl(gold_path)
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    by_plan = collections.Counter(row["plan_id"] for row in gold)
    exact_targets = [row["target"].casefold() for row in gold]
    raw_intents = [row["validated_components"]["intent"] for row in raw]
    raw_strategies = [row["narrative_plan"].get("causal_strategy", "") for row in raw]
    cells = collections.Counter((row["context_id"], row["mission_type"], row["difficulty"]) for row in gold)
    from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
    expected_cells = {(context["id"], mission_type, difficulty)
                      for theme in THEMES for context in CONTEXTS_BY_THEME[theme]
                      for mission_type in TYPES for difficulty in DIFFICULTIES}
    report = {
        "stage": "V5.8 combinatorial supervision inventory and distribution audit",
        "method": "read-only audit; no generation, model loading, training, tokenizer change, or weight change",
        "sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (raw_path, silver_path, gold_path)},
        "sizes_bytes": {str(path.relative_to(ROOT)).replace("\\", "/"): path.stat().st_size
                        for path in (raw_path, silver_path, gold_path)},
        "counts": {"bronze_raw_outputs": len(raw), "silver_pairs": len(silver), "gold_pairs": len(gold),
                   "unique_gold_targets_casefold": len(set(exact_targets)),
                   "exact_target_duplicates": len(exact_targets) - len(set(exact_targets)),
                   "unique_plan_ids": len(by_plan), "max_realizations_per_plan": max(by_plan.values(), default=0),
                   "plans_with_two_realizations": sum(value == 2 for value in by_plan.values()),
                   "unique_causal_signatures": len({row["causal_signature"] for row in gold}),
                   "generated_condition_cells_with_pairs": len(cells),
                   "generated_condition_cells_without_pairs": len(expected_cells - set(cells))},
        "distributions": {"theme": counts(gold, "theme"), "mission_type": counts(gold, "mission_type"),
                          "difficulty": counts(gold, "difficulty"), "split": counts(gold, "split"),
                          "intent": dict(sorted(collections.Counter(raw_intents).items())),
                          "strategy": dict(sorted(collections.Counter(raw_strategies).items())),
                          "context_pairs": dict(sorted(collections.Counter(row["context_id"] for row in gold).items())),
                          "context_type_difficulty_cells": {"expected": len(expected_cells),
                                                             "nonempty": len(cells),
                                                             "empty": [list(cell) for cell in sorted(expected_cells - set(cells))]}},
        "family_split": quality["leakage_audit"],
        "token_accounting": quality["token_accounting"],
        "generation_attempts": inventory["search"],
        "quality_scope": "These counts establish structural checks and distribution only; they are not human ratings of prose or causal quality.",
    }
    target = ROOT / "reports/v58_combinatorial_distribution_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(target.relative_to(ROOT)), "counts": report["counts"],
                      "distributions": {key: report["distributions"][key] for key in
                                        ("theme", "mission_type", "difficulty", "split", "intent", "strategy")}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
