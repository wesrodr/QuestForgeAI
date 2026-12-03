"""Create a deletion-only, train-split derivative for the bounded V5.9 run."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl"
OUT = ROOT / "artifacts/v5/mission_simplification"
TARGET_TAGS = ["TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA", "FIM"]
FIELD_RE = re.compile(r"^\[(TITULO|CONTEXTO|OBJETIVO|OBSTACULO|RECOMPENSA)\]\s*(.*)$")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
TRAILING_TITLE = {"de", "da", "do", "das", "dos", "para", "por", "com", "em", "a", "o", "as", "os", "ao", "à", "até", "entre", "sobre", "sem", "contra"}


def fold(text: str) -> str:
    value = unicodedata.normalize("NFD", text.casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def parse_target(target: str) -> dict[str, str] | None:
    lines = target.rstrip().splitlines()
    values: dict[str, str] = {}
    ordered: list[str] = []
    for line in lines:
        if line == "[FIM]":
            ordered.append("FIM")
            continue
        match = FIELD_RE.match(line)
        if not match:
            return None
        key, value = match.groups()
        ordered.append(key)
        if key in values:
            return None
        values[key] = value.strip()
    return values if ordered == TARGET_TAGS else None


def incomplete_title(title: str) -> bool:
    value = title.strip()
    words = re.findall(r"[\wÀ-ÿ]+", value, flags=re.UNICODE)
    if len(words) < 3 or not value or value[0].islower():
        return True
    if words[-1].casefold() in TRAILING_TITLE:
        return True
    if value.endswith(("...", "…", ",", ";", ":", "-")):
        return True
    return bool(re.search(r"\[(?:TITULO|FIM|EOS)\]", value))


def simplify_sentence(sentence: str, field: str) -> tuple[str | None, str | None]:
    value = fold(sentence.strip())
    if field == "OBJETIVO":
        step_count = re.match(r"^(O plano prevê \d+ etapas)\b", sentence.strip(), flags=re.IGNORECASE)
        if step_count and re.match(r"^o plano preve \d+ etapas\b", value):
            # Preserve the difficulty signal while deleting the repeated risk/contingency clause.
            return step_count.group(1) + ".", "deleted:OBJETIVO:operational_boilerplate_after_step_count"
    if field == "CONTEXTO":
        patterns = (
            r"^se .* (?:conclusao fica pendente|posicao permanece incerta|risco permanece ativo)",
            r"^sem .* (?:permanece incerta|permanece ativo|permanece sem confirmacao|nao recebe recursos nem entra em execucao)",
        )
        if any(re.match(pattern, value) for pattern in patterns):
            return None, "deleted:CONTEXTO:generic_context_contingency"
    if field == "OBSTACULO":
        if re.match(r"^as condicoes podem mudar e .* rota .* precisa continuar disponivel", value):
            return None, "deleted:OBSTACULO:redundant_route_contingency"
        if re.match(r"^ha uma fonte principal disponivel; a equipe precisa confirmar .* antes de concluir", value):
            return None, "deleted:OBSTACULO:generic_verification_contingency"
    return sentence.strip(), None


def clean_target(target: str) -> tuple[str | None, list[str]]:
    parsed = parse_target(target)
    if parsed is None:
        return None, ["invalid_field_order_or_schema"]
    reasons: list[str] = []
    if incomplete_title(parsed["TITULO"]):
        return None, ["incomplete_title"]
    cleaned: dict[str, str] = {"TITULO": parsed["TITULO"]}
    for field in TARGET_TAGS[1:5]:
        retained: list[str] = []
        for sentence in SENTENCE_SPLIT.split(parsed[field]):
            sentence = sentence.strip()
            if not sentence:
                continue
            simplified, reason = simplify_sentence(sentence, field)
            if reason:
                reasons.append(reason)
            if simplified:
                retained.append(simplified)
        cleaned[field] = " ".join(retained)
        if len(cleaned[field]) < 24 or not re.search(r"[.!?]$", cleaned[field]):
            return None, reasons + [f"field_incomplete_after_deletion:{field}"]
    rebuilt = "\n".join(f"[{field}] {cleaned[field]}" for field in TARGET_TAGS[:5]) + "\n[FIM]"
    return rebuilt, reasons


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", fold(text)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    train: list[dict] = []
    with SOURCE.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            # Filter from the serialized split marker before parsing the JSON.
            if not re.search(r'"split"\s*:\s*"train"', line):
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                row["_source_line"] = line_number
                train.append(row)
    if len(train) != 3455:
        raise RuntimeError(f"Expected 3455 train rows, got {len(train)}")

    exclusions: list[dict] = []
    deletion_counts: Counter[str] = Counter()
    by_plan: dict[str, list[dict]] = {}
    for row in train:
        cleaned, reasons = clean_target(row.get("target", ""))
        deletion_counts.update(reason for reason in reasons if reason.startswith("deleted:"))
        if cleaned is None:
            exclusions.append({"example_id": row["example_id"], "plan_id": row["plan_id"],
                               "family_id": row["family_id"], "reasons": reasons})
            continue
        item = dict(row)
        original_hash = item.get("target_sha256") or sha256_bytes(row["target"].encode("utf-8"))
        item["target"] = cleaned
        item["target_sha256"] = sha256_bytes(cleaned.encode("utf-8"))
        item["source_target_sha256"] = original_hash
        item["source_example_id"] = item["example_id"]
        item["deletion_transform"] = "remove generic boilerplate sentences; no new text"
        item.pop("_source_line", None)
        by_plan.setdefault(row["plan_id"], []).append(item)

    # Keep the richer clean realization per plan; deterministic tie-break only.
    plan_winners: list[dict] = []
    for plan_id, candidates in sorted(by_plan.items()):
        winner = max(candidates, key=lambda r: (len(r["target"]),
            hashlib.sha256(f"v59:{plan_id}:{r['example_id']}".encode()).hexdigest()))
        plan_winners.append(winner)
        for loser in candidates:
            if loser is not winner:
                exclusions.append({"example_id": loser["example_id"], "plan_id": plan_id,
                                   "family_id": loser["family_id"], "reasons": ["plan_realization_cap_one_for_diversity"]})

    # Greedy near-deduplication in a stable quality/identity order.
    plan_winners.sort(key=lambda r: (r["context_id"], r["theme"], r["mission_type"], r["difficulty"], r["example_id"]))
    accepted: list[dict] = []
    exact_seen: set[str] = set()
    token_sets: list[set[str]] = []
    for row in plan_winners:
        folded = fold(row["target"])
        exact_hash = sha256_bytes(folded.encode("utf-8"))
        if exact_hash in exact_seen:
            exclusions.append({"example_id": row["example_id"], "plan_id": row["plan_id"],
                               "family_id": row["family_id"], "reasons": ["exact_duplicate_after_deletion"]})
            continue
        token_set = words(row["target"])
        duplicate_of = None
        for previous, prior_tokens in zip(accepted, token_sets):
            union = token_set | prior_tokens
            similarity = len(token_set & prior_tokens) / max(1, len(union))
            if similarity >= 0.90:
                duplicate_of = previous["example_id"]
                break
        if duplicate_of:
            exclusions.append({"example_id": row["example_id"], "plan_id": row["plan_id"],
                               "family_id": row["family_id"], "reasons": [f"near_duplicate_jaccard_ge_0.90:{duplicate_of}"]})
            continue
        exact_seen.add(exact_hash)
        accepted.append(row)
        token_sets.append(token_set)

    if not accepted:
        raise RuntimeError("Simplification produced no training examples")
    train_path = OUT / "train_simplified.jsonl"
    with train_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in accepted:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    exclusions_path = OUT / "exclusions.jsonl"
    with exclusions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in exclusions:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    family_counts = Counter(row["family_id"] for row in accepted)
    pair_counts = Counter((row["theme"], row["mission_type"], row["difficulty"]) for row in accepted)
    summary = {
        "source": "dataset/gold/combinatorial/supervised_pairs.jsonl",
        "source_sha256": source_hash,
        "source_split_rows_read": len(train),
        "validation_or_test_rows_deserialized": 0,
        "accepted_rows": len(accepted),
        "excluded_rows": len(exclusions),
        "accepted_distinct_plans": len({row["plan_id"] for row in accepted}),
        "accepted_distinct_families": len(family_counts),
        "max_realizations_per_plan": max(Counter(row["plan_id"] for row in accepted).values()),
        "deletion_counts": dict(sorted(deletion_counts.items())),
        "exclusion_reasons": dict(sorted(Counter(reason for row in exclusions for reason in row["reasons"]).items())),
        "theme_counts": dict(sorted(Counter(row["theme"] for row in accepted).items())),
        "type_counts": dict(sorted(Counter(row["mission_type"] for row in accepted).items())),
        "difficulty_counts": dict(sorted(Counter(row["difficulty"] for row in accepted).items())),
        "context_counts": dict(sorted(Counter(row["context_id"] for row in accepted).items())),
        "combination_count": len(pair_counts),
        "word_count": sum(len(re.findall(r"\w+", row["target"], flags=re.UNICODE)) for row in accepted),
        "character_count": sum(len(row["target"]) for row in accepted),
        "training_rows_only": True,
        "original_gold_modified": False,
        "transform": "deletion only; one highest-information clean realization per plan; exact and Jaccard>=0.90 deduplication",
        "thresholds": {"near_duplicate_jaccard": 0.90, "max_realizations_per_plan": 1},
        "artifacts": {"train": "train_simplified.jsonl", "exclusions": "exclusions.jsonl"},
    }
    (OUT / "preparation_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("source_split_rows_read", "accepted_rows", "excluded_rows", "accepted_distinct_plans", "accepted_distinct_families", "max_realizations_per_plan", "deletion_counts", "exclusion_reasons", "combination_count", "word_count", "character_count")}, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
