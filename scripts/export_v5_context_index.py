"""Export only the train-partition contexts needed by the V5 runtime."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl"
OUTPUT = ROOT / "configs/v5_training_context_index.json"


def main() -> None:
    support: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    with SOURCE.open("r", encoding="utf-8") as stream:
        for line in stream:
            # Inspect the split marker before decoding any row; validation/test
            # examples are never loaded by this exporter.
            if not re.search(r'"split"\s*:\s*"train"', line):
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            value = row.get("context_in", "")
            marker = "[CONTEXTO_IN] "
            if marker not in value:
                continue
            event = value.split(marker, 1)[1].splitlines()[0].strip()
            if not event:
                continue
            key = (row.get("theme", ""), row.get("mission_type", ""), row.get("difficulty", ""))
            context_id = row.get("context_id", "")
            support.setdefault(key, {})[context_id] = {"context_id": context_id, "event": event}

    contexts = []
    for (theme, mission_type, difficulty), rows in sorted(support.items()):
        for context_id, item in sorted(rows.items()):
            contexts.append({"theme": theme, "mission_type": mission_type,
                             "difficulty": difficulty, **item})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = {"format": "questforge-v5-training-context-index-v1",
                "source_partition": "train", "source_path": "dataset/gold/combinatorial/supervised_pairs.jsonl",
                "contexts": contexts}
    OUTPUT.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    from backend.api.service import QuestForgeService
    gold_index = QuestForgeService._load_v5_training_contexts(SOURCE)
    compact_index = QuestForgeService._load_v5_training_contexts(OUTPUT)
    if gold_index != compact_index:
        OUTPUT.unlink(missing_ok=True)
        raise RuntimeError("compact context index differs from the existing train-only selector")
    print(json.dumps({"source": str(SOURCE.relative_to(ROOT)), "output": str(OUTPUT.relative_to(ROOT)),
                      "contexts": len(contexts), "combinations": len(support),
                      "equivalent_to_existing_loader": True,
                      "bytes": OUTPUT.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
