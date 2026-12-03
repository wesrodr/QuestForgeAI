"""Train the frozen V5 BPE on approved train partitions only."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from backend.training.v5_tokenizer import V5ByteBPETokenizer, learn_merges


def records(path: Path, expected_group: str):
    expected_stage = {"carolina": "language_learning", "worldpt": "narrative_specialization"}[expected_group]
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("split") == "train":
                if row.get("stage") != expected_stage:
                    raise ValueError(f"Unexpected dataset stage in {path}: {row.get('stage')}")
                yield row["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--carolina", type=Path, default=ROOT / "dataset/gold/processed/stage1_carolina.jsonl")
    parser.add_argument("--worldpt", type=Path, default=ROOT / "dataset/gold/processed/stage2_worldpt.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/v5/tokenizer")
    args = parser.parse_args()
    started = time.perf_counter()
    streams = (records(args.carolina, "carolina"), records(args.worldpt, "worldpt"))
    # The chained generator streams both files. No validation/test text is passed to BPE.
    def all_texts():
        for stream in streams:
            yield from stream
    merges = learn_merges(all_texts(), 8192)
    tokenizer = V5ByteBPETokenizer(merges)
    if tokenizer.actual_vocab_size != 8192:
        raise RuntimeError(f"Corpus did not provide enough merges: got {tokenizer.actual_vocab_size}/8192")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "tokenizer.json"
    tokenizer.save(path)
    stats = {"version": tokenizer.version, "normalization": "NFC", "vocab_size": 8192,
             "actual_vocab_size": tokenizer.actual_vocab_size, "special_tokens": tokenizer.special_ids,
             "byte_fallback": True, "training_splits": ["Carolina/train", "WorldPT/train"],
             "source_files_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (args.carolina, args.worldpt)},
             "tokenizer_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "training_seconds": round(time.perf_counter() - started, 3)}
    (args.output / "training_metadata.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
