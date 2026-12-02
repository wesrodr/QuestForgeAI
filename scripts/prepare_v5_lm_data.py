"""Encode Carolina train/validation texts into frozen-tokenizer LM streams."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from backend.training.v5_tokenizer import V5ByteBPETokenizer


def read_split(source: Path, split: str, tokenizer: V5ByteBPETokenizer):
    count = chars = 0
    ids = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("stage") != "language_learning" or row.get("split") != split: continue
            text = row["text"]
            ids.append(tokenizer.special_ids["[BOS]"])
            ids.extend(tokenizer.encode(text))
            ids.append(tokenizer.special_ids["[EOS]"])
            count += 1; chars += len(text)
    return ids, count, chars


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "dataset/gold/processed/stage1_carolina.jsonl")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "artifacts/v5/tokenizer/tokenizer.json")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/v5/lm_data")
    args = p.parse_args()
    tokenizer = V5ByteBPETokenizer.load(args.tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(), "splits": {}}
    for split in ("train", "validation"):
        ids, records, chars = read_split(args.source, split, tokenizer)
        target = args.output / f"carolina_{split}.i32"
        with target.open("wb") as f:
            for token in ids: f.write(struct.pack("<I", token))
        metadata["splits"][split] = {"records": records, "tokens_including_boundaries": len(ids),
            "characters": chars, "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        print(f"{split}: {records} documents, {len(ids):,} tokens", flush=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
