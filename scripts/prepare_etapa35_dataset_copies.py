"""Create NFC-canonical train/validation copies without opening reserved test data."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dataset" / "corrected_etapa35"
SOURCES = {
    "original_500": ROOT / "dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/supervised/authored_missions",
    "candidate_1000": ROOT / "artifacts/etapa33/candidate_1000_pairs",
    "dataset2": ROOT / "artifacts/etapa34/dataset2_pairs_balanced",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    summary = {
        "policy": "Only train.jsonl and validation.jsonl are read and copied. Reserved test files and raw source records are not opened or copied.",
        "normalization": "Unicode NFC only; no grammar or semantic edits are inferred from heuristic flags.",
        "sources": {},
    }
    for label, source_dir in SOURCES.items():
        if not source_dir.is_dir():
            raise FileNotFoundError(source_dir)
        target_dir = OUTPUT / label
        target_dir.mkdir(parents=True, exist_ok=True)
        split_summary = {}
        for split in ("train", "validation"):
            source = source_dir / f"{split}.jsonl"
            raw = source.read_bytes()
            text = raw.decode("utf-8")
            normalized = unicodedata.normalize("NFC", text)
            records = [json.loads(line) for line in normalized.splitlines() if line.strip()]
            normalized_bytes = normalized.encode("utf-8")
            destination = target_dir / f"{split}.jsonl"
            destination.write_bytes(normalized_bytes)
            split_summary[split] = {
                "records": len(records),
                "source_sha256": sha256(raw),
                "copy_sha256": sha256(normalized_bytes),
                "unicode_normalization_changed_text": raw != normalized_bytes,
                "read_reserved_test": False,
            }
        summary["sources"][label] = split_summary
    report = OUTPUT / "manifest.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
