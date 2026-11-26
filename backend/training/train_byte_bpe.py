"""Train and benchmark a local byte-BPE tokenizer without external packages."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.byte_bpe import ByteBPETokenizer, learn_merges


def mission_training_records():
    raw = (PROJECT_ROOT / "dataset" / "quests.txt").read_text(encoding="utf-8")
    records = [block.strip() for block in raw.split("\n\n") if block.strip()]
    manifest = json.loads((PROJECT_ROOT / "dataset" / "splits_manifest.json").read_text(encoding="utf-8"))
    if len(records) != len(manifest["records"]):
        raise ValueError("Dataset e manifesto congelado não têm o mesmo número de registros.")
    return [records[row["index"]] for row in manifest["records"] if row["split"] == "train"]


def train_and_benchmark(vocab_sizes=(2048, 4096, 8192), out_dir=None):
    processed = PROJECT_ROOT / "dataset" / "external" / "brazilian_literature" / "processed"
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    texts, val_texts = [], []
    for work in manifest["works"]:
        text = (processed / work["processed_path"]).read_text(encoding="utf-8")
        (texts if work["split"] == "train" else val_texts).append(text)
    missions = mission_training_records()
    weighted = [(text, 1) for text in texts + missions]
    max_vocab = max(vocab_sizes)
    start = time.perf_counter()
    merges = learn_merges(weighted, max_vocab)
    merge_seconds = time.perf_counter() - start
    metrics = {
        "tokenizer_version": "questforge-byte-bpe-v1", "source_sha256": hashlib.sha256("".join(texts).encode("utf-8")).hexdigest(),
        "literature_training_works": len(texts), "literature_validation_works": len(val_texts),
        "mission_training_records": len(missions), "mission_validation_records_used_for_tokenizer": 0,
        "mission_test_records_used_for_tokenizer": 0, "bpe_train_seconds": merge_seconds,
        "vocab_benchmarks": [],
    }
    for size in vocab_sizes:
        tokenizer = ByteBPETokenizer(merges[:size - 265])
        row = {"vocab_size": size}
        token_start = time.perf_counter()
        for split_name, docs in (("literature_train", texts), ("literature_validation", val_texts), ("missions_train", missions)):
            char_count = byte_count = token_count = 0
            for text in docs:
                char_count += len(text); byte_count += len(text.encode("utf-8")); token_count += len(tokenizer.encode(text))
            row[split_name] = {"documents": len(docs), "characters": char_count, "utf8_bytes": byte_count,
                               "tokens": token_count, "chars_per_token": char_count / max(1, token_count),
                               "bytes_per_token": byte_count / max(1, token_count)}
        row["benchmark_seconds"] = time.perf_counter() - token_start
        metrics["vocab_benchmarks"].append(row)
        print(json.dumps({"vocab_size": size, "benchmark_seconds": row["benchmark_seconds"],
                          "train_tokens": row["literature_train"]["tokens"],
                          "val_tokens": row["literature_validation"]["tokens"],
                          "mission_tokens": row["missions_train"]["tokens"]}), flush=True)
        if out_dir:
            target = Path(out_dir) / f"tokenizer_bpe_{size}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(tokenizer.to_state(), ensure_ascii=False), encoding="utf-8")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tokenizer_benchmark.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    target = PROJECT_ROOT / "artifacts" / "etapa_11_4_2026-11-26"
    train_and_benchmark(out_dir=target)
