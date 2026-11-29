"""Expand only local Wikipedia/Histórias corpora in an existing V4 run."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import prepare_v4_corpora as prep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-tokens-per-source", type=int, default=5_000_000)
    parser.add_argument("--max-documents-per-source", type=int, default=100_000)
    args = parser.parse_args()
    if args.target_tokens_per_source <= 0 or args.max_documents_per_source <= 0:
        parser.error("limites devem ser inteiros positivos")
    out = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    out = out.resolve()
    allowed = (ROOT / "dataset/processed/v4").resolve()
    if allowed not in out.parents:
        parser.error("--output-dir precisa apontar para uma execução em dataset/processed/v4")
    if not (out / "config.json").exists() or not (out / "pretraining_mixture.json").exists():
        parser.error("a execução existente da Etapa 17.5 não foi encontrada")

    prep.OUT = out
    tokenizer = prep.load_tokenizer()
    literature_index = out / "corpora/brazilian_literature/index.jsonl"
    shared = set()
    if literature_index.exists():
        with literature_index.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    shared.add(json.loads(line)["normalized_sha256"])
    start = time.monotonic()
    summaries = prep.process_text_sources(
        tokenizer,
        args.target_tokens_per_source,
        args.max_documents_per_source,
        shared,
    )
    report_dir = out / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    old_pretraining = report_dir / "pre_expansion_pilot_pretraining"
    old_pretraining.mkdir(parents=True, exist_ok=True)
    for name in ("train_index.jsonl", "validation_index.jsonl"):
        source = out / "pretraining" / name
        backup = old_pretraining / name
        if source.exists() and not backup.exists():
            shutil.copy2(source, backup)
    mixture_backup = old_pretraining / "pretraining_mixture.json"
    if (out / "pretraining_mixture.json").exists() and not mixture_backup.exists():
        shutil.copy2(out / "pretraining_mixture.json", mixture_backup)
    mixture = prep.build_mixture_indexes()
    prep.atomic_json(out / "pretraining_mixture.json", mixture)
    report = {
        "stage": "Etapa 19.1 local corpus expansion",
        "generated_at": datetime.now().astimezone().isoformat(),
        "output_dir": out.relative_to(ROOT).as_posix(),
        "tokenizer_version": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": hashlib.sha256(prep.TOKENIZER_PATH.read_bytes()).hexdigest(),
        "target_tokens_per_text_source": args.target_tokens_per_source,
        "max_documents_per_text_source": args.max_documents_per_source,
        "semantics": "Cumulative accepted-token target per Wikipedia/Historinhas source; checked after complete documents, so a small overshoot is possible. Existing output is counted and the saved source examined cursor is resumed.",
        "sources": summaries,
        "pretraining_mixture": mixture,
        "elapsed_seconds": time.monotonic() - start,
        "other_sources_reprocessed": False,
        "reserved_tests_read": False,
        "classicc_used": False,
        "network_or_download_used": False,
        "training_executed": False,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"corpus_expansion_{stamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Relatório: {report_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
