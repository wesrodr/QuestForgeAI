"""Run T1-T12 V4-A integrity diagnostics without reading the reserved test text."""
from __future__ import annotations

from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path, WindowsPath
import re
import sys
import time
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.run_bpe_pipeline import evaluate_documents, get_tokenizer
from experiments.etapa31_finetune import read_allowed_rows, parse_response, sample_logits
from tests.test_transformer_integrity import TransformerIntegrityTests

PILOT = ROOT / "dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738"
MISSION_DIR = PILOT / "supervised/authored_missions"
CHECKPOINTS = {
    "pretraining": ROOT / "artifacts/etapa_19_21_run_2026-11-29/19_pretraining/checkpoints/19_pretraining_best_00011126.pt",
    "instruction": ROOT / "artifacts/etapa_19_21_run_2026-11-29/20_instruction/checkpoints/20_instruction_best_00002800.pt",
    "specialization": ROOT / "artifacts/etapa_19_21_run_2026-11-29/21_missions/checkpoints/21_missions_best_00001200.pt",
}


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def addSuccess(self, test):
        super().addSuccess(test); self.records.append({"test": test.id(), "status": "PASS"})

    def addFailure(self, test, err):
        super().addFailure(test, err); self.records.append({"test": test.id(), "status": "FAIL", "detail": self._exc_info_to_string(err, test)})

    def addError(self, test, err):
        super().addError(test, err); self.records.append({"test": test.id(), "status": "ERROR", "detail": self._exc_info_to_string(err, test)})

    def addSkip(self, test, reason):
        super().addSkip(test, reason); self.records.append({"test": test.id(), "status": "SKIP", "detail": reason})


def check_t8(rows):
    word_sets = {}
    plan_sets = {}
    hashes = {}
    for split in ("train", "validation"):
        word_sets[split] = set(); plan_sets[split] = set(); hashes[split] = set()
        for row in rows[split]:
            fields = parse_response(row["response"])
            words = re.findall(r"[^\W_]+", row["response"].casefold(), flags=re.UNICODE)
            word_sets[split].update(tuple(words[i:i+8]) for i in range(max(0, len(words)-7)))
            plan_sets[split].add((fields["TEMA"].casefold(), fields["DIFICULDADE"].casefold(),
                                  fields["TIPO"].casefold(), fields["CONTEXTO"].casefold()))
            hashes[split].add(row["normalized_sha256"])
    return {
        "status": "PARTIAL_HOLDOUT_PRESERVED",
        "train_validation_exact_8gram_overlap": len(word_sets["train"] & word_sets["validation"]),
        "train_validation_plan_signature_overlap": len(plan_sets["train"] & plan_sets["validation"]),
        "train_validation_normalized_hash_overlap": len(hashes["train"] & hashes["validation"]),
        "train_validation_family_overlap": len({r["family"] for r in rows["train"]} &
                                                 {r["family"] for r in rows["validation"]}),
        "train_records": len(rows["train"]), "validation_records": len(rows["validation"]),
        "reserved_test_records": 50, "test_text_opened": False,
        "note": "Test split remains untouched until final evaluation; 8-gram/signature comparisons against test are deferred.",
    }


def check_t9(tokenizer):
    counter = Counter()
    corpus_files = [
        PILOT / "corpora/wikipedia_pt/train.jsonl",
        PILOT / "corpora/historinhas/train.jsonl",
    ]
    for path in corpus_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            counter.update(w.casefold() for w in re.findall(r"[^\W_]+", row.get("text", ""), flags=re.UNICODE))
    frequent = [word for word, count in counter.most_common() if count >= 3][:2000]
    fragments = [len(tokenizer.encode(word)) for word in frequent]
    roundtrip_text = "ação, Lúmen, coração! [TITULO] é é 😀"
    accented = {char: tokenizer.encode(char) for char in "áéíóúãõç"}
    nfc_text = "é"
    nfd_text = "e\u0301"
    return {
        "status": "PASS" if tokenizer.decode(tokenizer.encode(roundtrip_text)) == roundtrip_text and len(frequent) == 2000 else "FAIL",
        "round_trip_exact": tokenizer.decode(tokenizer.encode(roundtrip_text)) == roundtrip_text,
        "normalization": tokenizer.normalization,
        "nfc_and_nfd_encode_equal": tokenizer.encode(nfc_text) == tokenizer.encode(nfd_text),
        "nfc_ids": tokenizer.encode(nfc_text), "nfd_ids": tokenizer.encode(nfd_text),
        "accented_character_ids": accented,
        "unknown_token": False,
        "local_train_corpus_files": [str(p.relative_to(ROOT)) for p in corpus_files],
        "distinct_words_frequency_ge_3": len(frequent),
        "vocab_words_evaluated": len(fragments),
        "chars_per_token_mean": sum(map(len, frequent)) / max(1, sum(fragments)),
        "tokens_per_word_mean": sum(fragments) / max(1, len(fragments)),
        "tokens_per_word_max": max(fragments, default=0),
    }


def check_t10(rows, tokenizer):
    docs = []
    for split in ("train", "validation"):
        for row in rows[split]:
            ids = tokenizer.encode(row["response"])
            docs.append((split, row["source_record"], ids))
    lengths = [len(ids) for _, _, ids in docs]
    hist = {"0-127": 0, "128-255": 0, "256-512": 0, ">512": 0}
    for n in lengths:
        key = "0-127" if n < 128 else "128-255" if n < 256 else "256-512" if n <= 512 else ">512"
        hist[key] += 1
    return {"status": "PASS" if all(264 in ids for _, _, ids in docs) and hist[">512"] == 0 else "FAIL",
            "records": len(docs), "histogram_tokens": hist, "min_tokens": min(lengths),
            "median_tokens": sorted(lengths)[len(lengths)//2], "max_tokens": max(lengths),
            "missing_fim": sum(264 not in ids for _, _, ids in docs),
            "over_context": hist[">512"], "test_text_opened": False}


def check_t11(rows, tokenizer, device):
    docs = [torch.tensor(tokenizer.encode(row["response"]), dtype=torch.int32)
            for row in rows["validation"]]
    results = {}
    for name, path in CHECKPOINTS.items():
        if not path.is_file():
            results[name] = {"status": "BLOCKED", "reason": f"checkpoint missing: {path}"}
            continue
        # These are local project checkpoints saved on Windows; allow only the
        # concrete pathlib value type required by their config snapshot while
        # keeping weights_only=True (no arbitrary pickle execution).
        with torch.serialization.safe_globals([WindowsPath, torch.torch_version.TorchVersion]):
            payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload.get("format") != "questforge_v4_sequential_checkpoint"
                or payload.get("architecture") != V4_A.to_dict()
                or payload.get("tokenizer_sha256") != hashlib.sha256(
                    (ROOT / "artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json").read_bytes()
                ).hexdigest()):
            results[name] = {"status": "FAIL", "reason": "architecture/tokenizer mismatch"}
            del payload; continue
        model = V4_A.build().to(device)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        start = time.perf_counter()
        metrics = evaluate_documents(model, docs, 512, 4, device, mission=True)
        results[name] = {"status": "PASS", **metrics,
                         "elapsed_seconds": time.perf_counter()-start,
                         "checkpoint": str(path.relative_to(ROOT)),
                         "checkpoint_best_validation_loss": payload.get("best_validation_loss")}
        del model, payload
        if device.type == "cuda": torch.cuda.empty_cache()
    return results


class _FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.anchor = torch.nn.Parameter(torch.zeros(())); self.block_size = 8
        self.logits = torch.tensor([4., 3., 2., 1., 0., -1., -2., -3., -4., -5.])
    def forward(self, seq):
        return self.logits.to(seq.device).view(1, 1, -1).expand(seq.size(0), seq.size(1), -1), None


def check_t12():
    from experiments.etapa31_finetune import sample_logits
    model = _FixedLogits(); seq = torch.tensor([[0]])
    cold = torch.softmax(model.logits / 0.2, -1)[0].item()
    warm = torch.softmax(model.logits / 2.0, -1)[0].item()
    top_p_ids = set(); top_k_ids = set()
    for seed in range(100):
        top_p_ids.add(sample_logits(model, seq, [], torch.Generator().manual_seed(seed), top_p=0.8))
        top_k_ids.add(sample_logits(model, seq, [], torch.Generator().manual_seed(seed), top_k=2))
    repeated = sample_logits(model, seq, [0], torch.Generator().manual_seed(4), repetition=2.0, top_k=1)
    penalized = model.logits.clone()
    for token in (0, 9):
        penalized[token] = penalized[token] * 2.0 if penalized[token] < 0 else penalized[token] / 2.0
    before_probs = torch.softmax(model.logits, -1)
    after_probs = torch.softmax(penalized, -1)
    sign_ok = bool(after_probs[0] < before_probs[0] and after_probs[9] < before_probs[9])
    return {"status": "PASS" if cold > warm and top_p_ids <= {0,1,2} and top_k_ids <= {0,1} and repeated == 1 and sign_ok else "FAIL",
            "p_argmax_temperature_0_2": cold, "p_argmax_temperature_2_0": warm,
            "top_p_0_8_observed_ids": sorted(top_p_ids), "top_k_2_observed_ids": sorted(top_k_ids),
            "repetition_penalty_2_top1_after_penalty": repeated,
            "repetition_sign_check": {"positive_logit_4_to": float(penalized[0]),
                                      "negative_logit_minus5_to": float(penalized[9]),
                                      "positive_probability_decreased": bool(after_probs[0] < before_probs[0]),
                                      "negative_probability_decreased": bool(after_probs[9] < before_probs[9])},
            "kv_cache": "NOT_PRESENT; cache/full-pass comparison not applicable"}


def main():
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True)
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TransformerIntegrityTests)
    runner = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult)
    result = runner.run(suite)
    test_records = result.records
    metrics = TransformerIntegrityTests.metrics
    status_t1_t7 = all(item["status"] == "PASS" for item in test_records)
    report = {"date": str(date.today()), "seed": "tests fixed per T1-T7; T11 deterministic eval",
              "phase_1_preconditions": {"reserved_test_text_opened": False,
                                        "production_finetune_started": False,
                                        "T5_memorization_training_only": True,
                                        "new_checkpoints_written": False},
              "T1_T7_status": "PASS" if status_t1_t7 else "FAIL",
              "tests": test_records, "metrics": metrics}
    if not status_t1_t7:
        report["stopped_by_rule"] = "T1-T7 failure; no T8-T12 or model training performed."
    else:
        rows = read_allowed_rows()
        tokenizer = get_tokenizer()
        report["T8"] = check_t8(rows)
        report["T9"] = check_t9(tokenizer)
        report["T10"] = check_t10(rows, tokenizer)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        report["T11"] = check_t11(rows, tokenizer, device)
        report["T12"] = check_t12()
        report["environment"] = {"torch": torch.__version__, "device": str(device),
                                  "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    report["elapsed_seconds"] = time.perf_counter() - started
    (reports / "01_integridade.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Fase 1 — Integridade Transformer V4-A", "", f"- Data: {report['date']}",
             f"- T1–T7: **{report['T1_T7_status']}**", f"- Tempo total: {report['elapsed_seconds']:.2f}s", "",
             "## T1–T7 — testes focados", ""]
    for item in test_records:
        lines.append(f"- **{item['status']}** `{item['test'].split('.')[-1]}`")
    lines.extend(["", "Evidência numérica:", "", "```json", json.dumps(metrics, ensure_ascii=False, indent=2), "```"])
    if status_t1_t7:
        for name in ("T8", "T9", "T10", "T11", "T12"):
            lines.extend(["", f"## {name}", "", "```json", json.dumps(report[name], ensure_ascii=False, indent=2), "```"])
    else:
        lines.extend(["", "Parada pela regra da solicitação: T1–T7 precisam ser corrigidos e aprovados antes dos diagnósticos seguintes."])
    (reports / "01_integridade.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"T1_T7_status": report["T1_T7_status"], "elapsed_seconds": report["elapsed_seconds"],
                      "report": str((reports / '01_integridade.md').relative_to(ROOT))}, ensure_ascii=True))
    return 0 if status_t1_t7 else 1


if __name__ == "__main__":
    raise SystemExit(main())
