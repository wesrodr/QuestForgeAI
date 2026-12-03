"""Unit tests for the resumable V4 three-phase training pipeline helpers."""

import random
import tempfile
import unittest
from pathlib import Path

try:
    from experiments.train_v4_sequential import (
        Sample,
        _collate,
        _response_units,
        _save_checkpoint,
        _window_tokens,
        _continued_lr,
        _update_limit,
        _apply_checkpoint_retention,
        build_pretraining_batch,
        encode_supervised_record,
    )
except ModuleNotFoundError as exc:
    if exc.name != "experiments.train_v4_sequential":
        raise
    LEGACY_IMPLEMENTATION_AVAILABLE = False
else:
    LEGACY_IMPLEMENTATION_AVAILABLE = True


class WhitespaceTokenizer:
    @staticmethod
    def encode(text):
        return list(range(len(text.split())))


@unittest.skipUnless(LEGACY_IMPLEMENTATION_AVAILABLE, "Retired V4 training pipeline; tests remain with historical V4 records.")
class TestV4SequentialPipeline(unittest.TestCase):
    def test_document_windows_preserve_all_adjacent_transitions(self):
        ids = list(range(1300))
        chunks = list(_window_tokens(ids, 512))
        rebuilt = list(chunks[0])
        for chunk in chunks[1:]:
            rebuilt.extend(chunk[1:])
        self.assertEqual(rebuilt, ids)
        self.assertTrue(all(1 < len(chunk) <= 512 for chunk in chunks))

    def test_sentence_and_clause_segmentation_preserves_exact_response(self):
        response = "Primeira frase; mantém a pausa.\nAção concluída, com acentos! Último ponto?"
        units = _response_units(response)
        self.assertGreater(len(units), 1)
        self.assertEqual("".join(units), response)

    def test_supervised_collation_masks_prompt_but_keeps_response_targets(self):
        sample = Sample((10, 11, 12, 13, 14), 3, "general_instruction", "row-1")
        _, targets, _ = _collate([sample], device=__import__("torch").device("cpu"), supervised=True)
        self.assertEqual(targets.tolist(), [[-100, -100, 13, 14]])

    def test_long_answer_is_segmented_without_dropping_units(self):
        response = "Uma ação foi preparada. " * 12
        row = {"source_record": "long-1", "instruction": "Resuma as ações.", "response": response}
        samples, reason = encode_supervised_record(row, WhitespaceTokenizer(), 10, "general_instruction")
        self.assertIsNone(reason)
        self.assertGreater(len(samples), 1)
        self.assertTrue(all(len(sample.token_ids) - 1 <= 10 for sample in samples))

    def test_overlong_prompt_is_rejected_with_explicit_reason(self):
        row = {"source_record": "long-prompt", "instruction": "contexto " * 40, "response": "Resposta."}
        samples, reason = encode_supervised_record(row, WhitespaceTokenizer(), 18, "general_instruction")
        self.assertEqual(samples, [])
        self.assertEqual(reason, "prompt_exceeds_context")

    def test_weighted_pretraining_sampler_is_seed_reproducible(self):
        groups = {"a": [Sample(tuple(range(1, 20)), None, "pretraining", "a1")],
                  "b": [Sample(tuple(range(21, 40)), None, "pretraining", "b1")],
                  "c": [Sample(tuple(range(41, 60)), None, "pretraining", "c1")]}
        weights = {"a": 0.4, "b": 0.3, "c": 0.3}
        batch1 = build_pretraining_batch(groups, 8, random.Random(42), "cpu", weights)[2]
        batch2 = build_pretraining_batch(groups, 8, random.Random(42), "cpu", weights)[2]
        self.assertEqual([x.record_id for x in batch1], [x.record_id for x in batch2])

    def test_checkpoint_writer_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.pt"
            _save_checkpoint(path, {"weight": 1})
            with self.assertRaises(FileExistsError):
                _save_checkpoint(path, {"weight": 2})

    def test_update_budget_uses_actual_remaining_targets_with_independent_cap(self):
        limit = _update_limit(20_000_000, 17_550_743, 2048, 2.0, 50_000, current_step=9766)
        self.assertEqual(limit, 12158)
        self.assertEqual(_update_limit(1000, 0, 10, 2.0, 25, current_step=0), 25)

    def test_resume_schedule_continues_current_lr_without_warmup_jump(self):
        start = _continued_lr(9766, 9766, 12160, 3e-5, 3e-6)
        next_update = _continued_lr(9767, 9766, 12160, 3e-5, 3e-6)
        end = _continued_lr(12160, 9766, 12160, 3e-5, 3e-6)
        self.assertAlmostEqual(start, 3e-5)
        self.assertLess(next_update, start)
        self.assertGreater(next_update, 2.99e-5)
        self.assertAlmostEqual(end, 3e-6)

    def test_retention_never_removes_preexisting_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "phase"
            folder = stage / "checkpoints"
            folder.mkdir(parents=True)
            old = folder / "p_step_00000001.pt"
            old.write_bytes(b"existing")
            protected = {old.resolve()}
            (folder / "p_step_00000002.pt").write_bytes(b"new-2")
            (folder / "p_step_00000003.pt").write_bytes(b"new-3")
            removed = _apply_checkpoint_retention(stage, "p", protected, 1)
            self.assertTrue(old.exists())
            self.assertFalse((folder / "p_step_00000002.pt").exists())
            self.assertTrue((folder / "p_step_00000003.pt").exists())
            self.assertEqual(len(removed), 1)


if __name__ == "__main__":
    unittest.main()
