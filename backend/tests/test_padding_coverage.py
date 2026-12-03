import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model import MiniGPT
from backend.training.prepare_data import get_batch, prepare_data
from backend.training.tokenizer import DATASET_PATH, vocab_size


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


class PaddingBatchTests(unittest.TestCase):
    def test_short_equal_and_long_records_are_sampleable(self):
        block = 4
        for size in (3, 5, 9):  # transitions: 2, 4, and 8
            sequence = torch.arange(1, size + 1, dtype=torch.long)
            x, y = get_batch(
                "train", {"train": [sequence], "val": [sequence]},
                batch_size=1, block_size=block, device="cpu",
                generator=torch.Generator().manual_seed(23),
            )
            valid = y[0] != -100
            self.assertEqual(int(valid.sum()), min(size - 1, block))
            self.assertEqual(x.shape, (1, block))
            self.assertTrue(torch.equal(y[0, valid], x[0, valid] + 1))
            self.assertTrue(torch.all(y[0, ~valid] == -100))

    def test_real_padding_id_occurrence_is_not_ignored(self):
        sequence = torch.tensor([2, 0, 3], dtype=torch.long)
        x, y = get_batch(
            "train", {"train": [sequence], "val": [sequence]},
            batch_size=1, block_size=4, device="cpu",
            generator=torch.Generator().manual_seed(1),
        )
        self.assertEqual(x[0, 1].item(), 0)
        self.assertEqual(y[0, 0].item(), 0)  # Real target ID 0 remains supervised.
        self.assertEqual(int((y != -100).sum()), 2)

    def test_long_window_never_crosses_a_mission_boundary(self):
        first = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
        second = torch.tensor([11, 12, 13, 14, 15, 16, 17], dtype=torch.long)
        datasets = {"train": [first, second], "val": [first, second]}
        x, y = get_batch(
            "train", datasets, batch_size=32, block_size=4, device="cpu",
            generator=torch.Generator().manual_seed(42),
        )
        for row in range(x.shape[0]):
            valid = y[row] != -100
            pairs = list(zip(x[row, valid].tolist(), y[row, valid].tolist()))
            self.assertTrue(all(b == a + 1 for a, b in pairs))

    def test_real_sequence_loss_matches_its_right_padded_form(self):
        torch.manual_seed(5)
        model = MiniGPT(vocab_size=vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0).eval()
        x_real = torch.tensor([[4, 7, 0, 9]], dtype=torch.long)
        y_real = torch.tensor([[7, 0, 9, 2]], dtype=torch.long)
        x_padded = torch.tensor([[4, 7, 0, 9, 0, 0, 0, 0]], dtype=torch.long)
        y_padded = torch.tensor([[7, 0, 9, 2, -100, -100, -100, -100]], dtype=torch.long)
        with torch.inference_mode():
            logits_real, loss_real = model(x_real, y_real)
            logits_padded, loss_padded = model(x_padded, y_padded)
        self.assertTrue(torch.allclose(logits_real, logits_padded[:, :4], atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(loss_real, loss_padded, atol=1e-6, rtol=1e-5))

    @unittest.skipUnless(DATASET_PATH.is_file(),
                         "Dataset V4 não está na árvore ativa; teste de cobertura requer restaurar o backup arquivado.")
    def test_full_dataset_records_are_all_eligible_and_sampling_is_reproducible(self):
        datasets = prepare_data()
        self.assertEqual((len(datasets["train"]), len(datasets["val"])), (400, 50))
        tracker = {}
        x1, y1 = get_batch(
            "train", datasets, batch_size=5000, block_size=384, device="cpu",
            generator=torch.Generator().manual_seed(421), coverage_tracker=tracker,
        )
        self.assertEqual(x1.shape, (5000, 384))
        self.assertTrue(all(count > 0 for count in tracker["record_sample_counts"]))
        x2, y2 = get_batch(
            "train", datasets, batch_size=128, block_size=384, device="cpu",
            generator=torch.Generator().manual_seed(77),
        )
        x3, y3 = get_batch(
            "train", datasets, batch_size=128, block_size=384, device="cpu",
            generator=torch.Generator().manual_seed(77),
        )
        self.assertTrue(torch.equal(x2, x3) and torch.equal(y2, y3))

    def test_masked_forward_backward_cpu_and_cuda(self):
        sequence = torch.arange(1, 7, dtype=torch.long)
        batch_x, batch_y = get_batch(
            "train", {"train": [sequence], "val": [sequence]},
            batch_size=2, block_size=8, device="cpu",
        )
        for device in DEVICES:
            model = MiniGPT(vocab_size=vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0).to(device)
            _, loss = model(batch_x.to(device), batch_y.to(device))
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
