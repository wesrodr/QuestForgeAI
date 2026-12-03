"""Testes para avaliação do MiniGPT."""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.config import TrainingConfig
from backend.training.evaluate import evaluate_model, evaluate_split_full
from backend.training.prepare_data import prepare_data
from backend.training.tokenizer import DATASET_PATH


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DATASET_PATH.is_file():
            raise unittest.SkipTest("Dataset de avaliação V4 foi arquivado; avaliação histórica exige restaurar o backup.")
        cls.datasets = prepare_data()

    def test_losses_weights_and_training_mode_are_preserved(self):
        for device in DEVICES:
            with self.subTest(device=device.type):
                config = TrainingConfig(
                    batch_size=2, block_size=16, eval_iters=2,
                    n_embd=32, n_head=4, n_layer=1, dropout=0.0, device=device,
                )
                model = MiniGPT(
                    vocab_size=config.vocab_size, block_size=config.block_size,
                    n_embd=config.n_embd, n_head=config.n_head,
                    n_layer=config.n_layer, dropout=config.dropout,
                ).to(device)
                model.train()
                weights_before = [p.detach().clone() for p in model.parameters()]
                losses = evaluate_model(model, self.datasets, config)
                self.assertEqual(set(losses), {"train", "val"})
                self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in losses.values()))
                self.assertTrue(model.training)
                self.assertTrue(all(torch.equal(before, after) for before, after in zip(weights_before, model.parameters())))

                model.eval()
                evaluate_model(model, self.datasets, config)
                self.assertFalse(model.training)

    def test_deterministic_full_split_covers_every_record_and_transition_once(self):
        class ZeroLogitModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block_size = 384

            def forward(self, idx):
                return torch.zeros((*idx.shape, 157), device=idx.device), None

        for split in ("train", "val"):
            sequences = self.datasets[split]
            metrics = evaluate_split_full(
                ZeroLogitModel(), sequences, block_size=384, batch_size=8, device="cpu"
            )
            expected_targets = sum(len(sequence) - 1 for sequence in sequences)
            self.assertEqual(metrics["records"], len(sequences))
            self.assertEqual(metrics["tokens"], expected_targets)
            self.assertEqual(sum(item["count"] for item in metrics["categories"].values()), expected_targets)
            self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])).item())
            self.assertGreater(metrics["windows"], len(sequences))


if __name__ == "__main__":
    unittest.main(verbosity=2)
