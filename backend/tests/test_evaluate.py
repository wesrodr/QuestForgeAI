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
from backend.training.evaluate import evaluate_model
from backend.training.prepare_data import prepare_data


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
