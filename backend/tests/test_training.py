"""Testes curtos do ciclo de treinamento MiniGPT."""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.config import TrainingConfig
from backend.training.train import build_model, train_model
from backend.training.prepare_data import prepare_data


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = prepare_data()

    def _short_config(self, device):
        return TrainingConfig(
            batch_size=2, block_size=16, learning_rate=0.001,
            max_iters=2, eval_interval=1, eval_iters=1, grad_clip=1.0,
            seed=123, dropout=0.0, n_embd=32, n_head=4, n_layer=1,
            vocab_size=64, device=device,
        )

    def test_model_initialization_uses_configuration(self):
        config = self._short_config(torch.device("cpu"))
        model = build_model(config)
        self.assertEqual(model.vocab_size, config.vocab_size)
        self.assertEqual(model.block_size, config.block_size)
        self.assertEqual(model.n_embd, config.n_embd)
        self.assertEqual(len(model.blocks), config.n_layer)
        self.assertTrue(all(p.dtype is torch.float32 for p in model.parameters()))

    def test_short_training_updates_weights_and_records_losses(self):
        for device in DEVICES:
            with self.subTest(device=device.type):
                config = self._short_config(device)
                model = build_model(config)
                before = [p.detach().clone() for p in model.parameters()]
                result = train_model(config=config, datasets=self.datasets, model=model, log_interval=1)
                self.assertIs(result.model, model)
                self.assertEqual([item["step"] for item in result.history], [0, 1, 2])
                self.assertTrue(all(torch.isfinite(torch.tensor(item["train_loss"])).item() for item in result.history))
                self.assertTrue(all(torch.isfinite(torch.tensor(item["val_loss"])).item() for item in result.history))
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
                self.assertEqual(next(model.parameters()).device.type, device.type)


if __name__ == "__main__":
    unittest.main(verbosity=2)
