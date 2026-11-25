"""Testes da configuração central do futuro treinamento."""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.tokenizer import vocab_size


class TestTrainingConfig(unittest.TestCase):
    def test_default_values(self):
        config = DEFAULT_CONFIG
        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.block_size, 64)
        self.assertEqual(config.learning_rate, 0.0003)
        self.assertEqual(config.max_iters, 500)
        self.assertEqual(config.eval_interval, 50)
        self.assertEqual(config.eval_iters, 20)
        self.assertEqual(config.weight_decay, 0.01)
        self.assertEqual(config.grad_clip, 1.0)
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.dropout, 0.1)
        self.assertEqual(config.n_embd, 128)
        self.assertEqual(config.n_head, 4)
        self.assertEqual(config.n_layer, 4)
        self.assertEqual(config.vocab_size, vocab_size)
        self.assertEqual(config.optimizer_name, "AdamW")
        self.assertIs(config.dtype, torch.float32)

    def test_automatic_device(self):
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(DEFAULT_CONFIG.device.type, expected)

    def test_minigpt_architecture_compatibility(self):
        cfg = DEFAULT_CONFIG
        model = MiniGPT(
            vocab_size=cfg.vocab_size,
            block_size=cfg.block_size,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            n_layer=cfg.n_layer,
            dropout=cfg.dropout,
        )
        self.assertEqual(model.vocab_size, cfg.vocab_size)
        self.assertEqual(model.block_size, cfg.block_size)
        self.assertEqual(model.n_embd, cfg.n_embd)
        self.assertEqual(len(model.blocks), cfg.n_layer)

    def test_invalid_values_are_rejected(self):
        invalid = (
            {"batch_size": 0},
            {"max_iters": -1},
            {"eval_interval": 0},
            {"eval_iters": 0},
            {"block_size": -2},
            {"learning_rate": 0},
            {"weight_decay": -0.1},
            {"grad_clip": 0},
            {"seed": -1},
            {"dropout": 1.0},
            {"n_embd": 128, "n_head": 3},
        )
        for overrides in invalid:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainingConfig(**overrides)

    def test_customization_does_not_change_defaults(self):
        custom = TrainingConfig(batch_size=8, max_iters=25, learning_rate=0.001, n_embd=64, n_head=4)
        self.assertEqual(custom.batch_size, 8)
        self.assertEqual(custom.max_iters, 25)
        self.assertEqual(custom.learning_rate, 0.001)
        self.assertEqual(custom.n_embd, 64)
        self.assertEqual(DEFAULT_CONFIG.batch_size, 16)
        self.assertEqual(DEFAULT_CONFIG.max_iters, 500)
        with self.assertRaises(AttributeError):
            custom.batch_size = 32


if __name__ == "__main__":
    unittest.main(verbosity=2)
