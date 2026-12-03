"""Testes de integração para TransformerBlock e MiniGPT (Etapa 5.4)."""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT, TransformerBlock
from backend.training.prepare_data import get_batch, prepare_data
from backend.training.tokenizer import DATASET_PATH, vocab_size


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


class TestTransformerBlock(unittest.TestCase):
    def test_shapes_lengths_and_gradients(self):
        for device in DEVICES:
            for cfg in ({}, {"n_embd": 32, "n_head": 2, "block_size": 16, "dropout": 0.0}):
                block = TransformerBlock(**cfg).to(device)
                width = cfg.get("n_embd", 128)
                max_len = cfg.get("block_size", 64)
                for batch, length in ((2, 1), (3, min(7, max_len)), (1, max_len)):
                    x = torch.randn(batch, length, width, device=device, requires_grad=True)
                    out = block(x)
                    self.assertEqual(out.shape, (batch, length, width))
                    self.assertEqual(out.device.type, device.type)
                    self.assertTrue(torch.isfinite(out).all().item())
                    out.square().mean().backward()
                    self.assertTrue(x.grad is not None and torch.isfinite(x.grad).all().item())
                    for param in block.parameters():
                        self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all().item())
                    block.zero_grad(set_to_none=True)

    def test_invalid_configuration_and_shape(self):
        with self.assertRaises(ValueError):
            TransformerBlock(n_embd=10, n_head=3)
        with self.assertRaises(ValueError):
            TransformerBlock()(torch.randn(2, 3, 64))


class TestMiniGPT(unittest.TestCase):
    def test_forward_defaults_and_variable_inputs(self):
        model = MiniGPT()
        self.assertEqual(len(model.blocks), 4)
        for device in DEVICES:
            model = MiniGPT().to(device).eval()
            for batch, length in ((1, 1), (3, 12), (2, 64)):
                idx = torch.randint(0, vocab_size, (batch, length), device=device)
                logits, loss = model(idx)
                self.assertEqual(logits.shape, (batch, length, vocab_size))
                self.assertEqual(logits.device.type, device.type)
                self.assertIsNone(loss)
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_targets_loss_and_backward(self):
        for device in DEVICES:
            model = MiniGPT().to(device)
            idx = torch.randint(0, vocab_size, (3, 17), device=device)
            targets = torch.randint(0, vocab_size, (3, 17), device=device)
            logits, loss = model(idx, targets)
            self.assertEqual(logits.shape, (3, 17, vocab_size))
            self.assertEqual(loss.ndim, 0)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            params = [p for p in model.parameters() if p.requires_grad]
            self.assertTrue(all(p.grad is not None for p in params))
            self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in params))

    def test_validation(self):
        model = MiniGPT()
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 65, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.tensor([[vocab_size]]))
        with self.assertRaises(TypeError):
            model(torch.ones(1, 2, dtype=torch.float32))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, dtype=torch.long), torch.tensor([[0, vocab_size]]))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, dtype=torch.long), torch.tensor([[-100, -100]]))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, dtype=torch.long), torch.tensor([[-101, 0]]))
        with self.assertRaises(ValueError):
            MiniGPT(n_embd=30, n_head=4)

    def test_full_model_causality(self):
        for device in DEVICES:
            model = MiniGPT().to(device).eval()
            first = torch.randint(0, vocab_size, (2, 16), device=device)
            second = first.clone()
            second[:, 9] = (second[:, 9] + 1) % vocab_size
            with torch.no_grad():
                logits_a, _ = model(first)
                logits_b, _ = model(second)
            self.assertTrue(torch.allclose(logits_a[:, :9], logits_b[:, :9], atol=1e-6, rtol=1e-5))

    @unittest.skipUnless(DATASET_PATH.is_file(),
                         "Dataset de treino V4 arquivado; integração histórica depende de restaurar o backup.")
    def test_prepare_data_batch_integration(self):
        datasets = prepare_data()
        device = DEVICES[0]
        idx, targets = get_batch("train", datasets=datasets, batch_size=2, block_size=64, device=device)
        model = MiniGPT().to(device)
        logits, loss = model(idx, targets)
        self.assertEqual(idx.shape, (2, 64))
        self.assertEqual(targets.shape, (2, 64))
        self.assertEqual(logits.shape, (2, 64, vocab_size))
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
