"""Testes curtos do ciclo de treinamento MiniGPT."""

import sys
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.config import TrainingConfig
from backend.training.train import build_model, train_model
from backend.training.prepare_data import prepare_data
from backend.training.tokenizer import DATASET_PATH, vocab_size


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = prepare_data() if DATASET_PATH.is_file() else None

    def _short_config(self, device):
        return TrainingConfig(
            batch_size=2, block_size=16, learning_rate=0.001,
            max_iters=2, eval_interval=1, eval_iters=1, grad_clip=1.0,
            seed=123, dropout=0.0, n_embd=32, n_head=4, n_layer=1,
            vocab_size=vocab_size, device=device,
        )

    def test_model_initialization_uses_configuration(self):
        config = self._short_config(torch.device("cpu"))
        model = build_model(config)
        self.assertEqual(model.vocab_size, config.vocab_size)
        self.assertEqual(model.block_size, config.block_size)
        self.assertEqual(model.n_embd, config.n_embd)
        self.assertEqual(len(model.blocks), config.n_layer)
        self.assertTrue(all(p.dtype is torch.float32 for p in model.parameters()))

    def test_training_rejects_configuration_out_of_sync_with_tokenizer(self):
        config = self._short_config(torch.device("cpu"))
        config = TrainingConfig(
            batch_size=config.batch_size, block_size=config.block_size,
            learning_rate=config.learning_rate, max_iters=config.max_iters,
            eval_interval=config.eval_interval, eval_iters=config.eval_iters,
            weight_decay=config.weight_decay, grad_clip=config.grad_clip,
            seed=config.seed, dropout=config.dropout, n_embd=config.n_embd,
            n_head=config.n_head, n_layer=config.n_layer, vocab_size=64,
            device=config.device,
        )
        with self.assertRaisesRegex(ValueError, "não corresponde ao tokenizador"):
            train_model(config=config, datasets=self.datasets, auto_checkpoint=False)

    @unittest.skipUnless(DATASET_PATH.is_file(),
                         "Dataset V4 de treino foi arquivado; treinamento histórico depende de restaurar o backup.")
    def test_short_training_updates_weights_and_records_losses(self):
        for device in DEVICES:
            with self.subTest(device=device.type):
                config = self._short_config(device)
                model = build_model(config)
                before = [p.detach().clone() for p in model.parameters()]
                result = train_model(
                    config=config, datasets=self.datasets, model=model,
                    log_interval=1, auto_checkpoint=False,
                )
                self.assertIs(result.model, model)
                self.assertEqual([item["step"] for item in result.history], [0, 1, 2])
                self.assertTrue(all(torch.isfinite(torch.tensor(item["train_loss"])).item() for item in result.history))
                self.assertTrue(all(torch.isfinite(torch.tensor(item["val_loss"])).item() for item in result.history))
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
                self.assertEqual(next(model.parameters()).device.type, device.type)
                self.assertTrue(result.memory_history)
                for sample in result.memory_history:
                    if device.type == "cuda":
                        self.assertIsInstance(sample["allocated_bytes"], int)
                        self.assertIsInstance(sample["peak_allocated_bytes"], int)
                        self.assertIsInstance(sample["reserved_bytes"], int)
                    else:
                        self.assertIsNone(sample["allocated_bytes"])
                        self.assertIsNone(sample["peak_allocated_bytes"])
                        self.assertIsNone(sample["reserved_bytes"])

    @unittest.skipUnless(DATASET_PATH.is_file(),
                         "Dataset V4 de treino foi arquivado; treinamento histórico depende de restaurar o backup.")
    def test_automatic_checkpoints_are_periodic_final_and_never_overwritten(self):
        config = TrainingConfig(
            batch_size=2, block_size=16, learning_rate=0.001,
            max_iters=3, eval_interval=2, eval_iters=1, grad_clip=1.0,
            seed=123, dropout=0.0, n_embd=32, n_head=4, n_layer=1,
            vocab_size=vocab_size, device=torch.device("cpu"),
        )
        with tempfile.TemporaryDirectory(prefix="questforge_auto_ckpt_") as temp_dir:
            result = train_model(
                config=config, datasets=self.datasets, log_interval=10,
                auto_checkpoint=True, checkpoint_dir=temp_dir, checkpoint_interval=2,
            )
            checkpoint_dir = Path(temp_dir)
            expected_names = {"questforge_iter_0002.pt", "questforge_iter_0003.pt"}
            self.assertTrue(expected_names.issubset({p.name for p in checkpoint_dir.glob("*.pt")}))
            periodic = checkpoint_dir / "questforge_iter_0002.pt"
            before_hash = hashlib.sha256(periodic.read_bytes()).hexdigest()
            periodic_state = torch.load(periodic, map_location="cpu", weights_only=True)
            self.assertEqual(periodic_state["iteration"], 2)
            self.assertEqual(periodic_state["history"][-1]["step"], 2)
            best_files = list(checkpoint_dir.glob("questforge_best_val_iter_*.pt"))
            self.assertTrue(best_files)
            best_state = min(
                (torch.load(path, map_location="cpu", weights_only=True) for path in best_files),
                key=lambda state: state["history"][-1]["val_loss"],
            )
            self.assertAlmostEqual(
                best_state["history"][-1]["val_loss"],
                min(item["val_loss"] for item in result.history),
            )

            # Another run at the same iteration receives a unique suffixed name.
            train_model(
                config=config, datasets=self.datasets, log_interval=10,
                auto_checkpoint=True, checkpoint_dir=temp_dir, checkpoint_interval=2,
            )
            self.assertTrue((checkpoint_dir / "questforge_iter_0002_001.pt").is_file())
            self.assertTrue((checkpoint_dir / "questforge_iter_0003_001.pt").is_file())
            self.assertGreaterEqual(len(list(checkpoint_dir.glob("questforge_best_val_iter_*.pt"))), 2)
            self.assertEqual(hashlib.sha256(periodic.read_bytes()).hexdigest(), before_hash)
            self.assertEqual(result.iteration, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
