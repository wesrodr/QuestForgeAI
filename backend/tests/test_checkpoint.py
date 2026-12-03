"""Testes do salvamento, carregamento e retomada via checkpoint."""

from dataclasses import replace
from pathlib import Path
import random
import sys
import tempfile
import unittest

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.prepare_data import prepare_data
from backend.training.tokenizer import FIXED_CHARACTERS, LEGACY_TOKENIZER_VERSION, TOKENIZER_VERSION
from backend.training.train import train_model


DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


def _assert_nested_equal(test_case, left, right):
    if isinstance(left, torch.Tensor):
        test_case.assertTrue(torch.equal(left.cpu(), right.cpu()))
    elif isinstance(left, dict):
        test_case.assertEqual(left.keys(), right.keys())
        for key in left:
            _assert_nested_equal(test_case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test_case.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            _assert_nested_equal(test_case, a, b)
    else:
        test_case.assertEqual(left, right)


class TestCheckpoint(unittest.TestCase):
    def _config(self, device):
        return TrainingConfig(
            batch_size=2, block_size=16, max_iters=2, eval_interval=1,
            eval_iters=1, n_embd=32, n_head=4, n_layer=1, dropout=0.0,
            device=device,
        )

    def _model_and_optimizer_with_state(self, device):
        config = self._config(device)
        model = MiniGPT(
            vocab_size=config.vocab_size, block_size=config.block_size,
            n_embd=config.n_embd, n_head=config.n_head,
            n_layer=config.n_layer, dropout=config.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        x = torch.randint(0, config.vocab_size, (2, config.block_size), device=device)
        targets = torch.randint(0, config.vocab_size, (2, config.block_size), device=device)
        _, loss = model(x, targets)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return config, model, optimizer

    def test_save_load_and_restore_state_cpu_and_cuda(self):
        for device in DEVICES:
            with self.subTest(device=device.type), tempfile.TemporaryDirectory(prefix="questforge_ckpt_") as temp_dir:
                path = Path(temp_dir) / "model.pt"
                config, model, optimizer = self._model_and_optimizer_with_state(device)
                model_before = {key: value.detach().clone() for key, value in model.state_dict().items()}
                optimizer_before = optimizer.state_dict()
                history = [
                    {"step": 0, "train_loss": 4.1, "val_loss": 4.2},
                    {"step": 2, "train_loss": 3.9, "val_loss": 4.0},
                ]
                returned_path = save_checkpoint(
                    path, model, optimizer=optimizer, iteration=2, config=config, history=history
                )
                self.assertEqual(returned_path, path)
                restored = load_checkpoint(path, map_location=device, restore_optimizer=True)

                self.assertEqual(restored.iteration, 2)
                self.assertEqual(restored.config, config)
                self.assertEqual(restored.history, history)
                self.assertEqual(restored.train_losses, [4.1, 3.9])
                self.assertEqual(restored.val_losses, [4.2, 4.0])
                self.assertEqual(restored.tokenizer["vocab_size"], config.vocab_size)
                self.assertEqual(restored.tokenizer["version"], TOKENIZER_VERSION)
                self.assertEqual(restored.tokenizer["normalization"], "none")
                self.assertEqual(restored.tokenizer["stoi"], {ch: i for i, ch in enumerate(restored.tokenizer["chars"])})
                self.assertEqual(restored.tokenizer["itos"], {i: ch for i, ch in enumerate(restored.tokenizer["chars"])})
                self.assertIsInstance(restored.rng_state, dict)
                self.assertEqual(restored.model.lm_head.out_features, config.vocab_size)
                for name, value in restored.model.state_dict().items():
                    self.assertTrue(torch.equal(value.cpu(), model_before[name].cpu()), name)
                self.assertIsNotNone(restored.optimizer)
                _assert_nested_equal(self, optimizer_before, restored.optimizer.state_dict())

                cpu_loaded = load_checkpoint(path, map_location="cpu")
                self.assertEqual(next(cpu_loaded.model.parameters()).device.type, "cpu")

    def test_missing_invalid_and_incompatible_files(self):
        with tempfile.TemporaryDirectory(prefix="questforge_ckpt_errors_") as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(FileNotFoundError, "não encontrado"):
                load_checkpoint(root / "missing.pt")

            invalid_path = root / "invalid.pt"
            invalid_path.write_bytes(b"not a torch checkpoint")
            with self.assertRaisesRegex(ValueError, "Não foi possível carregar"):
                load_checkpoint(invalid_path)

            version_path = root / "wrong_version.pt"
            torch.save({"format": "questforge_minigpt_checkpoint", "format_version": 999}, version_path)
            with self.assertRaisesRegex(ValueError, "Versão incompatível"):
                load_checkpoint(version_path)

            config, model, _ = self._model_and_optimizer_with_state(torch.device("cpu"))
            exists_path = root / "exists.pt"
            save_checkpoint(exists_path, model, iteration=1, config=config)
            with self.assertRaisesRegex(FileExistsError, "já existe"):
                save_checkpoint(exists_path, model, iteration=2, config=config)

    def test_optimizer_absence_and_explicit_restore_requirement(self):
        with tempfile.TemporaryDirectory(prefix="questforge_ckpt_optimizer_") as temp_dir:
            config, model, _ = self._model_and_optimizer_with_state(torch.device("cpu"))
            path = Path(temp_dir) / "without_optimizer.pt"
            save_checkpoint(path, model, iteration=0, config=config)
            state = load_checkpoint(path, map_location="cpu")
            self.assertIsNone(state.optimizer)
            self.assertIsNone(state.optimizer_state_dict)
            with self.assertRaisesRegex(ValueError, "não contém estado do otimizador"):
                load_checkpoint(path, restore_optimizer=True)

    @unittest.skipUnless((PROJECT_ROOT / "dataset" / "quests.txt").is_file(),
                         "Dataset legado V4 ausente do repositório ativo; recuperável no backup verificado.")
    def test_training_can_resume_from_checkpoint_state(self):
        datasets = prepare_data()
        full_config = replace(self._config(torch.device("cpu")), max_iters=2, eval_interval=1)
        uninterrupted = train_model(
            config=full_config, datasets=datasets, log_interval=10,
            auto_checkpoint=False,
        )
        short_config = replace(full_config, max_iters=1)
        first_run = train_model(
            config=short_config, datasets=datasets, log_interval=10,
            auto_checkpoint=False,
        )
        with tempfile.TemporaryDirectory(prefix="questforge_ckpt_resume_") as temp_dir:
            path = Path(temp_dir) / "resume.pt"
            save_checkpoint(
                path, first_run.model, optimizer=first_run.optimizer,
                iteration=first_run.iteration, config=first_run.config,
                history=first_run.history,
                rng_state=first_run.rng_state,
            )
            state = load_checkpoint(path, map_location="cpu", restore_optimizer=True)
            resumed_config = replace(state.config, max_iters=2)
            resumed = train_model(
                config=resumed_config,
                datasets=datasets,
                model=state.model,
                optimizer_state_dict=state.optimizer.state_dict(),
                start_iteration=state.iteration,
                history=state.history,
                rng_state=state.rng_state,
                log_interval=10,
                auto_checkpoint=False,
            )
            self.assertEqual(resumed.iteration, 2)
            self.assertEqual([row["step"] for row in resumed.history], [0, 1, 2])
            self.assertEqual(resumed.config.max_iters, 2)
            self.assertEqual(resumed.history, uninterrupted.history)
            for resumed_parameter, uninterrupted_parameter in zip(
                resumed.model.parameters(), uninterrupted.model.parameters()
            ):
                self.assertTrue(torch.equal(resumed_parameter, uninterrupted_parameter))

    def test_random_generator_states_are_restored(self):
        for device in DEVICES:
            with self.subTest(device=device.type):
                random.seed(135)
                torch.manual_seed(246)
                generators = {"batch": torch.Generator(device="cpu").manual_seed(357)}
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(468)
                saved = capture_rng_state(generators)
                expected_python = random.random()
                expected_cpu = torch.rand(5)
                expected_batch = torch.rand(5, generator=generators["batch"])
                expected_cuda = torch.rand(5, device=device) if device.type == "cuda" else None

                random.seed(1)
                torch.manual_seed(2)
                generators["batch"].manual_seed(3)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(4)
                self.assertTrue(restore_rng_state(saved, generators))

                self.assertEqual(random.random(), expected_python)
                self.assertTrue(torch.equal(torch.rand(5), expected_cpu))
                self.assertTrue(torch.equal(torch.rand(5, generator=generators["batch"]), expected_batch))
                if device.type == "cuda":
                    self.assertTrue(torch.equal(torch.rand(5, device="cuda"), expected_cuda))

    def test_legacy_checkpoint_without_rng_state_remains_loadable(self):
        with tempfile.TemporaryDirectory(prefix="questforge_ckpt_legacy_") as temp_dir:
            config, model, _ = self._model_and_optimizer_with_state(torch.device("cpu"))
            path = Path(temp_dir) / "legacy.pt"
            save_checkpoint(path, model, iteration=1, config=config)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload.pop("rng_state", None)
            torch.save(payload, path)
            restored = load_checkpoint(path, map_location="cpu")
            self.assertEqual(restored.iteration, 1)
            self.assertIsNone(restored.rng_state)

    def test_current_tokenizer_version_requires_exact_official_inventory(self):
        with tempfile.TemporaryDirectory(prefix="questforge_ckpt_current_inventory_") as temp_dir:
            config, model, _ = self._model_and_optimizer_with_state(torch.device("cpu"))
            path = Path(temp_dir) / "current_inventory.pt"
            save_checkpoint(path, model, iteration=0, config=config)
            payload = torch.load(path, map_location="cpu", weights_only=True)

            valid = load_checkpoint(path, map_location="cpu")
            self.assertEqual(valid.tokenizer["version"], TOKENIZER_VERSION)
            self.assertEqual(valid.tokenizer["chars"], list(FIXED_CHARACTERS))

            mutations = {
                "altered_character": lambda state: state["chars"].__setitem__(0, "Ω"),
                "reordered_ids": lambda state: (
                    state["stoi"].__setitem__("A", 1),
                    state["stoi"].__setitem__("B", 0),
                    state["itos"].__setitem__(0, "B"),
                    state["itos"].__setitem__(1, "A"),
                ),
                "wrong_size": lambda state: (
                    state["chars"].pop(),
                    state["stoi"].pop(FIXED_CHARACTERS[-1]),
                    state["itos"].pop(len(FIXED_CHARACTERS) - 1),
                    state.__setitem__("vocab_size", len(FIXED_CHARACTERS) - 1),
                ),
            }
            for name, mutate in mutations.items():
                with self.subTest(snapshot=name):
                    broken_payload = dict(payload)
                    broken_payload["tokenizer"] = dict(payload["tokenizer"])
                    broken_payload["tokenizer"]["chars"] = list(payload["tokenizer"]["chars"])
                    broken_payload["tokenizer"]["stoi"] = dict(payload["tokenizer"]["stoi"])
                    broken_payload["tokenizer"]["itos"] = dict(payload["tokenizer"]["itos"])
                    mutate(broken_payload["tokenizer"])
                    torch.save(broken_payload, path)
                    with self.assertRaisesRegex(ValueError, "incompatível com o inventário oficial"):
                        load_checkpoint(path, map_location="cpu")
                    torch.save(payload, path)

    def test_legacy_vocabulary_is_identified_and_rejected_by_new_model(self):
        with tempfile.TemporaryDirectory(prefix="questforge_ckpt_legacy_vocab_") as temp_dir:
            legacy_chars = list(FIXED_CHARACTERS[:64])
            legacy_stoi = {char: index for index, char in enumerate(legacy_chars)}
            legacy_itos = {index: char for index, char in enumerate(legacy_chars)}
            legacy_tokenizer = {
                "chars": legacy_chars,
                "vocab_size": 64,
                "stoi": legacy_stoi,
                "itos": legacy_itos,
            }
            config = replace(self._config(torch.device("cpu")), vocab_size=64)
            legacy_model = MiniGPT(
                vocab_size=64, block_size=config.block_size,
                n_embd=config.n_embd, n_head=config.n_head,
                n_layer=config.n_layer, dropout=config.dropout,
            )
            path = Path(temp_dir) / "legacy_vocab.pt"
            save_checkpoint(
                path, legacy_model, iteration=0, config=config,
                tokenizer_state=legacy_tokenizer,
            )

            restored = load_checkpoint(path, map_location="cpu")
            self.assertEqual(restored.tokenizer["version"], LEGACY_TOKENIZER_VERSION)
            self.assertEqual(restored.config.vocab_size, 64)
            self.assertEqual(restored.model.vocab_size, 64)

            new_model = MiniGPT(
                vocab_size=DEFAULT_CONFIG.vocab_size, block_size=config.block_size,
                n_embd=config.n_embd, n_head=config.n_head,
                n_layer=config.n_layer, dropout=config.dropout,
            )
            with self.assertRaisesRegex(ValueError, "não podem ser carregados diretamente"):
                load_checkpoint(path, model=new_model, map_location="cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
