"""Testes da geração autoregressiva e do carregamento de checkpoint."""

import unittest
from pathlib import Path

import torch
from torch import nn

from backend.generation.generator import generate_text, load_generator
from backend.training.checkpoint import load_checkpoint
from backend.training.tokenizer import (
    CharacterTokenizer, FIXED_CHARACTERS, LEGACY_TOKENIZER_VERSION, TOKENIZER_VERSION,
)


class ControlledModel(nn.Module):
    """Modelo pequeno e determinístico para testar o fluxo sem pesos treinados."""

    def __init__(self, vocab_size: int, block_size: int = 4):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.context_lengths = []

    def forward(self, idx):
        self.context_lengths.append(idx.size(1))
        logits = torch.zeros(idx.size(0), idx.size(1), self.vocab_size, device=idx.device)
        logits[:, :, 1] = 100.0
        return logits, None


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer("abc ")
        self.model = ControlledModel(self.tokenizer.vocab_size)

    def test_generation_decodes_prompt_and_new_tokens(self):
        result = generate_text(self.model, self.tokenizer, "a", 3, temperature=0.8)
        self.assertEqual(result, "a" + self.tokenizer.itos[1] * 3)

    def test_respects_new_token_limit(self):
        prompt = "ab"
        result = generate_text(self.model, self.tokenizer, prompt, 2)
        self.assertEqual(len(result), len(prompt) + 2)

    def test_greedy_uses_argmax(self):
        result = generate_text(self.model, self.tokenizer, "a", 3, greedy=True)
        self.assertEqual(result, "a" + self.tokenizer.itos[1] * 3)

    def test_top_k_sampling_and_stop_marker(self):
        result = generate_text(
            self.model, self.tokenizer, "a", 10, temperature=0.7,
            top_k=1, stop_marker=self.tokenizer.itos[1],
        )
        self.assertEqual(result, "a" + self.tokenizer.itos[1])

    def test_rejects_invalid_top_k(self):
        for top_k in (0, -1, 1.5, True):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    generate_text(self.model, self.tokenizer, "a", 1, top_k=top_k)

    def test_long_prompt_is_cropped_to_block_size_for_each_prediction(self):
        generate_text(self.model, self.tokenizer, "a" * 10, 3)
        self.assertEqual(self.model.context_lengths, [4, 4, 4])

    def test_rejects_empty_context(self):
        with self.assertRaisesRegex(ValueError, "não pode estar vazio"):
            generate_text(self.model, self.tokenizer, "", 1)

    def test_rejects_invalid_temperature(self):
        for temperature in (0, -1, float("inf"), float("nan")):
            with self.subTest(temperature=temperature):
                with self.assertRaises((TypeError, ValueError)):
                    generate_text(self.model, self.tokenizer, "a", 1, temperature)

    def test_runs_on_cpu(self):
        result = generate_text(self.model.to("cpu"), self.tokenizer, "a", 1)
        self.assertEqual(len(result), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponível")
    def test_runs_on_cuda_when_available(self):
        model = ControlledModel(self.tokenizer.vocab_size).to("cuda:0")
        result = generate_text(model, self.tokenizer, "a", 1)
        self.assertEqual(len(result), 2)

    def test_loads_real_final_checkpoint_and_generates(self):
        path = Path(__file__).resolve().parents[2] / "checkpoints" / "questforge_iter_0500.pt"
        if not path.is_file():
            self.skipTest("Checkpoint final real não está presente")
        model, tokenizer = load_generator(path, device="cpu")
        self.assertFalse(model.training)
        self.assertEqual(model.vocab_size, len(tokenizer.stoi))
        self.assertEqual(tokenizer.version, LEGACY_TOKENIZER_VERSION)
        checkpoint = load_checkpoint(path, map_location="cpu")
        self.assertEqual(tokenizer.stoi, checkpoint.tokenizer["stoi"])
        self.assertEqual(tokenizer.itos, checkpoint.tokenizer["itos"])
        prompt = "A"
        generated = generate_text(model, tokenizer, prompt, max_new_tokens=4, temperature=0.8)
        self.assertTrue(generated.startswith(prompt))
        self.assertEqual(len(generated), len(prompt) + 4)

    def test_loads_new_best_checkpoint_with_official_tokenizer(self):
        path = Path(__file__).resolve().parents[2] / "checkpoints" / "questforge_best_val_iter_2500.pt"
        if not path.is_file():
            self.skipTest("Novo checkpoint melhor não está presente")
        model, tokenizer = load_generator(path, device="cpu")
        self.assertFalse(model.training)
        self.assertEqual(model.vocab_size, 157)
        self.assertEqual(tokenizer.version, TOKENIZER_VERSION)
        self.assertEqual([tokenizer.itos[i] for i in range(157)], list(FIXED_CHARACTERS))
        generated = generate_text(model, tokenizer, "[TEMA] Fantasia\n", 2, top_k=10)
        self.assertTrue(generated.startswith("[TEMA] Fantasia\n"))


if __name__ == "__main__":
    unittest.main()
