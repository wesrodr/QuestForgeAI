"""Confere presets configuráveis sem carregar checkpoints oficiais."""

import unittest

import torch

from backend.model.architecture_presets import PRESETS


class TestArchitecturePresets(unittest.TestCase):
    def test_formula_matches_real_parameter_count_and_weight_tying(self):
        for preset in PRESETS.values():
            model = preset.build()
            actual = sum(parameter.numel() for parameter in model.parameters())
            self.assertEqual(actual, preset.parameter_count_formula())
            self.assertEqual(model.lm_head.weight.data_ptr(), model.token_embedding.embedding.weight.data_ptr())
            self.assertEqual(model.vocab_size, 4096)

    def test_causal_mask_and_context_for_all_presets(self):
        for preset in PRESETS.values():
            model = preset.build().eval()
            length = min(16, preset.block_size)
            first = torch.randint(0, preset.vocab_size, (1, length))
            second = first.clone()
            second[0, length - 1] = (second[0, length - 1] + 1) % preset.vocab_size
            with torch.no_grad():
                logits_a, _ = model(first)
                logits_b, _ = model(second)
            self.assertTrue(torch.allclose(logits_a[:, :-1], logits_b[:, :-1], atol=1e-6, rtol=1e-5))
            self.assertEqual(logits_a.shape, (1, length, preset.vocab_size))


if __name__ == "__main__":
    unittest.main()
