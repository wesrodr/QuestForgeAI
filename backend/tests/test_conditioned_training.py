import unittest
import torch

from backend.training.conditioned import (
    collate_conditioned,
    encode_conditioned_example,
    supervised_token_count,
)


def simple_encode(text):
    return [ord(char) for char in text]


class ConditionedTrainingTests(unittest.TestCase):
    def test_shift_and_answer_only_mask(self):
        item = encode_conditioned_example("a", "v", "ab", "CD", simple_encode, 16)
        x, y = collate_conditioned([item], [0], "cpu")
        self.assertEqual(x.tolist(), [[97, 98, 67]])
        self.assertEqual(y.tolist(), [[-100, 67, 68]])
        self.assertEqual(supervised_token_count([item]), 2)


    def test_padding_is_excluded_from_loss(self):
        short = encode_conditioned_example("s", "v", "a", "B", simple_encode, 16)
        long = encode_conditioned_example("l", "v", "abc", "DE", simple_encode, 16)
        x, y = collate_conditioned([short, long], [0, 1], "cpu")
        self.assertEqual(x.shape, (2, 4))
        self.assertEqual(y.shape, (2, 4))
        self.assertEqual(y[0, 2:].tolist(), [-100, -100])
        self.assertEqual(y[1].tolist(), [-100, -100, 68, 69])


    def test_over_window_is_rejected_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "excede a janela"):
            encode_conditioned_example("long", "v", "abc", "de", simple_encode, 3)


    def test_empty_prompt_or_target_rejected(self):
        with self.assertRaises(ValueError):
            encode_conditioned_example("x", "v", " ", "a", simple_encode, 8)
        with self.assertRaises(ValueError):
            encode_conditioned_example("x", "v", "a", "", simple_encode, 8)
