"""Testes do vocabulário fixo, reversibilidade e integração do tokenizador."""

from pathlib import Path
import sys
import unittest

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.tokenizer import (
    DATASET_PATH,
    FIXED_CHARACTERS,
    TOKENIZER_VERSION,
    CharacterTokenizer,
)


class TestFixedTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()

    def test_inventory_is_explicit_unique_and_contiguous(self):
        self.assertEqual(self.tokenizer.version, TOKENIZER_VERSION)
        self.assertEqual(self.tokenizer.chars, list(FIXED_CHARACTERS))
        self.assertEqual(len(self.tokenizer.chars), len(set(self.tokenizer.chars)))
        self.assertEqual(sorted(self.tokenizer.stoi.values()), list(range(self.tokenizer.vocab_size)))
        self.assertEqual(sorted(self.tokenizer.itos), list(range(self.tokenizer.vocab_size)))
        self.assertEqual(self.tokenizer.stoi["A"], 0)
        self.assertEqual(self.tokenizer.stoi["Q"], 16)
        self.assertEqual(self.tokenizer.stoi["a"], 26)
        self.assertEqual(self.tokenizer.stoi["z"], 51)
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789":
            self.assertIn(char, self.tokenizer.stoi)
        for char in "ÀÁÂÃÄÈÉÊËÌÍÎÏĨÒÓÔÕÖÙÚÛÜŨÇàáâãäèéêëìíîïĩòóôõöùúûüũç":
            self.assertIn(char, self.tokenizer.stoi)
        self.assertIn("Q", self.tokenizer.stoi)
        self.assertIn("\n", self.tokenizer.stoi)
        self.assertIn(" ", self.tokenizer.stoi)

    def test_ids_do_not_depend_on_input_text_or_iteration_order(self):
        first = CharacterTokenizer("Q missão — 123")
        second = CharacterTokenizer("outro texto sem relação")
        self.assertEqual(first.stoi, second.stoi)
        self.assertEqual(first.stoi["Q"], second.stoi["Q"])

    def test_every_supported_character_round_trips(self):
        text = "".join(FIXED_CHARACTERS)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_unknown_character_error_includes_character_and_codepoint(self):
        with self.assertRaisesRegex(KeyError, "U\\+1F9ED"):
            self.tokenizer.encode("🧭")

    def test_combining_sequence_is_not_silently_normalized(self):
        with self.assertRaisesRegex(KeyError, "U\\+0301"):
            self.tokenizer.encode("a\u0301")

    @unittest.skipUnless(DATASET_PATH.is_file() and (DATASET_PATH.parent / "expansao" / "lote_002.txt").is_file(),
                         "Datasets V4 estão no backup verificado e fora do repositório ativo.")
    def test_main_dataset_and_lot_002_round_trip(self):
        files = [DATASET_PATH, DATASET_PATH.parent / "expansao" / "lote_002.txt"]
        for path in files:
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_model_dimensions_follow_default_tokenizer(self):
        model = MiniGPT()
        self.assertEqual(model.vocab_size, self.tokenizer.vocab_size)
        self.assertEqual(model.token_embedding.embedding.num_embeddings, self.tokenizer.vocab_size)
        self.assertEqual(model.lm_head.out_features, self.tokenizer.vocab_size)
        for device in (torch.device("cpu"), *(
            [torch.device("cuda:0")] if torch.cuda.is_available() else []
        )):
            with self.subTest(device=device.type):
                model = MiniGPT(n_embd=32, n_head=4, n_layer=1, dropout=0).to(device)
                ids = torch.tensor([[self.tokenizer.stoi["Q"], self.tokenizer.stoi["á"]]], device=device)
                logits, _ = model(ids)
                self.assertEqual(logits.shape, (1, 2, self.tokenizer.vocab_size))


if __name__ == "__main__":
    unittest.main(verbosity=2)
