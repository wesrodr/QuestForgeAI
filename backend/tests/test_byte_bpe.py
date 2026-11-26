import unittest
import tempfile
from pathlib import Path

import torch

from backend.model import MiniGPT
from backend.training.byte_bpe import ByteBPETokenizer, BASE_VOCAB_SIZE, learn_merges
from backend.training.checkpoint import load_checkpoint, save_checkpoint
from backend.training.config import TrainingConfig
from backend.generation.generator import load_generator


class TestByteBPE(unittest.TestCase):
    def test_unicode_and_structural_tokens_round_trip(self):
        text = "[TEMA] Fantasia\n[TITULO] Ação, coração — 漢字 😀\n[FIM]"
        tokenizer = ByteBPETokenizer(learn_merges([(text, 1)], BASE_VOCAB_SIZE + 20))
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_deterministic_merges_and_snapshot_reconstruction(self):
        corpus = [(" missão missão manhã", 8), ("objetivo e recompensa", 2)]
        first = learn_merges(corpus, BASE_VOCAB_SIZE + 30)
        second = learn_merges(corpus, BASE_VOCAB_SIZE + 30)
        self.assertEqual(first, second)
        tokenizer = ByteBPETokenizer(first)
        rebuilt = ByteBPETokenizer.from_state(tokenizer.to_state())
        sample = "missão [OBJETIVO] localizar a fonte."
        self.assertEqual(rebuilt.encode(sample), tokenizer.encode(sample))
        self.assertEqual(rebuilt.decode(rebuilt.encode(sample)), sample)

    def test_empty_text_and_byte_fallback(self):
        tokenizer = ByteBPETokenizer()
        self.assertEqual(tokenizer.encode(""), [])
        text = "🧭̃"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.decode([0x83]), "\ufffd")

    def test_checkpoint_round_trip_and_offline_generator(self):
        tokenizer = ByteBPETokenizer(learn_merges([("[TEMA] Fantasia\n[TITULO] Lua\n[FIM]", 1)], BASE_VOCAB_SIZE + 4))
        config = TrainingConfig(batch_size=1, block_size=16, max_iters=1, eval_interval=1,
                                eval_iters=1, n_embd=16, n_head=4, n_layer=1,
                                dropout=0.0, vocab_size=tokenizer.vocab_size,
                                tie_embeddings=True, device="cpu")
        model = MiniGPT(vocab_size=config.vocab_size, block_size=config.block_size,
                        n_embd=config.n_embd, n_head=config.n_head, n_layer=config.n_layer,
                        dropout=config.dropout, tie_embeddings=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bpe.pt"
            save_checkpoint(path, model, config=config, tokenizer_state=tokenizer.to_state())
            restored = load_checkpoint(path, map_location="cpu")
            self.assertEqual(restored.tokenizer["version"], "questforge-byte-bpe-v1")
            generated_model, generated_tokenizer = load_generator(path, device="cpu")
            self.assertFalse(generated_model.training)
            self.assertEqual(generated_tokenizer.decode(generated_tokenizer.encode("Ação 😀")), "Ação 😀")


if __name__ == "__main__":
    unittest.main()
