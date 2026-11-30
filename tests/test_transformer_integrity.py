"""Focused pre-training integrity checks for the production MiniGPT code paths."""
import math
import unittest

import torch
import torch.nn.functional as F

from backend.generation.generator import generate_text
from backend.model.minigpt import MiniGPT
from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.conditioned import encode_conditioned_example, collate_conditioned
from backend.training.run_bpe_pipeline import sample_batch


def tiny_model(*, dropout=0.0):
    return MiniGPT(vocab_size=265, block_size=96, n_embd=32, n_head=4,
                   n_layer=2, dropout=dropout, tie_embeddings=True)


class TransformerIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ByteBPETokenizer()
        cls.metrics = {}

    def test_T1_causal_perturbation(self):
        torch.manual_seed(101)
        model = tiny_model().eval()
        before = torch.tensor([[10, 11, 12, 13]])
        after = before.clone(); after[0, 3] = 14
        with torch.inference_mode():
            a, _ = model(before); b, _ = model(after)
        delta = float((a[:, :3] - b[:, :3]).abs().max())
        self.metrics["T1"] = {"max_absolute_logit_delta": delta, "tolerance": 1e-5}
        self.assertLessEqual(delta, 1e-5, f"causal leakage max_abs={delta}")

    def test_T2_xy_shift_from_conditioned_batch(self):
        ex = encode_conditioned_example("t2", "integral", "P", "ABC", lambda s: [ord(c) for c in s], 8)
        x, y = collate_conditioned([ex], [0], "cpu")
        self.metrics["T2"] = {"x": x.tolist(), "y": y.tolist(), "target_shift_exact": True}
        self.assertEqual(x.tolist(), [[ord("P"), ord("A"), ord("B")]])
        self.assertEqual(y.tolist(), [[ord("A"), ord("B"), ord("C")]])

    def test_T3_mission_loss_mask_includes_title_tag_and_fim(self):
        text = ("[TEMA] Fantasia\n[DIFICULDADE] Fácil\n[TIPO] Exploração\n"
                "[TITULO] Rota antiga\n[CONTEXTO] A ponte range.\n"
                "[OBJETIVO] Cruzar a ponte.\n[OBSTACULO] A chuva aumenta.\n"
                "[RECOMPENSA] Um mapa.\n[FIM]")
        ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.int32)
        gen = torch.Generator(device="cpu").manual_seed(7)
        _, y, _ = sample_batch([ids], 1, 512, gen, "cpu", mission=True)
        supervised = y[0][y[0] != -100].tolist()
        decoded = self.tokenizer.decode(supervised)
        self.metrics["T3"] = {"supervised_tokens": len(supervised), "decoded_prefix": decoded[:24],
                              "decoded_suffix": decoded[-24:], "starts_with_titulo": decoded.startswith("[TITULO]"),
                              "ends_with_fim": decoded.endswith("[FIM]"), "fim_id": 264}
        self.assertTrue(decoded.startswith("[TITULO]"), f"mask starts with {decoded[:30]!r}")
        self.assertTrue(decoded.endswith("[FIM]"), f"mask ends with {decoded[-30:]!r}")

    def test_T4_padding_invariance_and_batched_last_valid_logit(self):
        torch.manual_seed(104)
        model = tiny_model().eval()
        seq = torch.tensor([[15, 16, 17]])
        with torch.inference_mode():
            reference, _ = model(seq)
            pad_deltas = []
            # Current production API must accept a validity mask for both sides.
            for padded, mask, indices in (
                (torch.tensor([[15, 16, 17, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool), [0, 1, 2]),
                (torch.tensor([[0, 0, 15, 16, 17]]), torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.bool), [2, 3, 4]),
            ):
                logits, _ = model(padded, attention_mask=mask)
                delta = float((reference[0] - logits[0, indices]).abs().max())
                pad_deltas.append(delta)
                self.assertLess(delta, 1e-5)
        import backend.generation.generator as generation
        self.assertTrue(hasattr(generation, "generate_text_batch"), "production batch generator missing")
        batch_fn = generation.generate_text_batch
        prompts = ["A", "ABCD"]
        with torch.inference_mode():
            batch = batch_fn(model, self.tokenizer, prompts, 4, greedy=True)
            singles = [generate_text(model, self.tokenizer, p, 4, greedy=True) for p in prompts]
        self.assertEqual(batch, singles, "batch generation failed to select each last valid logit")
        self.metrics["T4"] = {"max_valid_logit_delta_left_right": max(pad_deltas),
                              "batch_matches_independent_greedy": batch == singles,
                              "sequences": len(prompts)}

    def test_T5_memorize_eight_examples_300_steps_and_greedy_reproduce(self):
        torch.manual_seed(105)
        tokenizer = self.tokenizer
        examples = []
        pairs = [(f"P{i}:", f"[TITULO] M{i}[FIM]") for i in range(8)]
        for i, (prompt, target) in enumerate(pairs):
            examples.append(encode_conditioned_example(str(i), "mission", prompt, target,
                                                       tokenizer.encode, 64))
        model = tiny_model(dropout=0.0).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        losses = []
        for _ in range(300):
            x, y = collate_conditioned(examples, list(range(8)), "cpu")
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1), ignore_index=-100)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        self.assertLess(losses[-1], 0.05, f"memorization loss={losses[-1]:.6f}")
        model.eval()
        for prompt, target in pairs:
            result = generate_text(model, tokenizer, prompt, 16, greedy=True, stop_marker="[FIM]")
            self.assertEqual(result[len(prompt):], target)
        self.metrics["T5"] = {"examples": 8, "steps": 300, "final_loss": losses[-1],
                              "greedy_exact_reproductions": 8, "greedy_total": 8}

    def test_T6_reference_and_generated_log_probability_are_finite(self):
        torch.manual_seed(106)
        model = tiny_model().eval()
        prompt, target = "P:", "[TITULO] A[FIM]"
        ex = encode_conditioned_example("t6", "mission", prompt, target, self.tokenizer.encode, 64)
        x, y = collate_conditioned([ex], [0], "cpu")
        with torch.inference_mode():
            logits, _ = model(x)
            per_token = F.log_softmax(logits, dim=-1).gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            valid = y != -100
            reference_lp = float(per_token[valid].sum())
            generated = generate_text(model, self.tokenizer, prompt, 16, greedy=True, stop_marker="[FIM]")
            gen_ids = self.tokenizer.encode(generated[len(prompt):])
            self.assertTrue(gen_ids)
            gen_ex = encode_conditioned_example("t6g", "mission", prompt, generated[len(prompt):], self.tokenizer.encode, 64)
            gx, gy = collate_conditioned([gen_ex], [0], "cpu")
            gl, _ = model(gx)
            glp = F.log_softmax(gl, dim=-1).gather(-1, gy.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            generated_lp = float(glp[gy != -100].sum())
        self.assertTrue(math.isfinite(reference_lp) and math.isfinite(generated_lp))
        self.metrics["T6"] = {"reference_log_probability": reference_lp,
                              "generated_log_probability": generated_lp,
                              "generated_minus_reference": generated_lp-reference_lp,
                              "reference_more_likely": reference_lp > generated_lp,
                              "both_finite": True, "generated_text": generated[len(prompt):]}

    def test_T7_optimizer_covers_and_updates_every_trainable_parameter(self):
        torch.manual_seed(107)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = V4_A.build().to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model_params = {id(p) for p in model.parameters() if p.requires_grad}
        optimizer_params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertEqual(model_params, optimizer_params)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        x = torch.tensor([[10, 11, 12, 13]], device=device)
        y = torch.tensor([[11, 12, 13, 14]], device=device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y); loss.backward()
        dead = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead, [], f"parameters without gradients: {dead}")
        optimizer.step()
        unchanged = [name for name, p in model.named_parameters()
                     if torch.equal(before[name], p.detach())]
        self.assertEqual(unchanged, [], f"parameters not updated: {unchanged}")
        # Existing production V4 training is FP32 and has no GradScaler, so no
        # scaler-skipped-step path exists in this integrity run.
        self.metrics["T7"] = {"trainable_parameters": len(model_params), "optimizer_parameters": len(optimizer_params),
                              "parameters_without_gradients": len(dead), "parameters_unchanged": len(unchanged),
                              "grad_scaler": "not_applicable_fp32_production_training", "device": str(device),
                              "architecture_parameters": sum(p.numel() for p in model.parameters())}


if __name__ == "__main__":
    unittest.main(verbosity=2)
