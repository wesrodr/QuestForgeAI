import unittest

try:
    from experiments.etapa30_neural_realizer import quality_gate, sample
except ModuleNotFoundError as exc:
    if exc.name != "experiments.etapa30_neural_realizer":
        raise
    quality_gate = sample = None
    LEGACY_IMPLEMENTATION_AVAILABLE = False
else:
    LEGACY_IMPLEMENTATION_AVAILABLE = True


class _TinyModel:
    block_size = 512


@unittest.skipUnless(LEGACY_IMPLEMENTATION_AVAILABLE, "Retired V4 realization implementation; historical tests remain with its documentation.")
class NeuralRealizerEtapa30Tests(unittest.TestCase):
  def test_rejects_prompt_that_exceeds_original_context_without_truncating(self):
    class _Tokenizer:
        def encode(self, text):
            return list(range(513))

    raw, stats = sample(_TinyModel(), _Tokenizer(), "x", 17)
    self.assertEqual(raw, "")
    self.assertEqual(stats["error"], "prompt_exceeds_512")
    self.assertEqual(stats["prompt_tokens"], 513)


  def test_gate_rejects_wrong_parameters_and_missing_planned_target(self):
    fields = {"TEMA": "Fantasia", "DIFICULDADE": "Fácil", "TIPO": "Exploração",
        "TITULO": "Uma missão", "CONTEXTO": "Um sinal surgiu no vale.",
        "OBJETIVO": "Registrar uma pista.", "OBSTACULO": "A rota foi bloqueada.",
        "RECOMPENSA": "A equipe recebe o registro."}
    errors = quality_gate(fields, {"theme": "Fantasia", "type": "Exploração", "difficulty": "Fácil"},
        {"target": "antena orbital"})
    self.assertIn("planned_target_absent", errors)
    fields["TIPO"] = "Combate"
    self.assertIn("tipo_mismatch", quality_gate(fields,
        {"theme": "Fantasia", "type": "Exploração", "difficulty": "Fácil"}, {"target": "pista"}))


  def test_gate_rejects_replacement_characters_and_repetition(self):
    fields = {"TEMA": "Fantasia", "DIFICULDADE": "Fácil", "TIPO": "Exploração",
        "TITULO": "AAAAA", "CONTEXTO": "texto de teste \ufffd", "OBJETIVO": "alvo alvo alvo",
        "OBSTACULO": "texto", "RECOMPENSA": "texto"}
    errors = quality_gate(fields, {"theme": "Fantasia", "type": "Exploração", "difficulty": "Fácil"},
        {"target": "x�"})
    self.assertIn("invalid_utf8_replacement", errors)
    self.assertIn("repeated_character_run", errors)
    self.assertIn("repeated_word", errors)


if __name__ == "__main__":
    unittest.main()

