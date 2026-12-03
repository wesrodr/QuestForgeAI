import unittest

try:
    from experiments.etapa31_finetune import (
        encode_conditioned_example,
        collate_conditioned,
        validate_generated,
        planning_representation,
    )
except ModuleNotFoundError as exc:
    if exc.name != "experiments.etapa31_finetune":
        raise
    encode_conditioned_example = collate_conditioned = validate_generated = planning_representation = None
    LEGACY_IMPLEMENTATION_AVAILABLE = False
else:
    LEGACY_IMPLEMENTATION_AVAILABLE = True


def char_encode(text):
    return [ord(char) for char in text]


@unittest.skipUnless(LEGACY_IMPLEMENTATION_AVAILABLE, "Retired V4 fine-tuning implementation; historical tests remain with its documentation.")
class Stage31NeuralRealizerTests(unittest.TestCase):
    def test_loss_mask_supervises_only_target(self):
        example = encode_conditioned_example(
            "fixture", "integral", "PLAN: evento", "Resposta narrativa", char_encode, 128
        )
        _, labels = collate_conditioned([example], [0], "cpu")
        prompt_last_index = example.prompt_tokens - 1
        self.assertTrue((labels[0, :prompt_last_index] == -100).all())
        self.assertTrue((labels[0, prompt_last_index:] != -100).all())

    def test_overlong_example_is_rejected_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "nenhum token foi truncado"):
            encode_conditioned_example("fixture", "integral", "p" * 20, "t" * 20,
                                       char_encode, 16)

    def test_structurally_complete_but_causally_unrelated_mission_is_rejected(self):
        request = {"theme": "Fantasia", "mission_type": "Exploração", "difficulty": "Fácil"}
        event = "A bússola aponta para a ponte destruída no vale."
        plan = planning_representation("Fantasia", "Exploração", "Fácil", event)
        raw = """[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] O bolo lilás
[CONTEXTO] A bússola aponta para a ponte destruída no vale.
[OBJETIVO] Preparar um bolo para uma festa.
[OBSTACULO] Uma nuvem roxa muda de direção.
[RECOMPENSA] Um chapéu azul.
[FIM]"""
        result = validate_generated(raw, request, plan)
        self.assertTrue(result["valid_schema"])
        self.assertFalse(result["candidate_accepted"])
        self.assertFalse(any(result["anchor_scores"].values()))

    def test_mismatched_request_labels_are_rejected(self):
        request = {"theme": "Fantasia", "mission_type": "Exploração", "difficulty": "Fácil"}
        plan = planning_representation("Fantasia", "Exploração", "Fácil", "A bússola aponta ao norte.")
        raw = """[TEMA] Ficção científica
[DIFICULDADE] Difícil
[TIPO] Combate
[TITULO] A bússola
[CONTEXTO] A bússola aponta ao norte.
[OBJETIVO] Seguir as marcas da bússola.
[OBSTACULO] A chuva apaga as marcas.
[RECOMPENSA] Um mapa da região.
[FIM]"""
        result = validate_generated(raw, request, plan)
        self.assertTrue(result["valid_schema"])
        self.assertFalse(result["request_labels_exact"])
        self.assertFalse(result["candidate_accepted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
