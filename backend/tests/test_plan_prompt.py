import unittest

from backend.hybrid.plan_prompt import render_plan_prompt
from backend.v5_mission_runtime import prompt_for as prompt_for_v5


class CanonicalPlanPromptTests(unittest.TestCase):
    def setUp(self):
        self.slots = {
            "intencao": "investigar",
            "evento": "desaparecimento",
            "alvo": "nave Argos",
            "local": "porto orbital",
            "obstaculo": "sinais conflitantes",
            "risco": "perda de contato",
        }

    def test_source_metadata_does_not_change_model_prompt(self):
        fields = {"TEMA": "Ficção científica", "DIFICULDADE": "Médio", "TIPO": "Investigação"}
        first = render_plan_prompt(fields["TEMA"], fields["DIFICULDADE"], fields["TIPO"], self.slots)
        second = render_plan_prompt(fields["TEMA"], fields["DIFICULDADE"], fields["TIPO"], dict(self.slots))
        self.assertEqual(first, second)

    def test_prompt_is_compact_and_has_no_ready_mission_answer(self):
        prompt = render_plan_prompt("Fantasia", "Fácil", "Exploração", self.slots)
        self.assertIn("[PLANO]", prompt)
        self.assertIn("evento: desaparecimento", prompt)
        self.assertNotIn("[FONTE]", prompt)
        self.assertNotIn("[OBJETIVO]", prompt)

    def test_runtime_prompt_requires_complete_plan(self):
        with self.assertRaisesRegex(ValueError, "missing_plan_slot"):
            render_plan_prompt("Fantasia", "Fácil", "Exploração", {"evento": "ameaça"})

    def test_v5_prompt_uses_only_the_supplied_context_anchor(self):
        context = "Um pacote chegou à ilha das Brumas com o selo rompido."
        prompt = prompt_for_v5("Fantasia", "Investigação", "Difícil", context)
        self.assertIn(f"[CONTEXTO_IN] {context}", prompt)
        self.assertNotIn("[OBJETIVO]", prompt)
        self.assertNotIn("[OBSTACULO]", prompt)
        self.assertNotIn("[RECOMPENSA]", prompt)


if __name__ == "__main__":
    unittest.main()
