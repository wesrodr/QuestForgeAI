import unittest

from backend.neural_generate import semantic_anchor_checks


class PlanAnchorChecksTests(unittest.TestCase):
    def test_accepts_causally_related_fields(self):
        prompt = ("[PLANO] intenção: investigar | evento: desaparecimento | alvo: nave espacial | "
                  "local: estação orbital | obstáculo: sinais conflitantes | risco: perda de contato")
        fields = {
            "CONTEXTO": "A nave espacial desapareceu na estação orbital.",
            "OBJETIVO": "Localizar a nave espacial e confirmar sua posição.",
            "OBSTACULO": "Sinais conflitantes escondem a posição da nave espacial.",
            "RECOMPENSA": "Dados confirmados para retomar a rota.",
        }
        result = semantic_anchor_checks(prompt, fields)
        self.assertTrue(result["context_anchor"])
        self.assertTrue(result["objective_anchor"])
        self.assertTrue(result["obstacle_goal_link"])
        # Lexical reward overlap is diagnostic only, not a causal criterion.
        self.assertFalse(result["reward_goal_lexical_link"])

    def test_rejects_unrelated_mission_fields(self):
        prompt = ("[PLANO] intenção: investigar | evento: desaparecimento | alvo: nave espacial | "
                  "local: estação orbital | obstáculo: sinais conflitantes | risco: perda de contato")
        fields = {
            "CONTEXTO": "Uma floresta encantada abriga uma aldeia.",
            "OBJETIVO": "Proteger os moradores da floresta encantada.",
            "OBSTACULO": "Os arquivos de uma aldeia foram lacrados.",
            "RECOMPENSA": "Poção de vigor.",
        }
        result = semantic_anchor_checks(prompt, fields)
        self.assertFalse(result["context_anchor"])
        self.assertFalse(result["objective_anchor"])
        self.assertFalse(result["obstacle_goal_link"])

    def test_parses_accented_canonical_plan_labels(self):
        prompt = ("[PLANO] intenção: investigar | evento: desaparecimento | alvo: nave Argos | "
                  "local: porto orbital | obstáculo: sinais conflitantes | risco: perda de contato")
        fields = {
            "CONTEXTO": "A nave Argos desapareceu no porto orbital.",
            "OBJETIVO": "Localizar a nave Argos após o desaparecimento.",
            "OBSTACULO": "Sinais conflitantes escondem a localização da nave Argos.",
            "RECOMPENSA": "Dados confirmados para a equipe.",
        }
        result = semantic_anchor_checks(prompt, fields)
        self.assertTrue(result["context_anchor"])
        self.assertTrue(result["objective_anchor"])
        self.assertTrue(result["obstacle_goal_link"])


if __name__ == "__main__":
    unittest.main()
