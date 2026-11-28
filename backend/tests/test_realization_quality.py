import unittest

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid


class RealizationQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = QuestForgeHybrid()

    def test_known_theme_has_concrete_target_and_clean_phrasing(self):
        result = self.engine.generate_one(
            MissionRequest("Festas", "Exploração", "Média", seed=99100)
        )
        self.assertTrue(result["validation"]["valid"])
        self.assertTrue(result["causal_validation"]["valid"])
        self.assertIn("[FIM]", result["text"])
        self.assertNotIn("No universo de", result["text"])
        self.assertNotIn("responder a o", result["text"])
        self.assertNotIn("Após confirmar que", result["text"])
        self.assertNotIn("Isso dificulta a ação sobre", result["text"])
        self.assertNotIn("o alvo", result["text"])
        self.assertTrue(any(c in result["text"] for c in "ãçéó"))
        self.assertTrue(result["plan"]["target"])
        self.assertNotRegex(result["plan"]["target"], r"(?i)(falhou|desapareceu|não chegou|sumiu)")

    def test_unknown_description_supplies_the_target_anchor(self):
        result = self.engine.generate_one(
            MissionRequest(
                "Meu cosmos customizado",
                "Exploração",
                "Média",
                "Uma colônia orbital perdeu o módulo de água.",
                seed=99175,
            )
        )
        self.assertIn("módulo de água", result["plan"]["target"])
        self.assertIn("módulo de água", result["fields"]["OBJETIVO"])
        self.assertIn("colônia orbital", result["fields"]["CONTEXTO"])
        self.assertTrue(result["validation"]["valid"])

    def test_different_seeds_can_produce_different_missions(self):
        results = [
            self.engine.generate_one(
                MissionRequest("Música", "Resgate", "Difícil", seed=1200 + seed)
            )
            for seed in range(8)
        ]
        self.assertGreater(len({x["plan"]["target"] for x in results}), 1)
        self.assertGreater(len({x["fields"]["TITULO"] for x in results}), 1)
        self.assertGreater(len({x["text"] for x in results}), 1)

    def test_transport_target_is_not_a_full_destination_clause(self):
        result = self.engine.generate_one(
            MissionRequest("Música", "Resgate", "Média", seed=99150)
        )
        if result["plan"]["intent"] == "transportar":
            self.assertNotIn(" até a equipe", result["plan"]["target"])
            self.assertNotIn("ao destino seguro indicado", result["fields"]["OBJETIVO"])
            self.assertIn("à equipe responsável", result["fields"]["OBJETIVO"])

    def test_common_protection_and_repair_types_keep_compatible_intents(self):
        from backend.hybrid.neural_model import allowed_intents_for_type

        self.assertEqual(allowed_intents_for_type("Proteção"), ["proteger", "impedir"])
        self.assertEqual(allowed_intents_for_type("Reparo"), ["reparar"])


if __name__ == "__main__":
    unittest.main()
