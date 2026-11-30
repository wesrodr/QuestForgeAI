"""Integração dos contextos temáticos sem updates neurais nem dependências externas."""

import unittest

from backend.api.settings import DEFAULT_CHECKPOINT
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME, CONTEXT_BY_ID, context_for
from backend.product_scope import DIFFICULTIES, MISSION_TYPES, THEMES


class PredefinedContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = QuestForgeHybrid(load_planner(DEFAULT_CHECKPOINT))

    def test_source_contains_32_unique_context_ids_eight_per_theme(self):
        self.assertEqual(set(CONTEXTS_BY_THEME), set(THEMES))
        self.assertEqual(sum(len(items) for items in CONTEXTS_BY_THEME.values()), 32)
        self.assertEqual(len(CONTEXT_BY_ID), 32)
        self.assertTrue(all(len(items) == 8 for items in CONTEXTS_BY_THEME.values()))
        self.assertTrue(all(item["compatible_intentions"] for entries in CONTEXTS_BY_THEME.values() for item in entries))

    def test_rejects_context_ids_unknown_or_incompatible_with_theme(self):
        with self.assertRaisesRegex(ValueError, "não existe ou não é compatível"):
            context_for("Fantasia", "ia-descontrolada")
        with self.assertRaisesRegex(ValueError, "não existe ou não é compatível"):
            context_for("Fantasia", "unknown-context")

    def test_160_integrated_generations_cover_every_context_and_mission_type(self):
        generated = 0
        for theme_index, theme in enumerate(THEMES):
            for context_index, context in enumerate(CONTEXTS_BY_THEME[theme]):
                for type_index, mission_type in enumerate(MISSION_TYPES):
                    difficulty = DIFFICULTIES[(context_index + type_index + theme_index) % len(DIFFICULTIES)]
                    seed = 310000 + generated * 31
                    result = self.engine.generate_one(MissionRequest(
                        theme, mission_type, difficulty, seed=seed, context_id=context["id"],
                    ))
                    self.assertEqual(result["context"]["predefined_context_id"], context["id"])
                    self.assertEqual(result["context_id"], context["id"])
                    self.assertEqual(result["fields"]["TIPO"], mission_type)
                    self.assertTrue(all(result["fields"].get(field) for field in (
                        "TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA",
                    )))
                    self.assertTrue(result["validation"]["valid"])
                    self.assertTrue(result["causal_validation"]["valid"])
                    self.assertTrue(result["semantic_validation"]["valid"])
                    generated += 1
        self.assertEqual(generated, 160)

    def test_60_basic_theme_type_difficulty_combinations_keep_random_context_path(self):
        generated = 0
        for theme in THEMES:
            for mission_type in MISSION_TYPES:
                for difficulty in DIFFICULTIES:
                    result = self.engine.generate_one(MissionRequest(
                        theme, mission_type, difficulty, seed=510000 + generated * 13,
                    ))
                    self.assertIsNone(result["context_id"])
                    self.assertTrue(result["validation"]["valid"])
                    self.assertTrue(result["causal_validation"]["valid"])
                    self.assertTrue(result["semantic_validation"]["valid"])
                    generated += 1
        self.assertEqual(generated, 60)


if __name__ == "__main__":
    unittest.main()
