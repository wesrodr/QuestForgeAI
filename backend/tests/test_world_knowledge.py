import unittest

from backend.hybrid.context_interpreter import interpret
from backend.hybrid.world_knowledge import concepts_and_relations, load_knowledge, match_domains


class WorldKnowledgeTests(unittest.TestCase):
    def test_festas_resolves_to_event_entities_without_unknown_theme_warning(self):
        context = interpret("Festas", "Exploração")
        self.assertIn("celebration", context["domains"])
        self.assertNotIn("tema: Festas", context["unknown_terms"])
        self.assertIn("instrumento musical", context["matched_concepts"])

    def test_composed_theme_matches_multiple_profiles(self):
        ids = {domain["id"] for domain in match_domains("Festival medieval com música")}
        self.assertIn("celebration", ids)
        self.assertIn("music", ids)

    def test_knowledge_counts_and_unknown_theme_fallback(self):
        self.assertEqual(concepts_and_relations(), (412, 393))
        self.assertEqual(match_domains("um assunto que não consta na base"), [])
        self.assertEqual(load_knowledge()["schema"], "questforge-world-knowledge-v1")


if __name__ == "__main__":
    unittest.main()
