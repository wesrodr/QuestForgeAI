import unittest

from backend.hybrid.world_knowledge import match_domains
from backend.product_scope import DIFFICULTIES, MISSION_TYPES, THEMES, select_official, validate_universe_domain


class ProductScopeTests(unittest.TestCase):
    def test_official_combinations_count_and_canonical_aliases(self):
        self.assertEqual(len(THEMES) * len(MISSION_TYPES) * len(DIFFICULTIES), 60)
        self.assertEqual(select_official("ficcao cientifica", THEMES, "Tema"), "Ficção científica")
        self.assertEqual(select_official("Média", DIFFICULTIES, "Dificuldade"), "Médio")
        with self.assertRaisesRegex(ValueError, "fora do domínio oficial"):
            select_official("Festas", THEMES, "Tema")
        with self.assertRaisesRegex(ValueError, "fora do domínio oficial"):
            select_official("Resgate", MISSION_TYPES, "Tipo de missão")

    def test_four_official_domains_resolve_to_distinct_profiles(self):
        expected = {
            "Fantasia": "quest_fantasy",
            "Medieval": "quest_medieval",
            "Ficção científica": "quest_science_fiction",
            "Futurista": "quest_futurist",
        }
        actual = {theme: match_domains(theme)[0]["id"] for theme in expected}
        self.assertEqual(actual, expected)
        self.assertEqual(len(set(actual.values())), 4)

    def test_rejects_universe_that_explicitly_belongs_to_another_official_theme(self):
        with self.assertRaisesRegex(ValueError, "outro domínio temático"):
            validate_universe_domain("Fantasia", "Uma megacidade cyberpunk")
        with self.assertRaisesRegex(ValueError, "outro domínio temático"):
            validate_universe_domain("Ficção científica", "Um reino medieval")
        validate_universe_domain("Ficção científica", "Lua oceânica sob uma crosta de gelo")


if __name__ == "__main__":
    unittest.main()
