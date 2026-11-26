import unittest

from backend.generation.validation import validate_generated_quest


VALID = """[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] A trilha oculta
[CONTEXTO] A neblina cobre a trilha antiga.
[OBJETIVO] Encontrar o marco antes do anoitecer.
[OBSTACULO] A chuva apaga as pegadas.
[RECOMPENSA] Um mapa da região.
[FIM]"""


class GeneratedQuestValidationTests(unittest.TestCase):
    def test_accepts_exact_record(self):
        result = validate_generated_quest(VALID)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["fields"]["TITULO"], "A trilha oculta")

    def test_rejects_unexpected_lines_after_fim(self):
        result = validate_generated_quest(VALID + "\n[RENSA] texto extra")
        self.assertFalse(result["valid"])
        self.assertTrue(any(error.startswith("line_count:") for error in result["errors"]))

    def test_rejects_malformed_tag_and_additional_content(self):
        malformed = VALID.replace("[FIM]", "[FIMPararco] texto\n[FIM]")
        result = validate_generated_quest(malformed)
        self.assertFalse(result["valid"])
        self.assertIn("line_count:10:expected:9", result["errors"])

    def test_rejects_empty_field(self):
        result = validate_generated_quest(VALID.replace("[OBJETIVO] Encontrar o marco antes do anoitecer.", "[OBJETIVO] "))
        self.assertFalse(result["valid"])
        self.assertIn("empty_field:OBJETIVO", result["errors"])

    def test_rejects_out_of_order_fields(self):
        lines = VALID.splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        result = validate_generated_quest("\n".join(lines))
        self.assertFalse(result["valid"])
        self.assertTrue(any(error.startswith("unexpected_line:") for error in result["errors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
