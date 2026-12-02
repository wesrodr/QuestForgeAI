import unittest
from unittest.mock import patch

try:
    from experiments.etapa_15_4_sequential import load_tokenizer, make_tasks, sequential_generate
except ModuleNotFoundError as exc:
    if exc.name != "experiments.etapa_15_4_sequential":
        raise
    load_tokenizer = make_tasks = sequential_generate = None
    LEGACY_IMPLEMENTATION_AVAILABLE = False
else:
    LEGACY_IMPLEMENTATION_AVAILABLE = True


class DummyModel:
    block_size = 256


class NextTokenModel:
    block_size = 256

    def __init__(self, token_ids, vocab_size):
        import torch
        self.token_ids = token_ids
        self.vocab_size = vocab_size
        self.position = 0
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.training = True

    def parameters(self):
        return iter((self.parameter,))

    def eval(self):
        self.training = False
        return self

    def __call__(self, _context):
        import torch
        token = self.token_ids[min(self.position, len(self.token_ids) - 1)]
        self.position += 1
        logits = torch.full((1, 1, self.vocab_size), -1000.0)
        logits[0, 0, token] = 1000.0
        return logits


def sample_row():
    return {
        "id": "TRAIN-1", "family": "family-A", "split": "train",
        "fields": {
            "TEMA": "Ficção científica", "DIFICULDADE": "Média", "TIPO": "Investigação",
            "CONTEXTO": "Um sensor registra luz no módulo vazio.",
            "OBJETIVO": "Comparar os registros dos três turnos.",
            "OBSTACULO": "A câmera reinicia durante a troca de turno.",
            "RECOMPENSA": "A equipe recebe o relatório confirmado.",
            "TITULO": "Luz no módulo vazio", "FIM": "",
        },
    }


@unittest.skipUnless(LEGACY_IMPLEMENTATION_AVAILABLE, "Retired V4 sequential generation code; historical tests remain with its documentation.")
class SequentialTaskTests(unittest.TestCase):
    def test_field_tasks_condition_on_only_prior_fields(self):
        tok = load_tokenizer()
        tasks, excluded = make_tasks([sample_row()], tok)
        self.assertEqual(excluded, [])
        by_field = {task["field"]: task for task in tasks}
        objective = by_field["OBJETIVO"]
        self.assertIn("Um sensor registra luz", objective["prompt"])
        self.assertNotIn("Comparar os registros", objective["prompt"])
        self.assertNotIn("A câmera reinicia", objective["prompt"])
        self.assertEqual(objective["target"], "Comparar os registros dos três turnos.\n[OBSTACULO]")
        title = by_field["TITULO"]["prompt"]
        self.assertIn("Comparar os registros", title)
        self.assertNotIn("Luz no módulo vazio", title)
        self.assertNotIn("relatório confirmado", title)

    def test_orchestrator_generates_each_field_and_formats_only_structure(self):
        tok = load_tokenizer()
        answers = {
            "CONTEXTO": ("Sensor registra luz no módulo.", "[OBJETIVO]"),
            "OBJETIVO": ("Comparar registros entre turnos.", "[OBSTACULO]"),
            "OBSTACULO": ("A câmera reinicia ao trocar o turno.", "[RECOMPENSA]"),
            "RECOMPENSA": ("A equipe recebe registros confirmados.", "[TITULO]"),
            "TITULO": ("A luz no módulo", "[FIM]"),
        }

        def generated(_model, _tok, prompt, _limit, _temperature, _top_k):
            field = prompt.rsplit("[", 1)[1].split("]", 1)[0]
            content, marker = answers[field]
            return content, content + marker, marker, len(tok.encode(content + marker))

        request = {"theme": "Ficção científica", "type": "Investigação", "difficulty": "Média",
                   "description": "", "universe": "", "constraints": ""}
        with patch("experiments.etapa_15_4_sequential.generate_field_until_boundary", side_effect=generated):
            result = sequential_generate(DummyModel(), tok, request, seed=1)
        self.assertTrue(result["validation"]["valid"], result["validation"]["errors"])
        self.assertEqual([call["field"] for call in result["calls"]],
                         ["CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA", "TITULO"])
        self.assertEqual(result["fields"]["CONTEXTO"], "Sensor registra luz no módulo.")
        self.assertEqual(result["fields"]["OBJETIVO"], "Comparar registros entre turnos.")

    def test_sampling_stops_at_unexpected_structural_tag(self):
        import torch
        from experiments.etapa_15_4_sequential import generate_field_until_boundary

        tok = load_tokenizer()
        phrase = tok.encode("Uma luz piscou.")
        boundary = tok.encode("[RECOMPENSA]")
        model = NextTokenModel(phrase + boundary, tok.vocab_size)
        content, raw, observed, count = generate_field_until_boundary(
            model, tok, "[CONTEXTO]", len(phrase) + len(boundary) + 5, 1.0, None
        )
        self.assertFalse(model.training)
        self.assertEqual(content, "Uma luz piscou.")
        self.assertEqual(observed, "[RECOMPENSA]")
        self.assertEqual(raw, "Uma luz piscou.[RECOMPENSA]")
        self.assertEqual(count, len(phrase) + len(boundary))


if __name__ == "__main__":
    unittest.main()
