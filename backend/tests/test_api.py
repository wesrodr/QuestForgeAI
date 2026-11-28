"""Testes de integração HTTP para executar no ambiente API instalado."""

from concurrent.futures import ThreadPoolExecutor
import unittest

try:
    from fastapi.testclient import TestClient
except ImportError:
    raise unittest.SkipTest("Dependências da API são verificadas no container Docker")

from backend.api.main import app


class QuestForgeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()
        cls.planner_id = id(app.state.questforge_service.planner)

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_health_and_model_metadata(self):
        health = self.client.get("/health")
        info = self.client.get("/api/v1/model/info")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["checkpoint_carregado"])
        self.assertTrue(health.json()["base_conhecimento_carregada"])
        self.assertEqual(health.json()["dispositivo_inferencia"], "cpu")
        self.assertEqual(info.json()["parametros_neurais"], 3850)
        self.assertNotIn("checkpoints/", info.text)
        self.assertFalse(app.state.questforge_service.planner.training)

    def test_generate_free_theme_type_and_custom_description(self):
        payload = {
            "tema": "Festas em uma estação orbital",
            "tipo": "Organização de evento comunitário",
            "dificuldade": "Média",
            "descricao": "Um festival de música futurista perdeu o fornecimento de energia.",
            "universo": "Estação orbital civil",
            "seed": 420,
        }
        response = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        mission = response.json()["missoes"][0]
        self.assertEqual(mission["tema"], payload["tema"])
        self.assertEqual(mission["tipo"], payload["tipo"])
        self.assertEqual(mission["seed"], 420)
        self.assertTrue(mission["validacao"]["valid"])
        self.assertTrue(mission["contexto"])
        self.assertTrue(mission["objetivo"])
        self.assertTrue(mission["obstaculo"])
        self.assertTrue(mission["recompensa"])
        self.assertIn("á" if "á" in mission["tema"] else "é", mission["tema"] + mission["dificuldade"])

    def test_generate_multiple_and_seed_reproducibility(self):
        payload = {"tema": "Futebol", "tipo": "Investigação esportiva livre", "dificuldade": "Difícil", "seed": 100, "quantidade": 2}
        first = self.client.post("/api/v1/missions/generate", json=payload)
        second = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(first.json()["quantidade"], 2)
        self.assertEqual([m["seed"] for m in first.json()["missoes"]], [100, 101])

    def test_concurrent_requests_do_not_share_seed_state(self):
        payload = {"tema": "Terror psicológico", "tipo": "Investigação", "dificuldade": "Média", "seed": 707}

        def generate():
            response = self.client.post("/api/v1/missions/generate", json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: generate(), range(4)))
        self.assertTrue(all(result == responses[0] for result in responses[1:]))
        self.assertEqual(id(app.state.questforge_service.planner), self.planner_id)

    def test_invalid_input_and_malformed_json_are_422_without_traceback(self):
        cases = [
            {"tema": " ", "tipo": "Exploração", "dificuldade": "Média"},
            {"tema": "Fantasia", "tipo": " ", "dificuldade": "Média"},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Impossível"},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Média", "quantidade": 6},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Média", "seed": -1},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Média", "descricao": "x" * 2001},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                response = self.client.post("/api/v1/missions/generate", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertIn("errors", response.json())
                self.assertNotIn("Traceback", response.text)
        malformed = self.client.post("/api/v1/missions/generate", content="{", headers={"Content-Type": "application/json"})
        self.assertEqual(malformed.status_code, 422)
        self.assertIn("JSON malformado", malformed.text)

    def test_openapi_is_local_and_docs_ui_is_not_loaded_from_a_cdn(self):
        schema = self.client.get("/openapi.json")
        self.assertEqual(schema.status_code, 200)
        self.assertIn("/api/v1/missions/generate", schema.json()["paths"])
        self.assertEqual(self.client.get("/docs").status_code, 404)
        self.assertEqual(self.client.get("/redoc").status_code, 404)


if __name__ == "__main__":
    unittest.main()
