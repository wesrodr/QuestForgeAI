"""Testes de integração HTTP para executar no ambiente API instalado."""

from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import patch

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
        self.assertEqual(info.json()["motor_padrao"], "neuro-simbólico oficial")
        self.assertEqual(info.json()["origem_do_texto"], "realizador simbólico; o planejador neural seleciona a intenção")
        self.assertIn("experimental", info.json()["transformer_v4a_status"])
        self.assertFalse(info.json()["transformer_v4a_experimental_disponivel"])
        self.assertTrue(info.json()["transformer_v5_experimental_disponivel"])
        self.assertEqual(info.json()["transformer_v5_checkpoint"], "checkpoint_best.pt")
        self.assertEqual(info.json()["transformer_v5_arquitetura"], "MiniGPT V5 decoder-only")
        self.assertEqual(info.json()["transformer_v5_parametros"], 6_975_488)
        self.assertEqual(len(info.json()["transformer_v5_checkpoint_sha256"]), 64)
        self.assertIn("experimental", info.json()["transformer_v5_rotulo"])
        self.assertNotIn("checkpoints/", info.text)
        random_frames = info.json()["quadros_aleatorios_por_tema"]
        self.assertIn("Fantasia", random_frames)
        self.assertTrue(random_frames["Fantasia"])
        self.assertTrue(random_frames["Fantasia"][0]["evento"])
        self.assertTrue(random_frames["Fantasia"][0]["conflito"])
        self.assertFalse(app.state.questforge_service.planner.training)

    def test_generate_official_domain_type_and_predefined_context(self):
        payload = {
            "tema": "Ficção científica",
            "tipo": "Investigação",
            "dificuldade": "Médio",
            "contexto_id": "anomalia-cosmica",
            "seed": 420,
        }
        response = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        mission = response.json()["missoes"][0]
        self.assertEqual(mission["tema"], payload["tema"])
        self.assertEqual(mission["tipo"], payload["tipo"])
        self.assertEqual(mission["seed"], 420)
        self.assertEqual(mission["metadados"]["motor"], "neuro-simbólico oficial")
        self.assertEqual(mission["metadados"]["origem_geracao"], "planejador neural v2 + realização textual simbólica")
        self.assertFalse(mission["metadados"]["modo_experimental"])
        self.assertEqual(mission["metadados"]["status_geracao"], "aceita_validadores")
        self.assertEqual(mission["contexto_id"], "anomalia-cosmica")
        self.assertTrue(mission["validacao"]["valid"])
        self.assertTrue(mission["contexto"])
        self.assertTrue(mission["objetivo"])
        self.assertTrue(mission["obstaculo"])
        self.assertTrue(mission["recompensa"])
        self.assertIn("á" if "á" in mission["tema"] else "é", mission["tema"] + mission["dificuldade"])

    def test_generate_multiple_and_seed_reproducibility(self):
        payload = {"tema": "Fantasia", "tipo": "Investigação", "dificuldade": "Difícil", "seed": 100, "quantidade": 2}
        first = self.client.post("/api/v1/missions/generate", json=payload)
        second = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(first.json()["quantidade"], 2)
        self.assertEqual([m["seed"] for m in first.json()["missoes"]], [100, 101])

    def test_transformer_experimental_is_explicit_and_has_no_silent_fallback(self):
        payload = {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio", "seed": 901}
        response = self.client.post("/api/v1/missions/generate/transformer-experimental", json=payload)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["status"], "transformer_experimental_indisponivel")
        official = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(official.status_code, 200, official.text)
        self.assertEqual(official.json()["missoes"][0]["seed"], 901)

    def test_transformer_experimental_rejects_batches(self):
        payload = {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio", "quantidade": 2}
        response = self.client.post("/api/v1/missions/generate/transformer-experimental", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_backend_retries_a_duplicate_using_the_same_context_and_new_seed(self):
        payload = {
            "tema": "Fantasia", "tipo": "Explora\u00e7\u00e3o", "dificuldade": "M\u00e9dio",
            "contexto_id": "floresta-criaturas", "seed": 0,
        }
        first_response = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(first_response.status_code, 200, first_response.text)
        first = first_response.json()["missoes"][0]
        keys = ("tema", "dificuldade", "tipo", "titulo", "contexto", "objetivo", "obstaculo", "recompensa")
        signature = json.dumps([first[key].strip() for key in keys], ensure_ascii=False, separators=(",", ":"))

        repeated_request = self.client.post(
            "/api/v1/missions/generate", json={**payload, "evitar_assinatura": signature},
        )
        self.assertEqual(repeated_request.status_code, 200, repeated_request.text)
        second = repeated_request.json()["missoes"][0]
        second_signature = json.dumps([second[key].strip() for key in keys], ensure_ascii=False, separators=(",", ":"))
        self.assertNotEqual(second_signature, signature)
        self.assertNotEqual(second["seed"], first["seed"])

    def test_backend_rejects_any_recent_signature_from_the_client_history(self):
        payload = {
            "tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio",
            "contexto_id": "floresta-criaturas", "seed": 0,
        }
        first = self.client.post("/api/v1/missions/generate", json=payload).json()["missoes"][0]
        keys = ("tema", "dificuldade", "tipo", "titulo", "contexto", "objetivo", "obstaculo", "recompensa")
        signature = json.dumps([first[key].strip() for key in keys], ensure_ascii=False, separators=(",", ":"))
        response = self.client.post(
            "/api/v1/missions/generate",
            json={**payload, "evitar_assinaturas": [signature]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        second = response.json()["missoes"][0]
        second_signature = json.dumps([second[key].strip() for key in keys], ensure_ascii=False, separators=(",", ":"))
        self.assertNotEqual(second_signature, signature)

    def test_batch_generation_returns_distinct_missions(self):
        payload = {
            "tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio",
            "contexto_id": "floresta-criaturas", "seed": 27010, "quantidade": 5,
        }
        response = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        missions = response.json()["missoes"]
        signatures = {
            json.dumps([mission[key].strip() for key in ("tema", "dificuldade", "tipo", "titulo", "contexto", "objetivo", "obstaculo", "recompensa")], ensure_ascii=False, separators=(",", ":"))
            for mission in missions
        }
        self.assertEqual(len(signatures), len(missions))

    def test_backend_avoids_repeating_the_previous_intent_for_random_seed(self):
        payload = {
            "tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio",
            "contexto_id": "floresta-criaturas", "seed": 0,
        }
        first_response = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(first_response.status_code, 200, first_response.text)
        first = first_response.json()["missoes"][0]
        previous_intent = first["metadados"]["intencao"]

        next_response = self.client.post(
            "/api/v1/missions/generate", json={**payload, "evitar_intencao": previous_intent},
        )
        self.assertEqual(next_response.status_code, 200, next_response.text)
        second = next_response.json()["missoes"][0]
        self.assertNotEqual(second["metadados"]["intencao"], previous_intent)
        self.assertNotEqual(second["seed"], first["seed"])

    def test_backend_allows_single_intent_type_even_when_evitar_intencao_matches(self):
        payload = {
            "tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio",
            "contexto_id": "floresta-criaturas", "seed": 0,
        }
        first_response = self.client.post("/api/v1/missions/generate", json=payload)
        self.assertEqual(first_response.status_code, 200, first_response.text)
        only_intent = first_response.json()["missoes"][0]["metadados"]["intencao"]

        with patch("backend.api.service.allowed_intents_for_type", return_value=[only_intent]):
            next_response = self.client.post(
                "/api/v1/missions/generate", json={**payload, "evitar_intencao": only_intent},
            )
        self.assertEqual(next_response.status_code, 200, next_response.text)
        self.assertEqual(next_response.json()["missoes"][0]["metadados"]["intencao"], only_intent)

    def test_backend_avoids_repeating_intent_across_all_official_themes_and_types(self):
        themes = ("Fantasia", "Medieval", "Ficção científica", "Futurista")
        types = ("Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social")
        for theme in themes:
            for mission_type in types:
                with self.subTest(tema=theme, tipo=mission_type):
                    payload = {"tema": theme, "tipo": mission_type, "dificuldade": "Médio", "seed": 42}
                    first = self.client.post("/api/v1/missions/generate", json=payload).json()["missoes"][0]
                    previous_intent = first["metadados"]["intencao"]
                    second_resp = self.client.post(
                        "/api/v1/missions/generate",
                        json={**payload, "evitar_intencao": previous_intent},
                    )
                    self.assertEqual(second_resp.status_code, 200, second_resp.text)
                    second = second_resp.json()["missoes"][0]
                    self.assertNotEqual(second["metadados"]["intencao"], previous_intent)
                    self.assertTrue(second["validacao"]["valid"])

    def test_concurrent_requests_do_not_share_seed_state(self):
        payload = {"tema": "Medieval", "tipo": "Investigação", "dificuldade": "Médio", "seed": 707}

        def generate():
            response = self.client.post("/api/v1/missions/generate", json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: generate(), range(4)))
        self.assertTrue(all(result == responses[0] for result in responses[1:]))
        self.assertEqual(id(app.state.questforge_service.planner), self.planner_id)

    def test_rejects_out_of_scope_and_mismatched_domain_requests(self):
        base = {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio"}
        for override, expected in (
            ({"tema": "Festas"}, "Tema"),
            ({"tipo": "Sabotagem"}, "Tipo de missão"),
            ({"dificuldade": "Impossível"}, "Dificuldade"),
            ({"contexto_id": "ia-descontrolada"}, "compatível"),
            ({"contexto_id": "contexto-inventado"}, "inexistente"),
            ({"descricao": "texto antigo"}, "Campo não reconhecido"),
            ({"universo": "texto antigo"}, "Campo não reconhecido"),
            ({"restricoes": "texto antigo"}, "Campo não reconhecido"),
        ):
            response = self.client.post("/api/v1/missions/generate", json={**base, **override})
            self.assertEqual(response.status_code, 422, response.text)
            self.assertIn(expected.casefold(), response.text.casefold())

    def test_model_info_lists_official_scope_and_frontend_is_served_locally(self):
        info = self.client.get("/api/v1/model/info").json()
        self.assertEqual(info["temas_oficiais"], ["Fantasia", "Medieval", "Ficção científica", "Futurista"])
        self.assertEqual(info["dificuldades_oficiais"], ["Fácil", "Médio", "Difícil"])
        self.assertEqual({key: len(value) for key, value in info["contextos_por_tema"].items()}, {
            "Fantasia": 8, "Medieval": 8, "Ficção científica": 8, "Futurista": 8,
        })
        contexts = self.client.get("/api/v1/model/contexts")
        self.assertEqual(contexts.status_code, 200)
        self.assertEqual(contexts.json()["contextos_por_tema"], info["contextos_por_tema"])
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("Inteligência Artificial Generativa Neuro-Simbólica", root.text)
        self.assertIn('name="contexto_id"', root.text)
        self.assertIn('name="contexto_id" disabled', root.text)
        self.assertNotIn('name="descricao"', root.text)
        self.assertNotIn('name="universo"', root.text)
        self.assertNotIn('name="restricoes"', root.text)
        app_js = self.client.get("/assets/app.js")
        self.assertEqual(app_js.status_code, 200)
        self.assertIn("Contexto automático:", app_js.text)
        self.assertIn("narrativa não validada", app_js.text)

    def test_invalid_input_and_malformed_json_are_422_without_traceback(self):
        cases = [
            {"tema": " ", "tipo": "Exploração", "dificuldade": "Média"},
            {"tema": "Fantasia", "tipo": " ", "dificuldade": "Média"},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Impossível"},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Média", "quantidade": 6},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Média", "seed": -1},
            {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Média", "descricao": "texto livre removido"},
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
