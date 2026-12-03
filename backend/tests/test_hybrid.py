import json
import tempfile
import unittest
from pathlib import Path

import torch

from backend.generation.validation import validate_generated_quest
from backend.hybrid.context_interpreter import interpret
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.knowledge_base import INTENTS, RELATIONS, export_knowledge
from backend.hybrid.neural_model import NarrativePlanner, _features, load_planner, train_planner
from backend.hybrid.validation import validate_mission


class HybridTests(unittest.TestCase):
    def test_flexible_theme_type_and_hybrid_universe_are_preserved(self):
        model = QuestForgeHybrid()
        request = MissionRequest("Cidade medieval com tecnologia alienígena", "Resgate e sabotagem", "Difícil", "Um hospital abandonado onde os relógios param à meia-noite.", seed=7)
        result = model.generate_one(request)
        self.assertTrue(result["validation"]["valid"])
        self.assertEqual(result["fields"]["TEMA"], request.theme)
        self.assertEqual(result["fields"]["TIPO"], request.mission_type)
        self.assertIn("hospital abandonado", result["fields"]["CONTEXTO"])
        self.assertIn(result["plan"]["intent"], {"localizar", "recuperar", "transportar", "impedir", "reparar"})
        self.assertIsNotNone(result["plan"]["secondary_intent"])

    def test_unknown_universe_is_not_claimed_as_understood(self):
        context = interpret("Zorvax-9", "cerimônia quântica")
        self.assertEqual(context["understanding"], "insufficient_context")
        self.assertIn("tema: Zorvax-9", context["unknown_terms"])
        self.assertIn("tipo: cerimônia quântica", context["unknown_terms"])

    def test_invalid_difficulty_is_reported_instead_of_silently_downgraded(self):
        with self.assertRaisesRegex(ValueError, "Dificuldade"):
            QuestForgeHybrid().generate_one(MissionRequest("Fantasia", "Resgate", "Extrema", seed=1))

    def test_training_features_exclude_target_and_obstacle_to_prevent_leakage(self):
        base = {"TEMA": "Fantasia", "TIPO": "Investigação", "DIFICULDADE": "Fácil", "CONTEXTO": "Uma transmissão interrompe o sistema tecnológico.", "OBJETIVO": "Investigar a causa.", "OBSTACULO": "O acesso está bloqueado."}
        changed_target = {**base, "OBJETIVO": "Transportar o grupo até o destino.", "OBSTACULO": "Uma tempestade se aproxima."}
        self.assertTrue(torch.equal(_features(base), _features(changed_target)))

    def test_known_categories_are_not_required(self):
        result = QuestForgeHybrid().generate_one(MissionRequest("Terror psicológico", "Escolta", seed=13))
        self.assertTrue(validate_generated_quest(result["text"])["valid"])
        self.assertEqual(result["fields"]["TIPO"], "Escolta")

    def test_compound_mission_type_composes_two_objectives(self):
        result = QuestForgeHybrid().generate_one(MissionRequest("Colônia espacial assombrada", "Investigação e resgate", "Difícil", "Uma transmissão desconhecida interrompe o abastecimento.", seed=9))
        plan = result["plan"]
        self.assertIsNotNone(plan["secondary_intent"])
        self.assertNotEqual(plan["intent"], plan["secondary_intent"])
        self.assertIn("; depois,", result["fields"]["OBJETIVO"])
        self.assertTrue(result["validation"]["valid"])

    def test_neural_inference_reproducible_by_seed(self):
        engine = QuestForgeHybrid()
        req = MissionRequest("Cyberpunk", "Investigação", "Difícil", seed=52)
        self.assertEqual(engine.generate_one(req)["text"], engine.generate_one(req)["text"])

    def test_json_knowledge_base_has_relations_and_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.json"
            export_knowledge(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(payload["origin"])
        self.assertGreaterEqual(len(payload["concepts"]), 10)
        self.assertGreaterEqual(len(payload["relations"]), 5)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[2] / "dataset/quests.txt").is_file()
        and (Path(__file__).resolve().parents[2] / "dataset/splits_manifest.json").is_file(),
        "Legacy planner training corpus is archived and is not part of the V5 runtime.",
    )
    def test_new_training_uses_only_manifest_train_and_validation_and_checkpoint_roundtrip(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "planner.pt"
            metrics_path = Path(tmp) / "metrics.json"
            metrics = train_planner(root / "dataset/quests.txt", root / "dataset/splits_manifest.json", ckpt, metrics_path, epochs=2)
            model = load_planner(ckpt)
            self.assertEqual(metrics["train_count"], 400)
            self.assertEqual(metrics["validation_count"], 50)
            self.assertEqual(metrics["parameters"], sum(p.numel() for p in model.parameters()))
            self.assertFalse(model.training)
            self.assertTrue(metrics_path.exists())

    def test_preserves_existing_generation_validator_and_neural_mode(self):
        quest = """[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] Rastro
[CONTEXTO] A rota foi bloqueada.
[OBJETIVO] Mapear a rota.
[OBSTACULO] A ponte está fechada.
[RECOMPENSA] Um mapa.
[FIM]"""
        self.assertTrue(validate_generated_quest(quest)["valid"])
        req = MissionRequest("Faroeste com máquinas a vapor", "Sabotagem", seed=1)
        self.assertEqual(QuestForgeHybrid().generate_one(req, mode="neural")["strategy"], "QuestForgeAI v24 neuro-simbólico")

    def test_custom_description_is_parsed_into_causal_facts_with_accents(self):
        from backend.hybrid.semantic_planner import extract_description_facts
        facts = extract_description_facts("Os m\u00e1gicos s\u00e3o bravos")
        self.assertEqual(facts["event_kind"], "state")
        self.assertEqual(facts["subject"], "Os m\u00e1gicos")
        self.assertEqual(facts["state"], "bravos")
        self.assertNotEqual(facts["object"], facts["raw"])
        result = QuestForgeHybrid().generate_one(MissionRequest(
            "Fantasia", "Diplomacia e intriga social", "M\u00e9dio",
            description="Os m\u00e1gicos s\u00e3o bravos", seed=1938090099059097787), mode="neural")
        self.assertTrue(result["validation"]["valid"])
        self.assertIn("Os m\u00e1gicos s\u00e3o bravos", result["fields"]["CONTEXTO"])
        self.assertNotIn("Os m\u00e1gicos s\u00e3o bravos", result["plan"]["target"])
        self.assertNotIn("plano de resposta para", result["text"].casefold())

    def test_description_integration_across_themes_and_mission_types(self):
        cases = (
            ("Fantasia", "Combate", "Um drag\u00e3o destruiu uma aldeia."),
            ("Fantasia", "Investiga\u00e7\u00e3o", "O medalh\u00e3o da rainha apareceu rachado."),
            ("Fantasia", "Explora\u00e7\u00e3o", "Um portal surgiu atr\u00e1s da cachoeira."),
            ("Fantasia", "Sobreviv\u00eancia", "A geada m\u00e1gica cobriu a trilha."),
            ("Medieval", "Diplomacia", "Dois cavaleiros disputam o trono."),
            ("Medieval", "Combate", "Salteadores bloquearam a estrada."),
            ("Medieval", "Investiga\u00e7\u00e3o", "O rei desapareceu misteriosamente."),
            ("Medieval", "Explora\u00e7\u00e3o", "Um mapa antigo revelou uma passagem."),
            ("Medieval", "Sobreviv\u00eancia", "A enchente isolou a aldeia."),
            ("Fic\u00e7\u00e3o cient\u00edfica", "Explora\u00e7\u00e3o", "Uma nave perdeu contato com a Terra."),
            ("Fic\u00e7\u00e3o cient\u00edfica", "Investiga\u00e7\u00e3o", "Uma criatura desconhecida foi encontrada em Marte."),
            ("Fic\u00e7\u00e3o cient\u00edfica", "Combate", "Uma sonda alien\u00edgena atacou o habitat orbital."),
            ("Fic\u00e7\u00e3o cient\u00edfica", "Sobreviv\u00eancia", "O sistema de oxig\u00eanio falhou na esta\u00e7\u00e3o."),
            ("Fic\u00e7\u00e3o cient\u00edfica", "Diplomacia", "Duas col\u00f4nias disputam uma fonte de \u00e1gua."),
            ("Futurista", "Combate", "Os rob\u00f4s se rebelaram contra seus criadores."),
            ("Futurista", "Sobreviv\u00eancia", "Uma intelig\u00eancia artificial controla a cidade."),
            ("Futurista", "Investiga\u00e7\u00e3o", "O c\u00f3digo de acesso foi alterado no servidor."),
            ("Futurista", "Explora\u00e7\u00e3o", "Um drone mapeou um distrito abandonado."),
            ("Futurista", "Diplomacia", "Duas empresas disputam direitos sobre dados."),
            ("Universo submarino", "Resgate", "Uma corrente isolou os mergulhadores numa caverna."),
        )
        for index, (theme, mission_type, description) in enumerate(cases):
            with self.subTest(theme=theme, mission_type=mission_type):
                result = QuestForgeHybrid().generate_one(MissionRequest(
                    theme, mission_type, "M\u00e9dio", description=description, seed=1938090099059097787 + index), mode="neural")
                self.assertTrue(result["validation"]["valid"])
                self.assertTrue(result["causal_validation"]["valid"])
                self.assertIn(description.rstrip(" ."), result["fields"]["CONTEXTO"])
                self.assertNotIn(description.rstrip(" ."), result["plan"]["target"])

    def test_description_free_generation_remains_supported(self):
        result = QuestForgeHybrid().generate_one(MissionRequest("Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio", seed=1938090099059097787), mode="neural")
        self.assertTrue(result["validation"]["valid"])
        self.assertFalse(result["context"]["event_facts"].get("raw"))


if __name__ == "__main__":
    unittest.main()
