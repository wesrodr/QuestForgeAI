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
        self.assertEqual(QuestForgeHybrid().generate_one(req, mode="neural")["strategy"], "QuestForge neuro-simbólico")


if __name__ == "__main__":
    unittest.main()
