"""Serviço que carrega uma vez e reutiliza o gerador híbrido autoral."""

from __future__ import annotations

import json
import logging
import random
import secrets
from pathlib import Path
from threading import RLock

import torch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import allowed_intents_for_type, load_planner
from backend.hybrid.world_knowledge import concepts_and_relations, load_knowledge
from backend.hybrid.predefined_contexts import public_contexts
from backend.product_scope import THEME_DOMAIN_IDS

from .schemas import MAX_SEED, MissionGenerateRequest

logger = logging.getLogger(__name__)
GENERATOR_VERSION = "24.3"
STRATEGY = "planejador neural v2 + base temática composicional + plano causal + realização textual simbólica"


class ServiceUnavailableError(RuntimeError):
    pass


class GeneratedMissionRejectedError(RuntimeError):
    pass


class QuestForgeService:
    def __init__(self, checkpoint_path: Path, knowledge_path: Path):
        self._lock = RLock()
        self.checkpoint_identifier = checkpoint_path.name
        self.knowledge = None
        self.planner = None
        self.engine = None
        try:
            self.knowledge = load_knowledge(knowledge_path)
            concepts_and_relations(self.knowledge)
        except Exception:
            logger.exception("Não foi possível carregar a base de conhecimento local")
        try:
            self.planner = load_planner(checkpoint_path)
            self.planner.eval()
        except Exception:
            logger.exception("Não foi possível carregar o checkpoint local")
        if self.knowledge is not None and self.planner is not None:
            self.engine = QuestForgeHybrid(self.planner)

    @property
    def checkpoint_loaded(self) -> bool:
        return self.planner is not None

    @property
    def knowledge_loaded(self) -> bool:
        return self.knowledge is not None

    @property
    def generator_available(self) -> bool:
        return self.engine is not None

    @property
    def device(self) -> str:
        if self.planner is None:
            return "cpu"
        return str(next(self.planner.parameters()).device)

    @property
    def parameter_count(self) -> int | None:
        if self.planner is None:
            return None
        return sum(parameter.numel() for parameter in self.planner.parameters())

    def health(self) -> dict:
        ready = self.generator_available and self.checkpoint_loaded and self.knowledge_loaded
        return {
            "status": "ok" if ready else "degraded",
            "backend_disponivel": True,
            "gerador_disponivel": self.generator_available,
            "checkpoint_carregado": self.checkpoint_loaded,
            "base_conhecimento_carregada": self.knowledge_loaded,
            "dispositivo_inferencia": self.device,
        }

    def model_info(self) -> dict:
        random_frames = {}
        domains = (self.knowledge or {}).get("domains", [])
        for theme, domain_id in THEME_DOMAIN_IDS.items():
            domain = next((item for item in domains if item.get("id") == domain_id), {})
            random_frames[theme] = [
                {"evento": frame.get("event", ""), "conflito": frame.get("conflict", "")}
                for frame in domain.get("story_frames", [])
                if frame.get("event") and frame.get("conflict")
            ]
        return {
            "nome": "QuestForgeAI",
            "arquitetura": "neuro-simbólica autoral",
            "versao_gerador": GENERATOR_VERSION,
            "parametros_neurais": self.parameter_count,
            "dispositivo": self.device,
            "estrategia_geracao": STRATEGY,
            "motor_padrao": "neuro-simbólico oficial",
            "origem_do_texto": "realizador simbólico; o planejador neural seleciona a intenção",
            "checkpoint_identificador": self.checkpoint_identifier,
            "transformer_v4a_status": "experimental, não integrado à API; candidatos reprovados por qualidade",
            "base_conhecimento_disponivel": self.knowledge_loaded,
            "checkpoint_carregado": self.checkpoint_loaded,
            "temas_oficiais": ["Fantasia", "Medieval", "Ficção científica", "Futurista"],
            "tipos_oficiais": ["Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social"],
            "dificuldades_oficiais": ["Fácil", "Médio", "Difícil"],
            "contextos_por_tema": public_contexts(),
            "quadros_aleatorios_por_tema": random_frames,
        }

    @staticmethod
    def _signature(fields: dict[str, str]) -> str:
        ordered = ("TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")
        return json.dumps([str(fields.get(key, "")).strip() for key in ordered], ensure_ascii=False, separators=(",", ":"))

    def generate(self, request: MissionGenerateRequest) -> list[dict]:
        if not self.generator_available:
            raise ServiceUnavailableError("Local generator is unavailable.")

        base_seed = request.seed if request.seed is not None else secrets.randbelow(MAX_SEED - request.quantidade + 2)
        retry_rng = random.Random(base_seed)
        results = None
        compatible_intents = allowed_intents_for_type(request.tipo)
        avoid_intent = request.evitar_intencao if len(compatible_intents) > 1 and request.evitar_intencao in compatible_intents else None
        avoid_signatures = set(request.evitar_assinaturas)
        if request.evitar_assinatura:
            avoid_signatures.add(request.evitar_assinatura)
        attempts = 64 if avoid_signatures or avoid_intent or request.quantidade > 1 else 1
        with self._lock, torch.inference_mode():
            for attempt in range(attempts):
                seed = base_seed if attempt == 0 else retry_rng.randrange(MAX_SEED - request.quantidade + 2)
                mission_request = MissionRequest(
                    theme=request.tema,
                    mission_type=request.tipo,
                    difficulty=request.dificuldade,
                    context_id=request.contexto_id,
                    seed=seed,
                    avoid_intent=avoid_intent if attempt > 0 else None,
                )
                candidate = self.engine.generate(mission_request, request.quantidade)
                signatures = [self._signature(result["fields"]) for result in candidate]
                intents = [result.get("plan", {}).get("intent") for result in candidate]
                batch_is_acceptable = len(signatures) == len(set(signatures))
                intent_is_acceptable = not avoid_intent or not intents or intents[0] != avoid_intent
                if not avoid_signatures.intersection(signatures) and batch_is_acceptable and intent_is_acceptable:
                    results = candidate
                    break
        if results is None:
            raise GeneratedMissionRejectedError("No distinct mission was found within the retry limit.")
        response = []
        for result in results:
            validation = result.get("validation") or {}
            causal_validation = result.get("causal_validation") or {}
            semantic_validation = result.get("semantic_validation") or {}
            if not validation.get("valid") or not causal_validation.get("valid") or not semantic_validation.get("valid"):
                raise GeneratedMissionRejectedError("O gerador rejeitou uma missão na validação final.")
            fields = result["fields"]
            unknown_terms = result.get("context", {}).get("unknown_terms", [])
            warnings = []
            if unknown_terms:
                warnings.append("Interpretação contextual parcial: " + ", ".join(unknown_terms))
            response.append({
                "tema": fields["TEMA"],
                "tipo": fields["TIPO"],
                "dificuldade": fields["DIFICULDADE"],
                "titulo": fields["TITULO"],
                "contexto": fields["CONTEXTO"],
                "objetivo": fields["OBJETIVO"],
                "obstaculo": fields["OBSTACULO"],
                "recompensa": fields["RECOMPENSA"],
                "seed": result["seed"],
                "contexto_id": result.get("context_id"),
                "estrategia": result["strategy"],
                "avisos": warnings,
                "validacao": {"valid": True, "errors": []},
                "metadados": {
                    "intencao": result.get("plan", {}).get("intent"),
                    "motor": "neuro-simbólico oficial",
                    "origem_geracao": "planejador neural v2 + realização textual simbólica",
                    "checkpoint": self.checkpoint_identifier,
                    "modo_experimental": False,
                    "status_geracao": "aceita_validadores",
                    "motivo_rejeicao": None,
                    "causal_valid": bool(causal_validation.get("valid")),
                    "semantic_valid": bool(semantic_validation.get("valid")),
                    "entendimento_contextual": result.get("context", {}).get("understanding"),
                    "perfil_contextual": result.get("context", {}).get("selected_domain"),
                    "estrutura_contextual": result.get("context", {}).get("selected_frame"),
                },
            })
        return response
