"""Serviço que carrega uma vez e reutiliza o gerador híbrido autoral."""

from __future__ import annotations

import logging
import secrets
from pathlib import Path
from threading import RLock

import torch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.world_knowledge import concepts_and_relations, load_knowledge

from .schemas import MAX_SEED, MissionGenerateRequest

logger = logging.getLogger(__name__)
GENERATOR_VERSION = "12.3"
STRATEGY = "planejador neural v2 + planejamento causal + realização simbólica"


class ServiceUnavailableError(RuntimeError):
    pass


class GeneratedMissionRejectedError(RuntimeError):
    pass


class QuestForgeService:
    def __init__(self, checkpoint_path: Path, knowledge_path: Path):
        self._lock = RLock()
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
        return {
            "nome": "QuestForgeAI",
            "arquitetura": "neuro-simbólica autoral",
            "versao_gerador": GENERATOR_VERSION,
            "parametros_neurais": self.parameter_count,
            "dispositivo": self.device,
            "estrategia_geracao": STRATEGY,
            "base_conhecimento_disponivel": self.knowledge_loaded,
            "checkpoint_carregado": self.checkpoint_loaded,
        }

    def generate(self, request: MissionGenerateRequest) -> list[dict]:
        if not self.generator_available:
            raise ServiceUnavailableError("O gerador local não está disponível.")

        actual_seed = request.seed if request.seed is not None else secrets.randbelow(MAX_SEED - request.quantidade + 2)
        mission_request = MissionRequest(
            theme=request.tema,
            mission_type=request.tipo,
            difficulty=request.dificuldade,
            description=request.descricao or "",
            universe=request.universo or "",
            constraints=request.restricoes or "",
            seed=actual_seed,
        )
        # RNGs por chamada/seed e lock protegem o modelo compartilhado de corridas.
        with self._lock, torch.inference_mode():
            results = self.engine.generate(mission_request, request.quantidade)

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
                "estrategia": result["strategy"],
                "avisos": warnings,
                "validacao": {"valid": True, "errors": []},
                "metadados": {
                    "intencao": result.get("plan", {}).get("intent"),
                    "causal_valid": bool(causal_validation.get("valid")),
                    "semantic_valid": bool(semantic_validation.get("valid")),
                    "entendimento_contextual": result.get("context", {}).get("understanding"),
                    "perfil_contextual": result.get("context", {}).get("selected_domain"),
                    "estrutura_contextual": result.get("context", {}).get("selected_frame"),
                },
            })
        return response
