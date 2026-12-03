"""Serviço que carrega uma vez e reutiliza o gerador híbrido autoral."""

from __future__ import annotations

import json
import hashlib
import logging
import random
import re
import secrets
import time
from pathlib import Path
from threading import RLock

import torch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import allowed_intents_for_type, load_planner
from backend.hybrid.world_knowledge import concepts_and_relations, load_knowledge
from backend.hybrid.predefined_contexts import public_contexts
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME, CONTEXT_BY_ID
from backend.product_scope import THEME_DOMAIN_IDS

from .schemas import MAX_SEED, MissionGenerateRequest
from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.neural_generate import generate_plan_mission
from backend.hybrid.plan_prompt import render_plan_prompt
from .settings import DEFAULT_V4A_TOKENIZER, configured_v5_context_source
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import (generate_free_detailed as generate_v5_detailed,
    parse_and_validate as validate_v5_raw, prompt_for as v5_prompt)
from scripts.v5_checkpoint import load as load_v5_checkpoint

logger = logging.getLogger(__name__)
GENERATOR_VERSION = "5.0.0"
STRATEGY = "planejador neural v2 + base temática composicional + plano causal + realização textual simbólica"


class ServiceUnavailableError(RuntimeError):
    pass


class GeneratedMissionRejectedError(RuntimeError):
    pass


class QuestForgeService:
    def __init__(self, checkpoint_path: Path, knowledge_path: Path,
                 transformer_checkpoint_path: Path | None = None,
                 v5_checkpoint_path: Path | None = None):
        self._lock = RLock()
        self.checkpoint_identifier = checkpoint_path.name
        self.knowledge = None
        self.planner = None
        self.engine = None
        self.experimental_plan_engine = None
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
            self.experimental_plan_engine = QuestForgeHybrid(
                self.planner, knowledge=self.knowledge, composition_mode="combinatorial")
        self.transformer = None
        self.transformer_tokenizer = None
        self.transformer_checkpoint_identifier = None
        self.transformer_load_error = None
        if transformer_checkpoint_path is not None:
            self.transformer_checkpoint_identifier = transformer_checkpoint_path.name
            try:
                self._load_transformer(transformer_checkpoint_path)
            except Exception as exc:
                self.transformer_load_error = type(exc).__name__
                logger.exception("Could not load experimental V4-A checkpoint")
        self.v5_model = None
        self.v5_tokenizer = None
        self.v5_checkpoint_identifier = None
        self.v5_checkpoint_path = None
        self.v5_checkpoint_sha256 = None
        self.v5_training_contexts = {}
        self.v5_load_error = None
        if v5_checkpoint_path is not None:
            self.v5_checkpoint_identifier = v5_checkpoint_path.name
            try:
                self.v5_model, self.v5_tokenizer, _, _ = load_v5_checkpoint(
                    v5_checkpoint_path, map_location="cuda" if torch.cuda.is_available() else "cpu")
                self.v5_model.eval()
                self.v5_checkpoint_path = str(v5_checkpoint_path.resolve())
                self.v5_checkpoint_sha256 = self._sha256(v5_checkpoint_path)
                self.v5_training_contexts = self._load_v5_training_contexts(configured_v5_context_source())
            except Exception as exc:
                self.v5_load_error = type(exc).__name__
                logger.exception("Could not load experimental V5 mission checkpoint")

    @staticmethod
    def _load_v5_training_contexts(path: Path) -> dict[tuple[str, str, str], list[dict[str, str]]]:
        """Index context support from train rows only for reproducible selection."""
        if not path.is_file():
            raise FileNotFoundError("v5_train_partition_unavailable")
        if path.name == "v5_training_context_index.json":
            index = json.loads(path.read_text(encoding="utf-8"))
            if index.get("format") != "questforge-v5-training-context-index-v1":
                raise ValueError("v5_context_index_format_invalid")
            support: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
            for row in index.get("contexts", []):
                key = (row["theme"], row["mission_type"], row["difficulty"])
                context_id = row["context_id"]
                support.setdefault(key, {})[context_id] = {"id": context_id, "event": row["event"]}
            return {key: [items[item] for item in sorted(items)] for key, items in support.items()}
        support: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not re.search(r'"split"\s*:\s*"train"', line):
                    continue
                row = json.loads(line)
                if row.get("split") != "train":
                    continue
                value = row.get("context_in", "")
                marker = "[CONTEXTO_IN] "
                if marker not in value:
                    continue
                context_text = value.split(marker, 1)[1].splitlines()[0].strip()
                if not context_text:
                    continue
                key = (row.get("theme", ""), row.get("mission_type", ""), row.get("difficulty", ""))
                context_id = row.get("context_id", "")
                support.setdefault(key, {})[context_id] = {"id": context_id, "event": context_text}
        return {key: [items[item] for item in sorted(items)] for key, items in support.items()}

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _load_transformer(self, checkpoint_path: Path) -> None:
        tokenizer_path = DEFAULT_V4A_TOKENIZER
        if not checkpoint_path.is_file() or not tokenizer_path.is_file():
            raise FileNotFoundError("checkpoint_or_tokenizer_missing")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state.get("architecture") != V4_A.to_dict():
            raise ValueError("incompatible_v4a_architecture")
        if state.get("tokenizer_sha256") != self._sha256(tokenizer_path):
            raise ValueError("incompatible_v4a_tokenizer")
        model = V4_A.build()
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.eval()
        tokenizer = ByteBPETokenizer.from_state(json.loads(tokenizer_path.read_text(encoding="utf-8")))
        self.transformer = model
        self.transformer_tokenizer = tokenizer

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
        v5_contexts_by_theme = {}
        for theme in ("Fantasia", "Medieval", "Ficção científica", "Futurista"):
            unique = {}
            for (candidate_theme, _mission_type, _difficulty), contexts in self.v5_training_contexts.items():
                if candidate_theme == theme:
                    for context in contexts:
                        unique[context["id"]] = {"id": context["id"], "evento": context["event"]}
            v5_contexts_by_theme[theme] = [unique[key] for key in sorted(unique)]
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
            "transformer_v4a_status": "rota experimental sem fallback; checkpoint carregado" if self.transformer is not None else "experimental indisponível; configure QUESTFORGE_V4A_EXPERIMENTAL_CHECKPOINT",
            "transformer_v4a_experimental_disponivel": self.transformer is not None,
            "transformer_v4a_checkpoint": self.transformer_checkpoint_identifier,
            "transformer_v5_experimental_status": "Run02 epoch 1 loaded; free neural decoding, explicit experimental route, no fallback" if self.v5_model is not None and self.v5_training_contexts else "V5 experimental unavailable; compatible checkpoint and train context index are required",
            "transformer_v5_experimental_disponivel": self.v5_model is not None and bool(self.v5_training_contexts),
            "transformer_v5_checkpoint": self.v5_checkpoint_identifier,
            "transformer_v5_arquitetura": "MiniGPT V5 decoder-only",
            "transformer_v5_parametros": sum(p.numel() for p in self.v5_model.parameters()) if self.v5_model is not None else None,
            "transformer_v5_checkpoint_path": self.v5_checkpoint_path,
            "transformer_v5_checkpoint_sha256": self.v5_checkpoint_sha256,
            "transformer_v5_decodificacao": "autoregressiva livre; sem fallback simbólico",
            "transformer_v5_rotulo": "experimental; qualidade narrativa não validada",
            "transformer_v5_contextos_por_tema": v5_contexts_by_theme,
            "transformer_v5_dispositivo": str(next(self.v5_model.parameters()).device) if self.v5_model is not None else None,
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

    def generate_transformer_experimental(self, request: MissionGenerateRequest) -> dict:
        """V4-A explicit no-fallback path; rejected outputs remain research data."""
        if self.transformer is None or self.transformer_tokenizer is None:
            raise ServiceUnavailableError("V4-A experimental checkpoint unavailable or incompatible.")
        if not self.generator_available:
            raise ServiceUnavailableError("Local planner is unavailable.")
        if request.quantidade != 1:
            raise ValueError("O modo experimental aceita quantidade=1.")
        seed = request.seed if request.seed is not None else secrets.randbelow(MAX_SEED)
        mission_request = MissionRequest(theme=request.tema, mission_type=request.tipo,
            difficulty=request.dificuldade, context_id=request.contexto_id, seed=seed)
        with self._lock, torch.inference_mode():
            planned = self.experimental_plan_engine.generate(mission_request, 1)[0]
            plan = planned["plan"]
            narrative = planned["narrative_plan"]
            causal = planned.get("causal_plan", {})
            facts = narrative.get("facts", {}) or {}
            def concise(value: object, fallback: str) -> str:
                text = " ".join(str(value or fallback).replace("|", " ").split())
                return " ".join(text.split()[:5]) or fallback
            slots = {
                "intencao": concise(plan.get("intent"), "responder"),
                "evento": concise(facts.get("raw") or narrative.get("event"), "evento concreto"),
                "alvo": concise(plan.get("target"), "alvo da missão"),
                "local": concise(narrative.get("location") or plan.get("setting"), "local do cenário"),
                "obstaculo": concise(plan.get("obstacle") or narrative.get("obstacle"), "obstáculo ativo"),
                "risco": concise(narrative.get("difficulty_plan", {}).get("risk") or causal.get("consequence"), "risco operacional"),
            }
            prompt = render_plan_prompt(request.tema, request.dificuldade, request.tipo, slots, require_all=True)
            generated = generate_plan_mission(
                self.transformer, self.transformer_tokenizer, prompt,
                {"theme": request.tema, "mission_type": request.tipo, "difficulty": request.dificuldade},
                seed=seed, mode="fieldwise", temperature=0.35, top_k=20, top_p=0.85,
                repetition=1.10, max_new_tokens=192)
        return {
            "modo": "transformer_v4a_experimental_sem_fallback",
            "status": "aceita_validadores_automaticos" if generated.get("accepted") else "rejeitada_ou_nao_validada",
            "seed": seed,
            "plano_condicionante": {"contexto_id": planned.get("context_id"), "slots": slots,
                                    "planner": "Narrative Planner V2"},
            "checkpoint_transformer": self.transformer_checkpoint_identifier,
            "origem_textual": "Transformer V4-A; nenhuma substituição simbólica",
            "campos": generated.get("fields", {}),
            "saida_neural_bruta": generated.get("raw_neural", ""),
            "schema_valido": bool(generated.get("schema_valid")),
            "validacao_automatica_aprovada": bool(generated.get("accepted")),
            "erros": generated.get("errors", []),
            "diagnosticos_semanticos": generated.get("semantic_anchor_checks", {}),
            "estatisticas": generated.get("stats", {}),
            "fallbacks": 0,
            "nota": "Validadores automáticos não substituem revisão humana de coerência e qualidade.",
        }

    def generate_v5_mission_experimental(self, request: MissionGenerateRequest) -> dict:
        """V5 neural-only generation. Rejected raw text is returned; no symbolic fallback."""
        if self.v5_model is None or self.v5_tokenizer is None or not self.v5_training_contexts:
            raise ServiceUnavailableError("Checkpoint neural V5 ou índice exclusivo de treino indisponível/incompatível.")
        if request.quantidade != 1:
            raise ValueError("O modo V5 experimental aceita quantidade=1.")
        if request.contexto_id:
            raise ValueError("No modo V5 experimental, o contexto é selecionado automaticamente a partir do treino.")
        seed = request.seed if request.seed is not None else secrets.randbelow(MAX_SEED)
        requested_seed = request.seed
        key = (request.tema, request.tipo, request.dificuldade)
        choices = self.v5_training_contexts.get(key, [])
        if not choices:
            raise ValueError("A partição de treino não possui contexto para esta combinação de tema, tipo e dificuldade.")
        selector = int.from_bytes(hashlib.sha256(f"{seed}|{request.tema}|{request.tipo}|{request.dificuldade}".encode("utf-8")).digest()[:8], "big")
        context = choices[selector % len(choices)]
        prompt = v5_prompt(request.tema, request.tipo, request.dificuldade, context["event"])
        attempts = []
        selected = None
        started = time.perf_counter()
        with self._lock, torch.inference_mode():
            for index in range(8):
                candidate_seed = seed if index == 0 else int.from_bytes(hashlib.sha256(
                    f"{seed}|{request.tema}|{request.tipo}|{request.dificuldade}|{self.v5_checkpoint_sha256}|candidate:{index}".encode("utf-8")
                ).digest()[:8], "big") & MAX_SEED
                candidate_started = time.perf_counter()
                decoded = generate_v5_detailed(self.v5_model, self.v5_tokenizer, prompt, seed=candidate_seed)
                checked = validate_v5_raw(decoded["raw"], request.tema, request.tipo, request.dificuldade,
                                          termination_reason=decoded["termination_reason"],
                                          context_in=context["event"])
                attempt = {"seed": candidate_seed, "accepted": bool(checked["accepted"]),
                           "reasons": list(checked["errors"]),
                           "latency_ms": round((time.perf_counter() - candidate_started) * 1000, 2)}
                attempts.append(attempt)
                selected = (candidate_seed, decoded, checked)
                if checked["accepted"]:
                    break
        total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        candidate_seed, decoded, checked = selected
        raw, generated_tokens = decoded["raw"], decoded["tokens"]
        f = checked["fields"]
        valid = bool(checked["accepted"])
        return {"quantidade": 1, "missoes": [{
            "tema": f["TEMA"], "tipo": f["TIPO"], "dificuldade": f["DIFICULDADE"],
            "titulo": f.get("TITULO", ""), "contexto": f.get("CONTEXTO", ""),
            "objetivo": f.get("OBJETIVO", ""), "obstaculo": f.get("OBSTACULO", ""),
            "recompensa": f.get("RECOMPENSA", ""), "saida_neural_bruta": raw, "seed": candidate_seed,
            "fonte": "transformer",
            "contexto_id": context["id"], "estrategia": "MiniGPT V5 neural-only experimental",
            "avisos": ["Texto produzido pelo Transformer V5; sem fallback simbólico.", checked["warning"], *checked["errors"]],
            "validacao": {"valid": valid, "errors": checked["errors"]},
            "metadados": {"motor": "MiniGPT V5 experimental", "origem_geracao": "Transformer V5; sem fallback simbólico",
                "checkpoint": self.v5_checkpoint_identifier, "modo_experimental": True,
                "contexto_automatico": context["event"], "fonte": "transformer",
                "status_geracao": "aceita_validadores_automaticos" if valid else "rejeitada_ou_incompleta",
                "fallback": False, "fallbacks": "0", "gerados_tokens": str(generated_tokens),
                "seed_solicitada": str(requested_seed) if requested_seed is not None else "automatica",
                "tentativas": str(len(attempts)), "seeds_candidatos": json.dumps([x["seed"] for x in attempts]),
                "rejeicoes_candidatos": json.dumps([x for x in attempts if not x["accepted"]], ensure_ascii=False),
                "taxa_aprovacao_candidato": str(sum(x["accepted"] for x in attempts) / len(attempts)),
                "latencia_total_ms": str(total_latency_ms), "selecao_sucesso_solicitacao": str(valid).lower(),
                "motivo_termino": decoded["termination_reason"],
                "diagnosticos_semanticos": json.dumps({
                    "anchors": checked["lexical_anchor_diagnostics"],
                    "warnings": checked["semantic_warnings"]}, ensure_ascii=False)}
        }], "selecao_candidatos": {"tentativas": len(attempts),
            "seeds": [item["seed"] for item in attempts],
            "resultados_candidatos": attempts,
            "rejeicoes": [item for item in attempts if not item["accepted"]],
            "aprovacao_por_candidato": sum(item["accepted"] for item in attempts) / len(attempts),
            "solicitacao_aceita": valid, "sucesso_por_solicitacao": 1.0 if valid else 0.0,
            "latencia_total_ms": total_latency_ms,
            "nota": "Taxa desta solicitação não é uma métrica agregada de qualidade do modelo."}}
