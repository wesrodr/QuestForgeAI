"""Contrato JSON e validação das solicitações da API."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from backend.product_scope import (
    DIFFICULTIES as OFFICIAL_DIFFICULTIES,
    MISSION_TYPES as OFFICIAL_TYPES,
    THEMES as OFFICIAL_THEMES,
    select_official,
)
from backend.hybrid.predefined_contexts import CONTEXT_BY_ID

MAX_SEED = (1 << 63) - 1
Theme = Literal["Fantasia", "Medieval", "Ficção científica", "Futurista"]
MissionType = Literal["Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social"]
Difficulty = Literal["Fácil", "Médio", "Difícil"]
Intent = Literal["investigar", "localizar", "recuperar", "proteger", "transportar", "reparar", "negociar", "impedir", "explorar", "criar"]


class MissionGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tema: Theme
    tipo: MissionType
    dificuldade: Difficulty
    contexto_id: str | None = Field(default=None, max_length=80)
    seed: Annotated[StrictInt | None, Field(ge=0, le=MAX_SEED)] = None
    quantidade: Annotated[StrictInt, Field(ge=1, le=5)] = 1
    evitar_assinatura: str | None = Field(default=None, max_length=4096)
    evitar_assinaturas: list[Annotated[str, Field(max_length=4096)]] = Field(default_factory=list, max_length=20)
    evitar_intencao: Intent | None = None

    @field_validator("tema", "tipo")
    @classmethod
    def trim_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Este campo não pode ficar vazio.")
        return value

    @field_validator("tema", mode="before")
    @classmethod
    def official_theme(cls, value: object) -> object:
        return select_official(value, OFFICIAL_THEMES, "Tema")

    @field_validator("tipo", mode="before")
    @classmethod
    def official_type(cls, value: object) -> object:
        return select_official(value, OFFICIAL_TYPES, "Tipo de missão")

    @field_validator("dificuldade", mode="before")
    @classmethod
    def normalize_difficulty(cls, value: object) -> object:
        return select_official(value, OFFICIAL_DIFFICULTIES, "Dificuldade")

    @model_validator(mode="after")
    def seed_range_covers_batch(self) -> "MissionGenerateRequest":
        if self.seed is not None and self.seed + self.quantidade - 1 > MAX_SEED:
            raise ValueError("A seed excede o limite permitido para a quantidade solicitada.")
        if self.contexto_id is not None:
            resolved = CONTEXT_BY_ID.get(self.contexto_id)
            if resolved is None:
                raise ValueError("Identificador de contexto inexistente.")
            if resolved[0] != self.tema:
                raise ValueError("O contexto selecionado não é compatível com o tema.")
        return self


class MissionValidation(BaseModel):
    valid: bool
    errors: list[str]


class MissionResponse(BaseModel):
    tema: str
    tipo: str
    dificuldade: str
    titulo: str
    contexto: str
    objetivo: str
    obstaculo: str
    recompensa: str
    seed: int
    contexto_id: str | None
    estrategia: str
    avisos: list[str]
    validacao: MissionValidation
    metadados: dict[str, str | bool | None]


class GenerateMissionsResponse(BaseModel):
    quantidade: int
    missoes: list[MissionResponse]


class V5ExperimentalMissionResponse(MissionResponse):
    """V5-only response retains the neural serialization for audit."""
    saida_neural_bruta: str
    fonte: str


class V5ExperimentalGenerateResponse(BaseModel):
    quantidade: int
    missoes: list[V5ExperimentalMissionResponse]
    selecao_candidatos: dict[str, object] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    backend_disponivel: bool
    gerador_disponivel: bool
    checkpoint_carregado: bool
    base_conhecimento_carregada: bool
    dispositivo_inferencia: str


class ModelInfoResponse(BaseModel):
    nome: str
    arquitetura: str
    versao_gerador: str
    parametros_neurais: int | None
    dispositivo: str
    estrategia_geracao: str
    motor_padrao: str
    origem_do_texto: str
    checkpoint_identificador: str
    transformer_v4a_status: str
    transformer_v4a_experimental_disponivel: bool
    transformer_v4a_checkpoint: str | None
    transformer_v5_experimental_status: str
    transformer_v5_experimental_disponivel: bool
    transformer_v5_checkpoint: str | None
    transformer_v5_dispositivo: str | None
    transformer_v5_arquitetura: str | None = None
    transformer_v5_parametros: int | None = None
    transformer_v5_checkpoint_path: str | None = None
    transformer_v5_checkpoint_sha256: str | None = None
    transformer_v5_decodificacao: str | None = None
    transformer_v5_rotulo: str | None = None
    transformer_v5_contextos_por_tema: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    base_conhecimento_disponivel: bool
    checkpoint_carregado: bool
    temas_oficiais: list[str]
    tipos_oficiais: list[str]
    dificuldades_oficiais: list[str]
    contextos_por_tema: dict[str, list[dict[str, str]]]
    quadros_aleatorios_por_tema: dict[str, list[dict[str, str]]]
