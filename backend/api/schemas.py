"""Contrato JSON e validação das solicitações da API."""

from __future__ import annotations

import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

MAX_SEED = (1 << 63) - 1
Difficulty = Literal["Fácil", "Média", "Difícil"]


def _difficulty(value: object) -> object:
    if not isinstance(value, str):
        return value
    normalized = unicodedata.normalize("NFD", value.strip().casefold())
    normalized = "".join(char for char in normalized if unicodedata.category(char) != "Mn")
    return {"facil": "Fácil", "media": "Média", "dificil": "Difícil"}.get(normalized, value)


class MissionGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tema: Annotated[str, Field(min_length=1, max_length=120)]
    tipo: Annotated[str, Field(min_length=1, max_length=120)]
    dificuldade: Difficulty
    descricao: Annotated[str | None, Field(max_length=2000)] = None
    universo: Annotated[str | None, Field(max_length=500)] = None
    restricoes: Annotated[str | None, Field(max_length=1000)] = None
    seed: Annotated[StrictInt | None, Field(ge=0, le=MAX_SEED)] = None
    quantidade: Annotated[StrictInt, Field(ge=1, le=5)] = 1

    @field_validator("tema", "tipo")
    @classmethod
    def trim_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Este campo não pode ficar vazio.")
        return value

    @field_validator("dificuldade", mode="before")
    @classmethod
    def normalize_difficulty(cls, value: object) -> object:
        return _difficulty(value)

    @model_validator(mode="after")
    def seed_range_covers_batch(self) -> "MissionGenerateRequest":
        if self.seed is not None and self.seed + self.quantidade - 1 > MAX_SEED:
            raise ValueError("A seed excede o limite permitido para a quantidade solicitada.")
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
    estrategia: str
    avisos: list[str]
    validacao: MissionValidation
    metadados: dict[str, str | bool | None]


class GenerateMissionsResponse(BaseModel):
    quantidade: int
    missoes: list[MissionResponse]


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
    base_conhecimento_disponivel: bool
    checkpoint_carregado: bool
