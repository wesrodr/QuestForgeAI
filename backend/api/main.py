"""Aplicação FastAPI local; geração produzida apenas pelo QuestForgeAI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes.health import router as health_router
from backend.api.routes.missions import router as missions_router
from backend.api.routes.model import router as model_router
from backend.api.schemas import HealthResponse, MissionGenerateRequest
from backend.api.service import QuestForgeService
from backend.api.settings import (DEFAULT_KNOWLEDGE, PROJECT_ROOT, configured_checkpoint,
                                  configured_transformer_experimental, configured_v5_mission_checkpoint)

logger = logging.getLogger(__name__)


def _validation_message(error: dict) -> str:
    error_type = error.get("type", "")
    if error_type == "json_invalid":
        return "JSON malformado."
    if error_type == "missing":
        return "Campo obrigatório."
    if error_type in {"string_too_long", "string_too_short"}:
        return "O texto está fora do limite permitido."
    if error_type in {"greater_than_equal", "less_than_equal", "int_type", "int_parsing"}:
        return "Informe um número inteiro dentro do limite permitido."
    if error_type == "extra_forbidden":
        return "Campo não reconhecido."
    context_error = error.get("ctx", {}).get("error")
    return str(context_error) if context_error else "Valor inválido."


def create_app(checkpoint_path: Path | None = None, knowledge_path: Path = DEFAULT_KNOWLEDGE) -> FastAPI:
    checkpoint = checkpoint_path or configured_checkpoint()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.questforge_service = QuestForgeService(
            checkpoint, knowledge_path, configured_transformer_experimental(), configured_v5_mission_checkpoint())
        yield
        app.state.questforge_service = None

    app = FastAPI(
        title="QuestForgeAI — missões de RPG",
        description="Inteligência artificial generativa neuro-simbólica autoral, especializada em quatro temas de RPG e executada localmente.",
        version="5.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(model_router)
    app.include_router(missions_router)
    app.mount("/assets", StaticFiles(directory=PROJECT_ROOT / "frontend" / "assets"), name="frontend-assets")

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(request: Request, exc: RequestValidationError):
        errors = [{
            "campo": ".".join(str(part) for part in error.get("loc", ()) if part != "body"),
            "mensagem": _validation_message(error),
        } for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": "Solicitação inválida.", "errors": errors})

    @app.get("/", include_in_schema=False)
    def root():
        return FileResponse(PROJECT_ROOT / "frontend" / "index.html")

    return app


app = create_app()
