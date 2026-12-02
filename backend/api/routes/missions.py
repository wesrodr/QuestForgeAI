import logging

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas import (
    GenerateMissionsResponse,
    MissionGenerateRequest,
    V5ExperimentalGenerateResponse,
)
from backend.api.service import GeneratedMissionRejectedError, ServiceUnavailableError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/missions", tags=["missions"])


@router.post("/generate", response_model=GenerateMissionsResponse)
def generate_missions(payload: MissionGenerateRequest, request: Request):
    try:
        missions = request.app.state.questforge_service.generate(payload)
    except ServiceUnavailableError:
        raise HTTPException(status_code=503, detail="O gerador ou a base de conhecimento não está disponível.") from None
    except GeneratedMissionRejectedError as exc:
        raise HTTPException(
            status_code=422,
            detail={"status": "rejeitada", "motivo": str(exc)},
        ) from None
    except Exception:
        logger.exception("Falha interna durante a geração de missão")
        raise HTTPException(status_code=500, detail="Falha interna ao gerar missão. Tente novamente.") from None
    return {"quantidade": len(missions), "missoes": missions}


@router.post("/generate/transformer-experimental")
def generate_transformer_experimental(payload: MissionGenerateRequest, request: Request):
    """Explicit V4-A research route; never substitutes symbolic prose."""
    if payload.quantidade != 1:
        raise HTTPException(status_code=422, detail={"status": "solicitacao_invalida", "motivo": "O modo experimental aceita quantidade=1."})
    try:
        return request.app.state.questforge_service.generate_transformer_experimental(payload)
    except ServiceUnavailableError as exc:
        raise HTTPException(status_code=503, detail={
            "status": "transformer_experimental_indisponivel", "motivo": str(exc),
        }) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"status": "solicitacao_invalida", "motivo": str(exc)}) from None
    except Exception:
        logger.exception("Falha no modo Transformer V4-A experimental")
        raise HTTPException(status_code=500, detail="Falha na geração Transformer experimental.") from None


@router.post("/generate/transformer-v5-experimental", response_model=V5ExperimentalGenerateResponse)
def generate_transformer_v5_experimental(payload: MissionGenerateRequest, request: Request):
    """V5 neural-only experimental route. It never falls back to symbolic prose."""
    if payload.quantidade != 1:
        raise HTTPException(status_code=422, detail={"status": "solicitacao_invalida", "motivo": "O modo V5 experimental aceita quantidade=1."})
    try:
        return request.app.state.questforge_service.generate_v5_mission_experimental(payload)
    except ServiceUnavailableError as exc:
        raise HTTPException(status_code=503, detail={"status": "transformer_v5_indisponivel", "motivo": str(exc)}) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"status": "solicitacao_invalida", "motivo": str(exc)}) from None
    except Exception:
        logger.exception("Falha no modo Transformer V5 experimental")
        raise HTTPException(status_code=500, detail="Falha na geração Transformer V5 experimental.") from None
