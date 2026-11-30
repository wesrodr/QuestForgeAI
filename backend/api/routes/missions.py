import logging

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas import GenerateMissionsResponse, MissionGenerateRequest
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
