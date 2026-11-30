from fastapi import APIRouter, Request

from backend.api.schemas import ModelInfoResponse
from backend.hybrid.predefined_contexts import public_contexts

router = APIRouter(prefix="/api/v1/model", tags=["model"])


@router.get("/info", response_model=ModelInfoResponse)
def model_info(request: Request):
    return request.app.state.questforge_service.model_info()


@router.get("/contexts")
def context_options():
    """Lista a fonte oficial de contextos, agrupada pelo tema compatível."""
    return {"contextos_por_tema": public_contexts()}
