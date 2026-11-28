from fastapi import APIRouter, Request

from backend.api.schemas import ModelInfoResponse

router = APIRouter(prefix="/api/v1/model", tags=["model"])


@router.get("/info", response_model=ModelInfoResponse)
def model_info(request: Request):
    return request.app.state.questforge_service.model_info()
