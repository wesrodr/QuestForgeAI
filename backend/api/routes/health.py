from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from backend.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health(request: Request):
    payload = request.app.state.questforge_service.health()
    if payload["status"] != "ok":
        return JSONResponse(status_code=503, content=payload)
    return payload
