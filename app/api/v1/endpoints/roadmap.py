from fastapi import APIRouter, Depends

from app.core.auth import RequestActor, get_request_actor
from app.schemas.roadmap import RoadmapGenerateRequest, RoadmapGenerateResponse
from app.services.roadmap_service import RoadmapService

router = APIRouter()


@router.post("/generate", response_model=RoadmapGenerateResponse)
def generate_roadmap(
    payload: RoadmapGenerateRequest,
    _: RequestActor = Depends(get_request_actor),
) -> RoadmapGenerateResponse:
    return RoadmapService.generate(payload)
