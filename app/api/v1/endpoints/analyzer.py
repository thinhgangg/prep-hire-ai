from fastapi import APIRouter, Depends

from app.core.auth import RequestActor, get_request_actor
from app.schemas.analyzer import (
    GapAnalysisRequest,
    GapAnalysisResponse,
    JobMatchRequest,
    JobMatchResponse,
)
from app.services.analysis_service import AnalysisService
from app.services.job_matching_service import JobMatchingService

router = APIRouter()


@router.post("/job-match", response_model=JobMatchResponse)
def calculate_job_match(
    payload: JobMatchRequest,
    _: RequestActor = Depends(get_request_actor),
) -> JobMatchResponse:
    return JobMatchingService.calculate_job_match(payload)


@router.post("/gap-analysis", response_model=GapAnalysisResponse)
def calculate_gap_analysis(
    payload: GapAnalysisRequest,
    _: RequestActor = Depends(get_request_actor),
) -> GapAnalysisResponse:
    return AnalysisService.generate_gap_analysis(payload)
