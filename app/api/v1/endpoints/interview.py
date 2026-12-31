import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.auth import (
    RequestActor,
    assert_session_access,
    get_request_actor,
    require_staff,
)
from app.core.uploads import read_upload_limited
from app.db.session import get_db

logger = logging.getLogger(__name__)
from app.models.candidate_evaluation import CandidateEvaluation
from app.models.expert_annotation import ExpertAnnotation
from app.models.interview_evidence_summary import InterviewEvidenceSummary
from app.models.interview_gaze_report import InterviewGazeReport
from app.models.interview_review import InterviewReview
from app.models.interview_session import InterviewSession
from app.models.interview_turn import InterviewTurn
from app.models.user_data import User
from app.schemas.interview import (
    ContextExtractionMetadata,
    CandidateEvaluationRequest,
    CandidateEvaluationResponse,
    CandidateRubricScores,
    ExpertAnnotationRequest,
    ExpertAnnotationResponse,
    ExpertConsensusResponse,
    InterviewAnswerRequest,
    InterviewContextRequest,
    InterviewContextResponse,
    InterviewEvidenceSummaryResponse,
    InterviewGazeEventPayload,
    InterviewGazeReportRequest,
    InterviewGazeReportResponse,
    InterviewQuestionCandidateResponse,
    InterviewQuestionResponse,
    InterviewReviewRequest,
    InterviewReviewResponse,
    InterviewSessionCreateRequest,
    InterviewSessionResponse,
    InterviewTurnResponse,
    RealtimeInterviewModelStatusResponse,
    StoredInterviewOptionsResponse,
    StoredInterviewSessionCreateRequest,
    SyntheticInterviewSessionCreateRequest,
)
from app.research.rubrics import CANDIDATE_EVALUATION_RUBRIC, QUESTION_QUALITY_RUBRIC
from app.services.evaluation_service import CandidateEvaluationService, ExpertConsensusService
from app.services.interview_evidence_aggregation_service import (
    InterviewEvidenceSummaryService,
)
from app.services.interview_model_service import InterviewModelService
from app.services.interview_service import AdaptiveQuestionEngine, InterviewSessionService
from app.services.pdf_processor import CvIngestService
from app.services.stored_interview_demo_service import StoredInterviewDemoService
from app.services.synthetic_interview_context_service import SyntheticInterviewContextService


router = APIRouter()

_MAX_GAZE_SNAPSHOT_EVENTS = 12
_MAX_SNAPSHOT_DATA_LEN = 120_000


def _ensure_gaze_and_review_tables(db: Session) -> None:
    """No-op on PostgreSQL (managed by Alembic); prevents per-request ACCESS EXCLUSIVE locks."""
    try:
        bind = db.get_bind()
        if bind is not None and bind.dialect.name == "sqlite":
            InterviewGazeReport.__table__.create(bind=bind, checkfirst=True)
            InterviewReview.__table__.create(bind=bind, checkfirst=True)
    except Exception:
        pass


def _assert_hr_session_job_access(db: Session, session, actor: RequestActor) -> None:
    if actor.role.upper() != "HR":
        return
    if actor.user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Không thể xác minh quyền sở hữu tin tuyển dụng của HR.",
        )
    source_job_id = getattr(session, "source_job_id", None)
    if not source_job_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn chỉ được truy cập phiên phỏng vấn thuộc tin tuyển dụng do mình tạo.",
        )
    from app.models.job import Job

    job = db.query(Job).filter(Job.job_id == source_job_id).first()
    if not job or getattr(job, "created_by_user_id", None) != actor.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn chỉ được truy cập phiên phỏng vấn thuộc tin tuyển dụng do mình tạo.",
        )


def _load_reviews_map(db: Session, session_ids: list[str]) -> dict[str, InterviewReview]:
    if not session_ids:
        return {}
    try:
        rows = (
            db.query(InterviewReview)
            .filter(InterviewReview.session_id.in_(session_ids))
            .all()
        )
        return {row.session_id: row for row in rows}
    except SQLAlchemyError:
        db.rollback()
        return {}


def _load_users_map(db: Session, user_ids: list[int | None]) -> dict[int, User]:
    clean_ids = sorted({uid for uid in user_ids if isinstance(uid, int) and uid > 0})
    if not clean_ids:
        return {}
    try:
        rows = db.query(User).filter(User.user_id.in_(clean_ids)).all()
        return {row.user_id: row for row in rows}
    except SQLAlchemyError:
        db.rollback()
        return {}


def _review_response(review, session_id: str) -> InterviewReviewResponse | None:
    if not review:
        return None
    return InterviewReviewResponse(
        review_id=getattr(review, "review_id", None),
        session_id=session_id,
        shortlisted=bool(getattr(review, "shortlisted", False)),
        decision=str(getattr(review, "decision", "pending") or "pending"),
        hr_notes=getattr(review, "hr_notes", None),
        override_score=getattr(review, "override_score", None),
        override_reason=getattr(review, "override_reason", None),
        reviewed_by_user_id=getattr(review, "reviewed_by_user_id", None),
        reviewed_by_email=getattr(review, "reviewed_by_email", None),
        updated_at=getattr(review, "updated_at", None),
    )


def _gaze_response(report: InterviewGazeReport) -> InterviewGazeReportResponse:
    events = [
        InterviewGazeEventPayload(**item)
        for item in (report.gaze_events_json or [])
        if isinstance(item, dict) and item.get("timestamp")
    ]
    return InterviewGazeReportResponse(
        report_id=report.report_id,
        session_id=report.session_id,
        total_frames=report.total_frames,
        face_frames=report.face_frames,
        duration_sec=report.duration_sec,
        camera_active=bool(report.camera_active),
        face_presence_pct=report.face_presence_pct,
        gaze_center_pct=report.gaze_center_pct,
        gaze_left_pct=report.gaze_left_pct,
        gaze_right_pct=report.gaze_right_pct,
        gaze_away_pct=report.gaze_away_pct,
        gaze_events=events,
        gaze_timeline=list(report.gaze_timeline_json or []),
        integrity_score=getattr(report, "integrity_score", None),
        integrity_rank=getattr(report, "integrity_rank", None),
        integrity_summary=getattr(report, "integrity_summary_json", None),
        created_at=report.created_at,
        updated_at=report.updated_at,
    )


def _session_response(
    session,
    *,
    include_candidates: bool = True,
    review=None,
    user=None,
    job=None,
) -> InterviewSessionResponse:
    turns = []
    for turn in session.turns:
        raw_candidates = (
            (getattr(turn, "question_candidates_json", None) or [])
            if include_candidates
            else []
        )
        candidate_items = [
            InterviewQuestionCandidateResponse(
                provider_name=item.get("provider"),
                model_name=item.get("model_name"),
                question=str(item.get("question") or ""),
                criterion=item.get("criterion"),
                question_type=item.get("question_type"),
                difficulty=item.get("difficulty"),
                pairwise_utility=item.get("pairwise_utility"),
                selected=bool(item.get("selected", False)),
                generation_latency_ms=int(
                    item.get("generation_latency_ms") or 0
                ),
            )
            for item in raw_candidates
            if item.get("question")
        ]
        selected_raw = next(
            (
                item
                for item in raw_candidates
                if isinstance(item, dict) and item.get("selected")
            ),
            next(
                (
                    item
                    for item in raw_candidates
                    if isinstance(item, dict) and item.get("status") == "success"
                ),
                {},
            ),
        )
        req_signals = [
            str(s).strip()
            for s in (selected_raw.get("required_signals") or [])
            if str(s).strip()
        ]
        bon_signals = [
            str(s).strip()
            for s in (selected_raw.get("bonus_signals") or [])
            if str(s).strip()
        ]
        turns.append(
            InterviewTurnResponse(
                turn_index=turn.turn_index,
                stage=turn.stage,
                criterion=getattr(turn, "criterion", None)
                or selected_raw.get("criterion"),
                expected_signal=getattr(turn, "expected_signal", None)
                or selected_raw.get("expected_signal"),
                question_type=selected_raw.get("question_type"),
                difficulty=selected_raw.get("difficulty"),
                required_signals=req_signals,
                bonus_signals=bon_signals,
                question=turn.question_text,
                answer=turn.answer_text,
                answer_word_count=getattr(turn, "answer_word_count", None),
                question_source=turn.question_source,
                provider_name=getattr(turn, "provider_name", None),
                model_name=turn.model_name,
                generation_latency_ms=turn.generation_latency_ms,
                question_candidate_count=len(candidate_items) or 1,
                question_candidates=candidate_items,
                selected_question_score=getattr(turn, "selected_question_score", None),
                question_ranker_version=getattr(turn, "question_ranker_version", None),
                question_selection_latency_ms=getattr(
                    turn, "question_selection_latency_ms", 0
                ),
                answer_evidence=getattr(turn, "answer_scores_json", None),
                answer_scorer_version=getattr(turn, "answer_scorer_version", None),
                answer_scoring_latency_ms=getattr(
                    turn, "answer_scoring_latency_ms", 0
                ),
                created_at=turn.created_at,
                answered_at=turn.answered_at,
            )
        )
    active_turn = next(
        (turn for turn in turns if turn.turn_index == session.current_turn_index and turn.answer is None),
        None,
    )
    current_question = None
    if active_turn:
        current_question = InterviewQuestionResponse(
            turn_index=active_turn.turn_index,
            stage=active_turn.stage,
            question=active_turn.question,
        )
    return InterviewSessionResponse(
        session_id=session.session_id,
        user_id=getattr(session, "user_id", None),
        candidate_name=getattr(user, "name", None) if user else None,
        candidate_email=getattr(user, "email", None) if user else None,
        status=session.status,
        language=session.language,
        max_questions=session.max_questions,
        interview_time_limit_sec=(getattr(job, "interview_time_limit_sec", None) or 120) if job else 120,
        gaze_tracking_enabled=bool(getattr(job, "gaze_tracking_enabled", True)) if job else True,
        current_stage=session.current_stage,
        allow_external_ai=session.allow_external_ai,
        research_consent=session.research_consent,
        context_source=getattr(session, "context_source", "user_supplied"),
        source_cv_id=getattr(session, "source_cv_id", None),
        source_job_id=getattr(session, "source_job_id", None),
        cv_profile_json=getattr(session, "cv_profile_json", None),
        job_profile_json=getattr(session, "job_profile_json", None),
        current_question=current_question,
        turns=turns,
        review=_review_response(review, session.session_id),
        created_at=session.created_at,
        completed_at=session.completed_at,
    )


def _evaluation_response(evaluation) -> CandidateEvaluationResponse:
    return CandidateEvaluationResponse(
        evaluation_id=evaluation.evaluation_id,
        session_id=evaluation.session_id,
        provider=evaluation.provider,
        model_name=evaluation.model_name,
        prompt_version=evaluation.prompt_version,
        scores=CandidateRubricScores(**evaluation.scores_json),
        evidence=evaluation.evidence_json,
        overall_explanation=evaluation.overall_explanation,
        latency_ms=evaluation.latency_ms,
        created_at=evaluation.created_at,
    )


def _evidence_summary_response(summary) -> InterviewEvidenceSummaryResponse:
    return InterviewEvidenceSummaryResponse(
        summary_id=summary.summary_id,
        session_id=summary.session_id,
        aggregator_version=summary.aggregator_version,
        status=summary.status,
        competencies=summary.competency_scores_json,
        evidence=summary.evidence_json,
        flags=summary.flags_json,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
    )


def _annotation_response(annotation) -> ExpertAnnotationResponse:
    return ExpertAnnotationResponse(
        annotation_id=annotation.annotation_id,
        session_id=annotation.session_id,
        expert_id=annotation.expert_id,
        rubric_version=annotation.rubric_version,
        scores=CandidateRubricScores(**annotation.scores_json),
        notes=annotation.notes,
        created_at=annotation.created_at,
        updated_at=annotation.updated_at,
    )


def _resolve_bound_user_id(actor: RequestActor, requested_user_id: int | None) -> int | None:
    if not actor.is_staff:
        if actor.user_id is None and requested_user_id is not None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn không thể tạo phiên phỏng vấn cho tài khoản khác.",
            )
        return actor.user_id
    return requested_user_id if requested_user_id is not None else actor.user_id


@router.get("/rubrics")
def get_research_rubrics() -> dict:
    return {
        "question_quality": QUESTION_QUALITY_RUBRIC,
        "candidate_evaluation": CANDIDATE_EVALUATION_RUBRIC,
    }


@router.get(
    "/realtime-models/status",
    response_model=RealtimeInterviewModelStatusResponse,
)
def get_realtime_model_status(
    _: RequestActor = Depends(require_staff),
) -> RealtimeInterviewModelStatusResponse:
    return RealtimeInterviewModelStatusResponse(**InterviewModelService.status())


@router.post(
    "/sessions/upload",
    response_model=InterviewSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_session_from_upload(
    cv_file: UploadFile | None = File(default=None),
    cv_id: int | None = Form(default=None),
    cv_text: str | None = Form(default=None),
    job_id: int | None = Form(default=None),
    jd_file: UploadFile | None = File(default=None),
    jd_text: str | None = Form(default=None),
    job_title: str | None = Form(default=None),
    job_company: str | None = Form(default=None),
    language: str = Form(default="vi"),
    max_questions: int = Form(default=5, ge=1, le=20),
    allow_external_ai: bool = Form(default=True),
    user_id: int | None = Form(default=None),
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewSessionResponse:
    normalized_language = (language or "vi").strip().lower()
    if normalized_language not in {"vi", "en"}:
        raise HTTPException(status_code=400, detail="Ngôn ngữ phỏng vấn chỉ hỗ trợ Tiếng Việt hoặc Tiếng Anh.")

    bound_uid = _resolve_bound_user_id(actor, user_id)
    cv_bytes = await read_upload_limited(cv_file) if (cv_file and cv_file.filename) else None
    jd_bytes = await read_upload_limited(jd_file) if (jd_file and jd_file.filename) else None

    def _run_upload_session() -> InterviewSessionResponse:
        final_cv_text = ""
        if cv_file and cv_file.filename and cv_bytes is not None:
            final_cv_text = CvIngestService.extract_text_from_file(
                cv_file.filename, cv_file.content_type, cv_bytes
            )
        elif cv_text and len(cv_text.strip()) >= 30:
            final_cv_text = cv_text.strip()
        elif cv_id:
            from app.models.cv import CV

            cv_row = db.query(CV).filter(CV.cv_id == cv_id).first()
            if cv_row:
                if not actor.is_staff and getattr(cv_row, "user_user_id", None) != actor.user_id:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Bạn không có quyền sử dụng hồ sơ CV của người khác.",
                    )
                final_cv_text, _ = StoredInterviewDemoService.load_cv_text(db, cv_row)

        if not final_cv_text or len(final_cv_text) < 30:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng tải lên tệp CV (PDF, DOCX, TXT) hoặc chọn một hồ sơ hợp lệ.",
            )

        final_jd_text = ""
        job_row = None
        resolved_job_title = (job_title or "").strip() or None
        resolved_job_company = (job_company or "").strip() or None
        effective_max_questions = max_questions

        if jd_file and jd_file.filename and jd_bytes is not None:
            final_jd_text = CvIngestService.extract_text_from_file(
                jd_file.filename, jd_file.content_type, jd_bytes
            )
        elif jd_text and len(jd_text.strip()) >= 30:
            final_jd_text = jd_text.strip()
        elif job_id:
            from app.models.job import Job

            job_row = db.query(Job).filter(Job.job_id == job_id).first()
            if job_row:
                final_jd_text = StoredInterviewDemoService.build_job_text(job_row)
                resolved_job_title = job_row.title
                if job_row.company:
                    resolved_job_company = job_row.company.name
                if getattr(job_row, "interview_max_questions", None):
                    effective_max_questions = int(job_row.interview_max_questions)
                if actor.role.upper() == "CANDIDATE" and bound_uid:
                    existing_active = (
                        db.query(InterviewSession)
                        .filter(
                            InterviewSession.user_id == bound_uid,
                            InterviewSession.source_job_id == job_id,
                            InterviewSession.status == "active",
                        )
                        .order_by(InterviewSession.created_at.desc())
                        .first()
                    )
                    if existing_active:
                        return _session_response(existing_active, job=job_row)
                    max_att = int(getattr(job_row, "max_attempts", 0) or 0)
                    if max_att > 0:
                        attempt_count = (
                            db.query(InterviewSession)
                            .filter(
                                InterviewSession.user_id == bound_uid,
                                InterviewSession.source_job_id == job_id,
                            )
                            .count()
                        )
                        if attempt_count >= max_att:
                            raise HTTPException(
                                status_code=status.HTTP_403_FORBIDDEN,
                                detail=f"Bạn đã sử dụng hết số lượt phỏng vấn cho phép ({attempt_count}/{max_att}) cho vị trí này.",
                            )

        if not final_jd_text or len(final_jd_text) < 30:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng chọn vị trí tuyển dụng hoặc nhập/tải lên mô tả công việc.",
            )

        try:
            session = InterviewSessionService.create(
                db=db,
                cv_text=final_cv_text,
                jd_text=final_jd_text,
                language=normalized_language,
                max_questions=effective_max_questions,
                allow_external_ai=allow_external_ai,
                research_consent=False,
                user_id=bound_uid,
                context_source="stored_job" if job_id else "user_upload",
                source_cv_id=cv_id,
                source_job_id=job_id,
                job_title=resolved_job_title,
                job_company=resolved_job_company,
            )
        except ValueError as exc:
            db.rollback()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Failed to create upload interview session: %s", exc)
            raise HTTPException(
                status_code=500, detail="Không thể khởi tạo phiên phỏng vấn lúc này. Vui lòng thử lại sau."
            ) from exc

        return _session_response(session, job=job_row)

    try:
        return await run_in_threadpool(_run_upload_session)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/sessions",
    response_model=InterviewSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_interview_session(
    payload: InterviewSessionCreateRequest,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewSessionResponse:
    bound_uid = _resolve_bound_user_id(actor, payload.user_id)
    try:
        session = InterviewSessionService.create(
            db=db,
            cv_text=payload.cv_text,
            jd_text=payload.jd_text,
            language=payload.language,
            max_questions=payload.max_questions,
            allow_external_ai=payload.allow_external_ai,
            research_consent=payload.research_consent,
            user_id=bound_uid,
        )
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to create interview session: %s", exc)
        raise HTTPException(
            status_code=500, detail="Không thể khởi tạo phiên phỏng vấn lúc này. Vui lòng thử lại sau."
        ) from exc
    return _session_response(session)


@router.post(
    "/sessions/files",
    response_model=InterviewSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_interview_session_from_cv_file(
    cv_file: UploadFile = File(..., description="CV: PDF, DOCX, TXT, or MD"),
    jd_text: str = Form(..., min_length=30),
    language: str = Form(default="vi"),
    max_questions: int = Form(default=8, ge=1, le=20),
    allow_external_ai: bool = Form(default=True),
    research_consent: bool = Form(default=False),
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewSessionResponse:
    normalized_language = language.strip().lower()
    if normalized_language not in {"vi", "en"}:
        raise HTTPException(status_code=400, detail="Ngôn ngữ phỏng vấn chỉ hỗ trợ Tiếng Việt hoặc Tiếng Anh.")

    cv_bytes = await read_upload_limited(cv_file)

    def _run_create_from_file() -> InterviewSessionResponse:
        try:
            cv_text = CvIngestService.extract_text_from_file(
                cv_file.filename or "cv",
                cv_file.content_type,
                cv_bytes,
            )
            session = InterviewSessionService.create(
                db=db,
                cv_text=cv_text,
                jd_text=jd_text,
                language=normalized_language,
                max_questions=max_questions,
                allow_external_ai=allow_external_ai,
                research_consent=research_consent,
                user_id=actor.user_id,
            )
        except ValueError as exc:
            db.rollback()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Failed to create interview session from file: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Không thể khởi tạo phiên phỏng vấn lúc này. Vui lòng thử lại sau.",
            ) from exc
        except Exception as exc:
            db.rollback()
            logger.error("Failed to read CV file: %s", exc)
            raise HTTPException(
                status_code=500, detail="Không thể đọc tệp CV. Vui lòng kiểm tra lại định dạng tệp."
            ) from exc
        return _session_response(session)

    return await run_in_threadpool(_run_create_from_file)


@router.post(
    "/synthetic-sessions",
    response_model=InterviewSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_synthetic_interview_session(
    payload: SyntheticInterviewSessionCreateRequest,
    _: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
) -> InterviewSessionResponse:
    context = SyntheticInterviewContextService.generate(
        payload.seed,
        payload.role,
        payload.level,
    )
    try:
        session = InterviewSessionService.create(
            db=db,
            cv_text=context.cv_text,
            jd_text=context.jd_text,
            language=payload.language,
            max_questions=payload.max_questions,
            allow_external_ai=payload.allow_external_ai,
            research_consent=False,
            context_source="synthetic",
        )
    except (ValueError, SQLAlchemyError) as exc:
        db.rollback()
        logger.error("Failed to create synthetic interview session: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Không thể tạo phiên phỏng vấn mẫu lúc này.",
        ) from exc
    return _session_response(session)


@router.get("/sessions", response_model=list[InterviewSessionResponse])
def list_all_sessions(
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
) -> list[InterviewSessionResponse]:
    owned_job_ids: set[int] | None = None
    if actor.role.upper() == "HR":
        if actor.user_id is None:
            return []
        from app.models.job import Job

        owned_job_ids = {
            row[0]
            for row in db.query(Job.job_id)
            .filter(Job.created_by_user_id == actor.user_id)
            .all()
        }
    sessions = InterviewSessionService.list_all(
        db, limit=limit, offset=offset, source_job_ids=owned_job_ids
    )
    reviews_map = _load_reviews_map(db, [s.session_id for s in sessions])
    users_map = _load_users_map(db, [getattr(s, "user_id", None) for s in sessions])
    return [
        _session_response(
            s,
            include_candidates=False,
            review=reviews_map.get(s.session_id),
            user=users_map.get(getattr(s, "user_id", None)),
        )
        for s in sessions
    ]


@router.get("/users/{user_id}/sessions", response_model=list[InterviewSessionResponse])
def list_user_sessions(
    user_id: int,
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> list[InterviewSessionResponse]:
    if not actor.is_staff and actor.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn chỉ được xem danh sách phiên phỏng vấn của chính mình.",
        )
    owned_job_ids: set[int] | None = None
    if actor.role.upper() == "HR":
        if actor.user_id is None:
            return []
        from app.models.job import Job

        owned_job_ids = {
            row[0]
            for row in db.query(Job.job_id)
            .filter(Job.created_by_user_id == actor.user_id)
            .all()
        }
    sessions = InterviewSessionService.list_for_user(
        db, user_id, limit=limit, offset=offset, source_job_ids=owned_job_ids
    )
    reviews_map = _load_reviews_map(db, [s.session_id for s in sessions])
    users_map = _load_users_map(db, [user_id])
    owner = users_map.get(user_id)
    return [
        _session_response(
            s,
            include_candidates=False,
            review=reviews_map.get(s.session_id),
            user=owner,
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=InterviewSessionResponse)
def get_interview_session(
    session_id: str,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewSessionResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)
    reviews_map = _load_reviews_map(db, [session.session_id])
    users_map = _load_users_map(db, [getattr(session, "user_id", None)])
    job_obj = None
    if getattr(session, "source_job_id", None):
        from app.models.job import Job

        job_obj = db.query(Job).filter(Job.job_id == session.source_job_id).first()
    return _session_response(
        session,
        review=reviews_map.get(session.session_id),
        user=users_map.get(getattr(session, "user_id", None)),
        job=job_obj,
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_200_OK)
def delete_interview_session(
    session_id: str,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> dict:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)

    try:
        for child_model in (
            InterviewEvidenceSummary,
            InterviewGazeReport,
            InterviewReview,
            CandidateEvaluation,
            ExpertAnnotation,
            InterviewTurn,
        ):
            try:
                with db.begin_nested():
                    db.query(child_model).filter(
                        child_model.session_id == session_id
                    ).delete(synchronize_session=False)
            except SQLAlchemyError:
                pass
        db.query(InterviewSession).filter(
            InterviewSession.session_id == session_id
        ).delete(synchronize_session=False)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to delete interview session %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500, detail="Không thể xóa phiên phỏng vấn lúc này. Vui lòng thử lại sau."
        ) from exc
    return {"status": "deleted", "session_id": session_id}


@router.post("/sessions/{session_id}/answers", response_model=InterviewSessionResponse)
def submit_interview_answer(
    session_id: str,
    payload: InterviewAnswerRequest,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewSessionResponse:
    existing = InterviewSessionService.get(db, session_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(existing, actor)
    _assert_hr_session_job_access(db, existing, actor)

    try:
        session = InterviewSessionService.submit_answer(
            db, session_id, payload.answer, turn_index=payload.turn_index
        )
    except ValueError as exc:
        db.rollback()
        status_code = 404 if "not found" in str(exc).lower() else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save interview answer for %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500, detail="Không thể lưu câu trả lời lúc này. Vui lòng thử lại."
        ) from exc
    return _session_response(session)


# ============================================================================
# Eye-Gaze Persistence Endpoints
# ============================================================================


@router.put("/sessions/{session_id}/gaze", response_model=InterviewGazeReportResponse)
def upsert_session_gaze_report(
    session_id: str,
    payload: InterviewGazeReportRequest,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewGazeReportResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)

    sanitized_events: list[dict] = []
    snapshot_count = 0
    for ev in payload.gaze_events[:60]:
        ev_dict = ev.model_dump(mode="json")
        has_storage_media = bool(ev_dict.get("clip_path") or ev_dict.get("thumbnail_path"))
        snap = ev_dict.get("snapshot")
        if has_storage_media:
            # Drop inline base64 snapshot once violation clip/thumbnail is stored on Supabase Storage.
            ev_dict["snapshot"] = None
        elif snap:
            if snapshot_count >= _MAX_GAZE_SNAPSHOT_EVENTS or len(snap) > _MAX_SNAPSHOT_DATA_LEN:
                ev_dict["snapshot"] = None
            else:
                snapshot_count += 1
        sanitized_events.append(ev_dict)

    now = datetime.now(timezone.utc)
    try:
        report = (
            db.query(InterviewGazeReport)
            .filter(InterviewGazeReport.session_id == session_id)
            .first()
        )
        existing_is_empty_stub = (
            report is not None
            and not bool(report.camera_active)
            and int(report.total_frames or 0) == 0
            and int(report.face_frames or 0) == 0
            and not (report.gaze_events_json or [])
        )
        incoming_has_data = (
            bool(payload.camera_active)
            or int(payload.total_frames or 0) > 0
            or int(payload.face_frames or 0) > 0
            or bool(sanitized_events)
        )
        if (
            report is not None
            and not actor.is_staff
            and session.status == "completed"
            and not (existing_is_empty_stub and incoming_has_data)
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Báo cáo hướng nhìn của phiên đã hoàn thành không thể ghi đè.",
            )
        if report is None:
            report = InterviewGazeReport(
                session_id=session_id,
                created_at=now,
            )
            db.add(report)

        report.total_frames = payload.total_frames
        report.face_frames = payload.face_frames
        report.duration_sec = payload.duration_sec
        report.camera_active = payload.camera_active
        report.face_presence_pct = payload.face_presence_pct
        report.gaze_center_pct = payload.gaze_center_pct
        report.gaze_left_pct = payload.gaze_left_pct
        report.gaze_right_pct = payload.gaze_right_pct
        report.gaze_away_pct = payload.gaze_away_pct
        report.gaze_events_json = sanitized_events
        report.gaze_timeline_json = payload.gaze_timeline[:300]
        report.integrity_score = payload.integrity_score
        report.integrity_rank = payload.integrity_rank
        report.integrity_summary_json = payload.integrity_summary
        report.updated_at = now
        db.commit()
        db.refresh(report)
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save gaze report for %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500, detail="Không thể lưu báo cáo theo dõi hướng nhìn lúc này."
        ) from exc
    return _gaze_response(report)


@router.get("/sessions/{session_id}/gaze", response_model=InterviewGazeReportResponse)
def get_session_gaze_report(
    session_id: str,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewGazeReportResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)

    report = (
        db.query(InterviewGazeReport)
        .filter(InterviewGazeReport.session_id == session_id)
        .first()
    )
    if not report:
        raise HTTPException(status_code=404, detail="Không tìm thấy báo cáo theo dõi hướng nhìn cho phiên này.")
    return _gaze_response(report)


# ============================================================================
# HR Review / Shortlist Endpoints (Admin & Recruiter)
# ============================================================================


@router.get("/sessions/{session_id}/review", response_model=InterviewReviewResponse)
def get_session_review(
    session_id: str,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
) -> InterviewReviewResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    _assert_hr_session_job_access(db, session, actor)
    review = (
        db.query(InterviewReview)
        .filter(InterviewReview.session_id == session_id)
        .first()
    )
    if not review:
        return InterviewReviewResponse(
            session_id=session_id,
            shortlisted=False,
            decision="pending",
            hr_notes=None,
        )
    return _review_response(review, session_id)


@router.put("/sessions/{session_id}/review", response_model=InterviewReviewResponse)
def upsert_session_review(
    session_id: str,
    payload: InterviewReviewRequest,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
) -> InterviewReviewResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)

    now = datetime.now(timezone.utc)
    try:
        review = (
            db.query(InterviewReview)
            .filter(InterviewReview.session_id == session_id)
            .first()
        )
        if review is None:
            review = InterviewReview(
                session_id=session_id,
                shortlisted=False,
                decision="pending",
                created_at=now,
            )
            db.add(review)

        if payload.shortlisted is not None:
            review.shortlisted = payload.shortlisted
            if payload.decision is None:
                if payload.shortlisted and review.decision == "pending":
                    review.decision = "shortlisted"
                elif not payload.shortlisted and review.decision == "shortlisted":
                    review.decision = "pending"

        if payload.decision is not None:
            review.decision = payload.decision
            if payload.shortlisted is None and payload.decision == "shortlisted":
                review.shortlisted = True

        if payload.hr_notes is not None:
            review.hr_notes = payload.hr_notes.strip() or None
        if "override_score" in payload.model_fields_set:
            review.override_score = payload.override_score
        if payload.override_reason is not None:
            review.override_reason = payload.override_reason.strip() or None

        review.reviewed_by_user_id = actor.user_id
        review.reviewed_by_email = actor.email or None
        review.updated_at = now
        db.commit()
        db.refresh(review)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save HR review for %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500, detail="Không thể lưu đánh giá tuyển dụng lúc này. Vui lòng thử lại sau."
        ) from exc
    return _review_response(review, session_id)


# ============================================================================
# Evidence Summary, Evaluations, Expert Annotations, Context Extraction
# ============================================================================


@router.post(
    "/sessions/{session_id}/evidence-summary",
    response_model=InterviewEvidenceSummaryResponse,
)
def create_interview_evidence_summary(
    session_id: str,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewEvidenceSummaryResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)
    try:
        summary = InterviewEvidenceSummaryService.create_or_update(db, session)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to aggregate interview evidence for %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500,
            detail="Không thể tổng hợp bằng chứng phỏng vấn lúc này.",
        ) from exc
    return _evidence_summary_response(summary)


@router.get(
    "/sessions/{session_id}/evidence-summary",
    response_model=InterviewEvidenceSummaryResponse,
)
def get_interview_evidence_summary(
    session_id: str,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewEvidenceSummaryResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)
    summary = InterviewEvidenceSummaryService.get(db, session_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Không tìm thấy bảng tổng hợp bằng chứng phỏng vấn.")
    return _evidence_summary_response(summary)


@router.post(
    "/sessions/{session_id}/evaluations",
    response_model=CandidateEvaluationResponse,
    status_code=status.HTTP_201_CREATED,
)
def evaluate_candidate(
    session_id: str,
    payload: CandidateEvaluationRequest,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> CandidateEvaluationResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)
    try:
        evaluation = CandidateEvaluationService.create(db, session_id, payload.model_name)
    except ValueError as exc:
        db.rollback()
        status_code = 404 if "not found" in str(exc).lower() else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except RuntimeError as exc:
        db.rollback()
        logger.error("Evaluation runtime error for %s: %s", session_id, exc)
        raise HTTPException(status_code=502, detail="Dịch vụ chấm điểm AI tạm thời gián đoạn. Vui lòng thử lại sau.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save candidate evaluation for %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500, detail="Không thể lưu kết quả đánh giá ứng viên lúc này."
        ) from exc
    return _evaluation_response(evaluation)


@router.get(
    "/sessions/{session_id}/evaluations",
    response_model=list[CandidateEvaluationResponse],
)
def list_candidate_evaluations(
    session_id: str,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> list[CandidateEvaluationResponse]:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    assert_session_access(session, actor)
    _assert_hr_session_job_access(db, session, actor)
    _ensure_gaze_and_review_tables(db)
    return [
        _evaluation_response(item)
        for item in CandidateEvaluationService.list_for_session(db, session_id)
    ]


@router.post(
    "/sessions/{session_id}/expert-annotations",
    response_model=ExpertAnnotationResponse,
)
def save_expert_annotation(
    session_id: str,
    payload: ExpertAnnotationRequest,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
) -> ExpertAnnotationResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    _assert_hr_session_job_access(db, session, actor)
    try:
        annotation = ExpertConsensusService.create_annotation(
            db,
            session_id,
            payload.expert_id,
            payload.scores.model_dump(mode="json"),
            payload.notes,
        )
    except ValueError as exc:
        db.rollback()
        status_code = 404 if "not found" in str(exc).lower() else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save expert annotation for %s: %s", session_id, exc)
        raise HTTPException(
            status_code=500, detail="Không thể lưu ghi chú chuyên gia lúc này."
        ) from exc
    return _annotation_response(annotation)


@router.get(
    "/sessions/{session_id}/expert-consensus",
    response_model=ExpertConsensusResponse,
)
def get_expert_consensus(
    session_id: str,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
) -> ExpertConsensusResponse:
    session = InterviewSessionService.get(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên phỏng vấn.")
    _assert_hr_session_job_access(db, session, actor)
    annotations = ExpertConsensusService.list_annotations(db, session_id)
    result = ExpertConsensusService.consensus_from_annotations(annotations)
    return ExpertConsensusResponse(session_id=session_id, **result)


def _extract_context(
    db: Session,
    cv_text: str,
    jd_text: str,
    jd_filename: str | None = None,
    allow_external_ai: bool = False,
) -> InterviewContextResponse:
    try:
        extraction_cv = (
            AdaptiveQuestionEngine.redact_personal_data(cv_text)
            if allow_external_ai
            else cv_text
        )
        extraction_jd = (
            AdaptiveQuestionEngine.redact_personal_data(jd_text)
            if allow_external_ai
            else jd_text
        )
        cv_profile = CvIngestService.extract_profile(
            db, extraction_cv, use_ai=allow_external_ai
        )
        job_profile = CvIngestService.build_uploaded_job_context(
            db,
            extraction_jd,
            jd_filename,
            use_ai=allow_external_ai,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return InterviewContextResponse(
        cv_profile=cv_profile,
        job_profile=job_profile,
        metadata=ContextExtractionMetadata(
            cv_character_count=len(cv_text),
            jd_character_count=len(jd_text),
        ),
    )


@router.post("/extract-context", response_model=InterviewContextResponse)
def extract_interview_context(
    payload: InterviewContextRequest,
    _: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewContextResponse:
    """Extract CV and JD independently without computing a match score."""
    return _extract_context(
        db,
        payload.cv_text,
        payload.jd_text,
        allow_external_ai=payload.allow_external_ai,
    )


@router.post("/extract-context-files", response_model=InterviewContextResponse)
async def extract_interview_context_files(
    cv_file: UploadFile = File(..., description="CV: PDF, DOCX, TXT, or MD"),
    jd_file: UploadFile = File(..., description="JD: PDF, DOCX, TXT, MD, PNG, JPG, or WebP"),
    allow_external_ai: bool = Form(default=False),
    _: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
) -> InterviewContextResponse:
    """Read uploaded CV/JD files and return structured interview context only."""
    cv_bytes = await read_upload_limited(cv_file)
    jd_bytes = await read_upload_limited(jd_file)

    def _run_extract() -> InterviewContextResponse:
        try:
            cv_text = CvIngestService.extract_text_from_file(
                cv_file.filename or "cv",
                cv_file.content_type,
                cv_bytes,
            )
            jd_text = CvIngestService.extract_text_from_job_file(
                jd_file.filename or "jd",
                jd_file.content_type,
                jd_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Failed to read uploaded context files: %s", exc)
            raise HTTPException(
                status_code=500, detail="Không thể đọc tệp tải lên. Vui lòng kiểm tra lại định dạng tệp."
            ) from exc

        return _extract_context(db, cv_text, jd_text, jd_file.filename, allow_external_ai)

    return await run_in_threadpool(_run_extract)
