import logging
import re
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload, selectinload
from starlette.concurrency import run_in_threadpool

from app.core.auth import RequestActor, get_request_actor, require_staff
from app.core.uploads import read_upload_limited
from app.db.session import get_db

logger = logging.getLogger(__name__)
from app.models.company import Company
from app.models.interview_gaze_report import InterviewGazeReport
from app.models.interview_review import InterviewReview
from app.models.interview_session import InterviewSession
from app.models.job import Currency, Job, JobLevel, JobStatus
from app.models.job_skill import JobSkill
from app.models.skill import Skill
from app.models.user_data import User
from app.services.crawler_service import CrawlerService
from app.services.pdf_processor import CvIngestService

router = APIRouter()
_job_columns_ensured = False


def _ensure_job_columns(db: Session) -> None:
    """No-op on production PostgreSQL (managed via Alembic); avoids ACCESS EXCLUSIVE locks."""
    global _job_columns_ensured
    if _job_columns_ensured:
        return
    _job_columns_ensured = True


def _assert_job_ownership(job: Job, actor: RequestActor) -> None:
    if actor.role.upper() == "HR":
        if actor.user_id is None or job.created_by_user_id != actor.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bạn chỉ có quyền thao tác trên tin tuyển dụng do mình tạo.",
            )


class CrawlBatchRequest(BaseModel):
    urls: List[str] = Field(default_factory=list)
    urls_text: str | None = Field(
        default=None,
        description="Danh sach URL dang text, moi dong 1 link hoac tach bang dau phay/cham phay",
    )


class JobCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    company_name: str = Field(default="PrepHire Partner", min_length=1, max_length=255)
    location: Optional[str] = Field(default="Việt Nam", max_length=255)
    level: Optional[str] = Field(default="mid")
    employment_type: Optional[str] = Field(default="Full-time", max_length=50)
    salary_min: Optional[int] = Field(default=None, ge=0)
    salary_max: Optional[int] = Field(default=None, ge=0)
    currency: Optional[str] = Field(default="VND")
    description: str = Field(..., min_length=20)
    role_responsibilities: Optional[str] = None
    skills_qualifications: Optional[str] = None
    benefits: Optional[str] = None
    status: str = Field(default="active")
    interview_max_questions: int = Field(default=8, ge=5, le=15)
    interview_time_limit_sec: int = Field(default=120, ge=30, le=600)
    gaze_tracking_enabled: bool = True
    max_attempts: int = Field(default=0, ge=0, le=20)


class JobUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=2, max_length=255)
    company_name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    location: Optional[str] = Field(default=None, max_length=255)
    level: Optional[str] = None
    employment_type: Optional[str] = Field(default=None, max_length=50)
    salary_min: Optional[int] = Field(default=None, ge=0)
    salary_max: Optional[int] = Field(default=None, ge=0)
    currency: Optional[str] = None
    description: Optional[str] = Field(default=None, min_length=10)
    role_responsibilities: Optional[str] = None
    skills_qualifications: Optional[str] = None
    benefits: Optional[str] = None
    status: Optional[str] = None
    interview_max_questions: Optional[int] = Field(default=None, ge=5, le=15)
    interview_time_limit_sec: Optional[int] = Field(default=None, ge=30, le=600)
    gaze_tracking_enabled: Optional[bool] = None
    max_attempts: Optional[int] = Field(default=None, ge=0, le=20)


def _parse_enum(enum_cls, value: Optional[str], default=None):
    if value is None or not str(value).strip():
        return default
    raw = str(value).strip()
    for member in enum_cls:
        if member.value.lower() == raw.lower() or member.name.lower() == raw.lower():
            return member
    raise HTTPException(
        status_code=400,
        detail="Giá trị lựa chọn không hợp lệ. Vui lòng kiểm tra lại.",
    )


def _get_or_create_company(db: Session, company_name: str, location: Optional[str] = None) -> Company:
    clean_name = company_name.strip()
    existing = (
        db.query(Company)
        .filter(func.lower(Company.name) == clean_name.lower())
        .first()
    )
    if existing:
        return existing
    company = Company(name=clean_name, location=location)
    db.add(company)
    db.flush()
    return company


def _serialize_job_summary(job: Job) -> dict:
    skills = [
        item.skill.name
        for item in (job.job_skills or [])
        if item.skill and item.skill.name
    ]
    desc_text = (job.description_clean or job.description_raw or "").strip()
    return {
        "job_id": job.job_id,
        "title": job.title,
        "company_name": job.company.name if job.company else None,
        "location": job.location,
        "level": job.level.value if job.level else None,
        "employment_type": job.employment_type,
        "salary_min": job.salary_min,
        "salary_max": job.salary_max,
        "currency": job.currency.value if job.currency else None,
        "status": job.status.value if job.status else "active",
        "skills": skills[:10],
        "description_preview": desc_text[:240] if desc_text else None,
        "source_website": job.source_site,
        "source_url": job.source_url,
        "created_at": job.scraped_at,
        "created_by_user_id": getattr(job, "created_by_user_id", None),
        "interview_max_questions": getattr(job, "interview_max_questions", 8) or 8,
        "interview_time_limit_sec": getattr(job, "interview_time_limit_sec", 120) or 120,
        "gaze_tracking_enabled": bool(getattr(job, "gaze_tracking_enabled", True)),
        "max_attempts": getattr(job, "max_attempts", 0) or 0,
    }


def _attach_extracted_skills(db: Session, job: Job, extracted_skills: list) -> None:
    """Attach extracted JobSkill rows to a newly created/uploaded Job."""
    seen: set[str] = set()
    for item in extracted_skills[:15]:
        raw_name = str(getattr(item, "name", "") or "").strip()
        if not raw_name or len(raw_name) > 100:
            continue
        key = raw_name.lower()
        if key in seen:
            continue
        seen.add(key)

        skill = (
            db.query(Skill)
            .filter(func.lower(Skill.name) == key)
            .first()
        )
        if not skill:
            skill = Skill(
                name=raw_name,
                category="technical",
                aliases=[],
                is_active=True,
            )
            db.add(skill)
            db.flush()

        importance = getattr(item, "importance", None)
        try:
            raw_imp = float(importance) if importance is not None else 2.0
        except (TypeError, ValueError):
            raw_imp = 2.0

        # DB check constraint ck_job_skills_importance_tier requires importance IN (1.0, 2.0, 3.0)
        if raw_imp in (1.0, 2.0, 3.0):
            imp_val = raw_imp
        elif raw_imp > 1.0:
            imp_val = float(max(1, min(3, round(raw_imp))))
        elif raw_imp >= 0.8:
            imp_val = 3.0
        elif raw_imp >= 0.5:
            imp_val = 2.0
        else:
            imp_val = 1.0

        db.add(
            JobSkill(
                job_job_id=job.job_id,
                skill_skill_id=skill.skill_id,
                importance=imp_val,
            )
        )


def _normalize_batch_urls(payload: CrawlBatchRequest) -> list[str]:
    candidates: list[str] = []
    candidates.extend([item.strip() for item in payload.urls if item and item.strip()])

    if payload.urls_text and payload.urls_text.strip():
        text_parts = re.split(r"[\r\n,;]+", payload.urls_text)
        candidates.extend([item.strip() for item in text_parts if item and item.strip()])

    normalized: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        if value in seen:
            continue
        seen.add(value)
        normalized.append(value)

    return normalized


@router.post("/crawl")
def crawl_job_api(
    url: str,
    _: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    try:
        job = CrawlerService.crawl_job(db, url)
        return {"status": "success", "job": job}
    except Exception as e:
        logger.error("Failed to crawl job %s: %s", url, e)
        raise HTTPException(
            status_code=500,
            detail="Không thể thu thập tin tuyển dụng lúc này. Vui lòng thử lại sau.",
        ) from e


@router.post("/crawl-batch")
def crawl_jobs_batch_api(
    payload: CrawlBatchRequest,
    _: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    urls = _normalize_batch_urls(payload)
    if not urls:
        raise HTTPException(status_code=400, detail="Danh sách đường dẫn tin tuyển dụng không được để trống.")

    try:
        results = CrawlerService.crawl_jobs(db, urls)
        success_count = len([item for item in results if item.get("status") == "success"])
        return {
            "status": "success",
            "total": len(results),
            "success": success_count,
            "failed": len(results) - success_count,
            "results": results,
        }
    except Exception as e:
        logger.error("Failed to crawl batch jobs: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Không thể thu thập danh sách tin tuyển dụng lúc này. Vui lòng thử lại sau.",
        ) from e


@router.get("/")
def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status_filter: Optional[str] = None,
    mine_only: bool = False,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
):
    query = db.query(Job).options(
        joinedload(Job.company),
        selectinload(Job.job_skills).joinedload(JobSkill.skill),
    )
    if mine_only and actor.role.upper() == "HR" and actor.user_id is not None:
        query = query.filter(Job.created_by_user_id == actor.user_id)
    if not actor.is_staff:
        query = query.filter(Job.status == JobStatus.active)
    elif status_filter:
        parsed_status = _parse_enum(JobStatus, status_filter)
        query = query.filter(Job.status == parsed_status)
    jobs = query.order_by(desc(Job.scraped_at)).offset(offset).limit(limit).all()
    return {
        "total": len(jobs),
        "jobs": [_serialize_job_summary(job) for job in jobs],
    }


@router.post("/", status_code=status.HTTP_201_CREATED)
def create_job(
    payload: JobCreateRequest,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    _ensure_job_columns(db)
    company = _get_or_create_company(db, payload.company_name, payload.location)
    now = datetime.now(timezone.utc)
    source_site = "prephire_hr" if actor.role.upper() == "HR" else "prephire_admin"
    job = Job(
        company_company_id=company.company_id,
        title=payload.title.strip(),
        level=_parse_enum(JobLevel, payload.level, default=JobLevel.mid),
        employment_type=payload.employment_type,
        location=payload.location,
        salary_min=payload.salary_min,
        salary_max=payload.salary_max,
        currency=_parse_enum(Currency, payload.currency, default=Currency.VND),
        description_raw=payload.description.strip(),
        description_clean=payload.description.strip(),
        role_responsibilities=payload.role_responsibilities,
        skills_qualifications=payload.skills_qualifications,
        benefits=payload.benefits,
        source_url=f"manual://prephire/{uuid.uuid4().hex}",
        source_site=source_site,
        posted_at=now,
        scraped_at=now,
        status=_parse_enum(JobStatus, payload.status, default=JobStatus.active),
        created_by_user_id=actor.user_id,
        interview_max_questions=payload.interview_max_questions,
        interview_time_limit_sec=payload.interview_time_limit_sec,
        gaze_tracking_enabled=payload.gaze_tracking_enabled,
        max_attempts=payload.max_attempts,
    )
    db.add(job)
    db.flush()

    # Best-effort rule-based skill extraction so Candidates see real tags & match %
    try:
        combined_text = "\n".join(
            part
            for part in (
                payload.title,
                payload.description,
                payload.role_responsibilities,
                payload.skills_qualifications,
            )
            if part
        )
        if len(combined_text.strip()) >= 30:
            ctx = CvIngestService.build_uploaded_job_context(
                db, combined_text, filename=None, use_ai=False
            )
            _attach_extracted_skills(db, job, ctx.job_skills)
    except Exception:
        pass

    db.commit()
    job = (
        db.query(Job)
        .options(
            joinedload(Job.company),
            joinedload(Job.job_skills).joinedload(JobSkill.skill),
        )
        .filter(Job.job_id == job.job_id)
        .first()
    )
    return _serialize_job_summary(job)


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_job_file(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    company_name: Optional[str] = Form(default=None),
    location: Optional[str] = Form(default=None),
    level: Optional[str] = Form(default=None),
    employment_type: Optional[str] = Form(default="Full-time"),
    status_value: str = Form(default="active", alias="status"),
    interview_max_questions: int = Form(default=8),
    interview_time_limit_sec: int = Form(default=120),
    gaze_tracking_enabled: bool = Form(default=True),
    max_attempts: int = Form(default=0),
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    """HR / Admin uploads a JD file (PDF, DOCX, TXT, MD); extracts metadata & skills into Jobs."""
    file_bytes = await read_upload_limited(file)
    try:
        extracted_text = await run_in_threadpool(
            CvIngestService.extract_text_from_file,
            file.filename or "jd.txt",
            file.content_type,
            file_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cleaned_text = CvIngestService._clean_structured_text(extracted_text)
    if len(cleaned_text) < 30:
        raise HTTPException(
            status_code=400,
            detail="Nội dung file JD quá ngắn hoặc không trích xuất được văn bản (tối thiểu 30 ký tự).",
        )

    def _build_ctx():
        try:
            return CvIngestService.build_uploaded_job_context(
                db, cleaned_text, filename=file.filename, use_ai=True
            )
        except Exception:
            return CvIngestService.build_uploaded_job_context(
                db, cleaned_text, filename=file.filename, use_ai=False
            )

    job_ctx = await run_in_threadpool(_build_ctx)

    sections = CvIngestService.extract_uploaded_job_sections(cleaned_text)
    resolved_title = (
        (title or "").strip()
        or (job_ctx.title or "").strip()
        or CvIngestService._infer_job_title(cleaned_text, file.filename)
    )[:255]
    resolved_company = (company_name or "").strip() or "PrepHire Partner"
    resolved_location = (
        (location or "").strip()
        or (job_ctx.job_location or "").strip()
        or "Việt Nam"
    )[:255]
    resolved_level_str = (level or "").strip() or (job_ctx.job_level or "mid")

    company = _get_or_create_company(db, resolved_company, resolved_location)
    now = datetime.now(timezone.utc)
    source_site = "prephire_hr" if actor.role.upper() == "HR" else "prephire_admin"

    job = Job(
        company_company_id=company.company_id,
        title=resolved_title,
        level=_parse_enum(JobLevel, resolved_level_str, default=JobLevel.mid),
        employment_type=(employment_type or "Full-time").strip()[:50],
        location=resolved_location,
        currency=Currency.VND,
        description_raw=cleaned_text,
        description_clean=cleaned_text,
        role_responsibilities=sections.get("role_responsibilities"),
        skills_qualifications=sections.get("skills_qualifications"),
        benefits=sections.get("benefits"),
        source_url=f"upload://prephire/{uuid.uuid4().hex}",
        source_site=source_site,
        posted_at=now,
        scraped_at=now,
        status=_parse_enum(JobStatus, status_value, default=JobStatus.active),
        created_by_user_id=actor.user_id,
        interview_max_questions=max(5, min(15, interview_max_questions)),
        interview_time_limit_sec=max(30, min(600, interview_time_limit_sec)),
        gaze_tracking_enabled=bool(gaze_tracking_enabled),
        max_attempts=max(0, min(20, max_attempts)),
    )
    db.add(job)
    db.flush()

    try:
        _attach_extracted_skills(db, job, job_ctx.job_skills or [])
    except Exception:
        pass

    db.commit()
    job = (
        db.query(Job)
        .options(
            joinedload(Job.company),
            joinedload(Job.job_skills).joinedload(JobSkill.skill),
        )
        .filter(Job.job_id == job.job_id)
        .first()
    )
    return _serialize_job_summary(job)


@router.patch("/{job_id}")
def update_job(
    job_id: int,
    payload: JobUpdateRequest,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    _ensure_job_columns(db)
    job = db.query(Job).options(joinedload(Job.company)).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy vị trí tuyển dụng.")
    _assert_job_ownership(job, actor)

    if payload.company_name is not None:
        company = _get_or_create_company(db, payload.company_name, payload.location or job.location)
        job.company_company_id = company.company_id
    if payload.title is not None:
        job.title = payload.title.strip()
    if payload.location is not None:
        job.location = payload.location.strip()
    if payload.level is not None:
        job.level = _parse_enum(JobLevel, payload.level)
    if payload.employment_type is not None:
        job.employment_type = payload.employment_type
    if payload.salary_min is not None:
        job.salary_min = payload.salary_min
    if payload.salary_max is not None:
        job.salary_max = payload.salary_max
    if payload.currency is not None:
        job.currency = _parse_enum(Currency, payload.currency)
    if payload.description is not None:
        job.description_raw = payload.description.strip()
        job.description_clean = payload.description.strip()
    if payload.role_responsibilities is not None:
        job.role_responsibilities = payload.role_responsibilities
    if payload.skills_qualifications is not None:
        job.skills_qualifications = payload.skills_qualifications
    if payload.benefits is not None:
        job.benefits = payload.benefits
    if payload.status is not None:
        job.status = _parse_enum(JobStatus, payload.status)
    if payload.interview_max_questions is not None:
        job.interview_max_questions = payload.interview_max_questions
    if payload.interview_time_limit_sec is not None:
        job.interview_time_limit_sec = payload.interview_time_limit_sec
    if payload.gaze_tracking_enabled is not None:
        job.gaze_tracking_enabled = payload.gaze_tracking_enabled
    if payload.max_attempts is not None:
        job.max_attempts = payload.max_attempts

    db.commit()
    db.refresh(job)
    return _serialize_job_summary(job)


@router.delete("/{job_id}")
def delete_job(
    job_id: int,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    _ensure_job_columns(db)
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy vị trí tuyển dụng.")
    _assert_job_ownership(job, actor)
    try:
        # Nullify non-cascading cv_analysis_results references before deletion
        from app.models.cv_analysis_result import CvAnalysisResult

        db.query(CvAnalysisResult).filter(
            CvAnalysisResult.job_job_id == job_id
        ).update({CvAnalysisResult.job_job_id: None}, synchronize_session=False)
        db.query(JobSkill).filter(JobSkill.job_job_id == job_id).delete(
            synchronize_session=False
        )
        db.delete(job)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.error("Failed to delete job %s due to FK constraint: %s", job_id, exc)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Không thể xóa tin tuyển dụng đang được liên kết dữ liệu.",
        ) from exc
    return {"status": "deleted", "job_id": job_id}


@router.get("/{job_id}")
def get_job_detail(
    job_id: int,
    actor: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
):
    job = (
        db.query(Job)
        .options(
            joinedload(Job.company),
            selectinload(Job.job_skills).joinedload(JobSkill.skill),
        )
        .filter(Job.job_id == job_id)
        .first()
    )
    if not job or (not actor.is_staff and job.status != JobStatus.active):
        raise HTTPException(status_code=404, detail="Không tìm thấy vị trí tuyển dụng.")

    return {
        "job_id": job.job_id,
        "title": job.title,
        "company_name": job.company.name if job.company else None,
        "location": job.location,
        "level": job.level.value if job.level else None,
        "employment_type": job.employment_type,
        "salary_min": job.salary_min,
        "salary_max": job.salary_max,
        "currency": job.currency.value if job.currency else None,
        "status": job.status.value if job.status else "active",
        "job_description": job.description_clean or job.description_raw,
        "role_responsibilities": job.role_responsibilities,
        "skills_qualifications": job.skills_qualifications,
        "benefits": job.benefits,
        "job_requirements": [
            item.skill.name
            for item in job.job_skills
            if item.skill and item.skill.name
        ],
        "source_website": job.source_site,
        "source_url": job.source_url,
        "created_at": job.scraped_at,
        "created_by_user_id": getattr(job, "created_by_user_id", None),
        "interview_max_questions": getattr(job, "interview_max_questions", 8) or 8,
        "interview_time_limit_sec": getattr(job, "interview_time_limit_sec", 120) or 120,
        "gaze_tracking_enabled": bool(getattr(job, "gaze_tracking_enabled", True)),
        "max_attempts": getattr(job, "max_attempts", 0) or 0,
    }


@router.get("/{job_id}/report")
def get_job_report(
    job_id: int,
    actor: RequestActor = Depends(require_staff),
    db: Session = Depends(get_db),
):
    """Báo cáo tổng hợp ứng viên & kết quả phỏng vấn cho một JD cụ thể (HR chỉ xem JD của mình)."""
    _ensure_job_columns(db)
    job = db.query(Job).options(joinedload(Job.company)).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy vị trí tuyển dụng.")
    _assert_job_ownership(job, actor)

    sessions = (
        db.query(InterviewSession)
        .options(selectinload(InterviewSession.turns))
        .filter(InterviewSession.source_job_id == job_id)
        .order_by(desc(InterviewSession.created_at))
        .all()
    )
    session_ids = [s.session_id for s in sessions]
    user_ids = sorted({s.user_id for s in sessions if s.user_id is not None})

    users_map: dict[int, User] = {}
    if user_ids:
        for u in db.query(User).filter(User.user_id.in_(user_ids)).all():
            users_map[u.user_id] = u

    reviews_map: dict[str, InterviewReview] = {}
    gaze_map: dict[str, InterviewGazeReport] = {}
    if session_ids:
        for r in db.query(InterviewReview).filter(InterviewReview.session_id.in_(session_ids)).all():
            reviews_map[r.session_id] = r
        for g in db.query(InterviewGazeReport).filter(InterviewGazeReport.session_id.in_(session_ids)).all():
            gaze_map[g.session_id] = g

    decision_counts = {
        "pending": 0,
        "shortlisted": 0,
        "interview_next": 0,
        "hired": 0,
        "rejected": 0,
    }
    scores: list[float] = []
    integrity_scores: list[float] = []
    session_rows: list[dict] = []

    for s in sessions:
        review = reviews_map.get(s.session_id)
        gaze = gaze_map.get(s.session_id)
        owner = users_map.get(s.user_id) if s.user_id else None
        decision = review.decision if review and review.decision in decision_counts else "pending"
        decision_counts[decision] += 1

        turn_scores: list[float] = []
        for t in (s.turns or []):
            ev = t.answer_scores_json or {}
            sc = ev.get("scores") or ev.get("applicable_scores") or {}
            if isinstance(sc, dict) and sc:
                vals = [float(v) for v in sc.values() if isinstance(v, (int, float))]
                if vals:
                    turn_scores.append((sum(vals) / len(vals)) * 20.0)
        ai_score = round(sum(turn_scores) / len(turn_scores), 1) if turn_scores else None
        effective_score = (
            round(float(review.override_score), 1)
            if review and review.override_score is not None
            else ai_score
        )
        if effective_score is not None:
            scores.append(effective_score)
        if gaze and gaze.integrity_score is not None:
            integrity_scores.append(float(gaze.integrity_score))

        session_rows.append(
            {
                "session_id": s.session_id,
                "user_id": s.user_id,
                "candidate_name": owner.name if owner else None,
                "candidate_email": owner.email if owner else None,
                "status": s.status,
                "ai_score": ai_score,
                "override_score": review.override_score if review else None,
                "effective_score": effective_score,
                "integrity_score": gaze.integrity_score if gaze else None,
                "integrity_rank": gaze.integrity_rank if gaze else None,
                "decision": decision,
                "shortlisted": bool(review.shortlisted) if review else False,
                "created_at": s.created_at,
                "completed_at": s.completed_at,
            }
        )

    completed_count = sum(1 for s in sessions if s.status == "completed")
    return {
        "job_id": job.job_id,
        "title": job.title,
        "company_name": job.company.name if job.company else None,
        "status": job.status.value if job.status else "active",
        "total_sessions": len(sessions),
        "completed_sessions": completed_count,
        "active_sessions": len(sessions) - completed_count,
        "avg_score": round(sum(scores) / len(scores), 1) if scores else None,
        "avg_integrity_score": round(sum(integrity_scores) / len(integrity_scores), 1) if integrity_scores else None,
        "decisions": decision_counts,
        "sessions": session_rows,
    }


@router.get("/{job_id}/skills")
def get_job_skills(
    job_id: int,
    _: RequestActor = Depends(get_request_actor),
    db: Session = Depends(get_db),
):
    job = (
        db.query(Job)
        .options(selectinload(Job.job_skills).joinedload(JobSkill.skill))
        .filter(Job.job_id == job_id)
        .first()
    )
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy vị trí tuyển dụng.")

    items = []
    for item in job.job_skills:
        if not item.skill or not item.skill.name:
            continue
        imp = float(item.importance or 0)
        if imp > 1.0:
            # Tier scale: 3.0=core, 2.0=important, 1.0=nice-to-have
            req_prof = 0.8 if imp >= 3.0 else 0.65 if imp >= 2.0 else 0.5
        else:
            req_prof = 0.8 if imp >= 0.8 else 0.65 if imp >= 0.5 else 0.5
        items.append(
            {
                "skill_id": item.skill.skill_id,
                "skill_name": item.skill.name,
                "importance": item.importance,
                "required_proficiency": req_prof,
                "evidence_snippet": item.evidence_snippet,
            }
        )

    items.sort(
        key=lambda value: (value["importance"] if value["importance"] is not None else 0),
        reverse=True,
    )

    return {
        "job_id": job.job_id,
        "title": job.title,
        "total_skills": len(items),
        "skills": items,
    }
