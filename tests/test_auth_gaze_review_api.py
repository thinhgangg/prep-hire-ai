from __future__ import annotations

import asyncio
import unittest
from datetime import datetime, timezone

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.db.base_class import Base
from app.db.session import get_db
from app.main import app
from app.models.company import Company
from app.models.interview_gaze_report import InterviewGazeReport
from app.models.interview_review import InterviewReview
from app.models.interview_session import InterviewSession
from app.models.interview_turn import InterviewTurn
from app.models.job import Currency, Job, JobLevel, JobStatus
from app.models.user_data import User
from app.services.crawler_service import JobCrawler


class InterviewAuthGazeReviewApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(
            self.engine,
            tables=[
                Company.__table__,
                Job.__table__,
                User.__table__,
                InterviewSession.__table__,
                InterviewTurn.__table__,
                InterviewGazeReport.__table__,
                InterviewReview.__table__,
            ],
        )
        self.SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=self.engine
        )

        def override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self._old_internal = settings.INTERNAL_SERVICE_SECRET
        self._old_enforced = settings.AUTH_ENFORCED
        settings.INTERNAL_SERVICE_SECRET = "ai-test-internal-secret"
        settings.AUTH_ENFORCED = True

        db = self.SessionLocal()
        now = datetime.now(timezone.utc)
        db.add(
            User(
                user_id=10,
                email="duy.nguyen@prephire.vn",
                name="Nguyễn Đình Duy",
                role="user",
                created_at=now,
            )
        )
        db.add(
            InterviewSession(
                session_id="sess-owner-10",
                user_id=10,
                status="completed",
                language="vi",
                max_questions=5,
                current_turn_index=0,
                current_stage="completed",
                allow_external_ai=False,
                research_consent=False,
                context_source="user_upload",
                cv_text="Python FastAPI React developer with 3 years experience",
                jd_text="Seeking Backend Engineer proficient in Python and PostgreSQL",
                cv_profile_json={"name": "Nguyen Van A"},
                job_profile_json={"title": "Backend Engineer"},
                created_at=now,
                updated_at=now,
                completed_at=now,
            )
        )
        db.commit()
        db.close()

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        settings.INTERNAL_SERVICE_SECRET = self._old_internal
        settings.AUTH_ENFORCED = self._old_enforced
        self.engine.dispose()

    def _req(self, method: str, url: str, **kwargs) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_call())

    def _gateway_headers(self, user_id: int, role: str) -> dict[str, str]:
        return {
            "X-Internal-Service-Key": "ai-test-internal-secret",
            "X-User-Id": str(user_id),
            "X-User-Role": role,
            "X-User-Email": f"user{user_id}@prephire.vn",
        }

    def test_unauthenticated_blocked(self) -> None:
        self.assertEqual(self._req("GET", "/api/v1/interview/sessions").status_code, 401)
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions/sess-owner-10").status_code,
            401,
        )

    def test_idor_blocks_other_candidate(self) -> None:
        other_headers = self._gateway_headers(20, "CANDIDATE")
        self.assertEqual(
            self._req(
                "GET", "/api/v1/interview/sessions/sess-owner-10", headers=other_headers
            ).status_code,
            403,
        )
        self.assertEqual(
            self._req(
                "GET", "/api/v1/interview/users/10/sessions", headers=other_headers
            ).status_code,
            403,
        )
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions", headers=other_headers).status_code,
            403,
        )

    def test_gaze_report_persistence_and_cross_device_admin_read(self) -> None:
        owner_headers = self._gateway_headers(10, "CANDIDATE")
        admin_headers = self._gateway_headers(1, "ADMIN")

        put_res = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json={
                "total_frames": 200,
                "face_frames": 190,
                "duration_sec": 65.4,
                "camera_active": True,
                "face_presence_pct": 95.0,
                "gaze_center_pct": 88.5,
                "gaze_left_pct": 4.0,
                "gaze_right_pct": 2.5,
                "gaze_away_pct": 6.5,
                "gaze_events": [
                    {
                        "timestamp": "00:22",
                        "direction": "NHIN TRAI",
                        "duration": 2.6,
                        "behavior": "SIDE_OR_DOWN",
                        "penalty": 3.9,
                        "question_index": 2,
                    }
                ],
                "gaze_timeline": [],
                "integrity_score": 85.8,
                "integrity_rank": "HIGH",
                "integrity_summary": {
                    "overallScore": 85.8,
                    "rank": "HIGH",
                    "hasSecondPerson": False,
                    "totalQuestionsScored": 1,
                },
            },
        )
        self.assertEqual(put_res.status_code, 200, put_res.text)

        get_res = self._req(
            "GET",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=admin_headers,
        )
        self.assertEqual(get_res.status_code, 200, get_res.text)
        body = get_res.json()
        self.assertTrue(body["camera_active"])
        self.assertEqual(body["face_presence_pct"], 95.0)
        self.assertEqual(body["integrity_score"], 85.8)
        self.assertEqual(body["integrity_rank"], "HIGH")
        self.assertEqual(len(body["gaze_events"]), 1)

    def test_hr_review_and_shortlist_staff_only(self) -> None:
        owner_headers = self._gateway_headers(10, "CANDIDATE")
        admin_headers = self._gateway_headers(1, "ADMIN")

        self.assertEqual(
            self._req(
                "PUT",
                "/api/v1/interview/sessions/sess-owner-10/review",
                headers=owner_headers,
                json={"shortlisted": True},
            ).status_code,
            403,
        )

        res = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/review",
            headers=admin_headers,
            json={
                "shortlisted": True,
                "decision": "interview_next",
                "hr_notes": "Rất vững kiến thức FastAPI & SQL",
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertTrue(res.json()["shortlisted"])
        self.assertEqual(res.json()["decision"], "interview_next")

        sess = self._req(
            "GET",
            "/api/v1/interview/sessions/sess-owner-10",
            headers=admin_headers,
        )
        self.assertEqual(sess.status_code, 200)
        self.assertEqual(sess.json()["candidate_name"], "Nguyễn Đình Duy")
        self.assertEqual(sess.json()["candidate_email"], "duy.nguyen@prephire.vn")
        self.assertTrue(sess.json()["review"]["shortlisted"])
        self.assertEqual(
            sess.json()["review"]["hr_notes"], "Rất vững kiến thức FastAPI & SQL"
        )

    def test_delete_session_owner_and_idor(self) -> None:
        other_headers = self._gateway_headers(20, "CANDIDATE")
        owner_headers = self._gateway_headers(10, "CANDIDATE")

        self.assertEqual(
            self._req(
                "DELETE",
                "/api/v1/interview/sessions/sess-owner-10",
                headers=other_headers,
            ).status_code,
            403,
        )

        deleted = self._req(
            "DELETE",
            "/api/v1/interview/sessions/sess-owner-10",
            headers=owner_headers,
        )
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(deleted.json()["status"], "deleted")

        after = self._req(
            "GET",
            "/api/v1/interview/sessions/sess-owner-10",
            headers=owner_headers,
        )
        self.assertEqual(after.status_code, 404)

    def test_previously_unprotected_endpoints_require_auth_and_staff_rbac(self) -> None:
        cand_headers = self._gateway_headers(10, "CANDIDATE")

        # Anonymous requests blocked on all endpoints
        for method, path in (
            ("GET", "/api/v1/cv/analysis-results"),
            ("GET", "/api/v1/interview/realtime-models/status"),
            ("POST", "/api/v1/interview/benchmarks/runs"),
            ("POST", "/api/v1/embeddings/jobs/sync"),
            ("POST", "/api/v1/analyzer/job-match"),
            ("POST", "/api/v1/roadmap/generate"),
        ):
            resp = self._req(method, path)
            self.assertEqual(resp.status_code, 401, f"{method} {path} -> {resp.status_code}")

        # Candidates blocked from staff-only endpoints
        for method, path in (
            ("GET", "/api/v1/cv/analysis-results"),
            ("GET", "/api/v1/interview/realtime-models/status"),
            ("POST", "/api/v1/interview/benchmarks/runs"),
            ("POST", "/api/v1/embeddings/jobs/sync"),
        ):
            resp = self._req(method, path, headers=cand_headers)
            self.assertEqual(resp.status_code, 403, f"{method} {path} -> {resp.status_code}")

    def test_completed_gaze_report_cannot_be_overwritten_by_candidate(self) -> None:
        owner_headers = self._gateway_headers(10, "CANDIDATE")
        payload = {
            "total_frames": 100,
            "face_frames": 90,
            "duration_sec": 30.0,
            "camera_active": True,
            "face_presence_pct": 90.0,
            "gaze_center_pct": 80.0,
            "gaze_events": [],
            "gaze_timeline": [],
            "integrity_score": 72.0,
            "integrity_rank": "MEDIUM",
        }
        first = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json=payload,
        )
        self.assertEqual(first.status_code, 200)

        tamper = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json={**payload, "integrity_score": 100.0, "integrity_rank": "HIGH"},
        )
        self.assertEqual(tamper.status_code, 409)

    def test_completed_empty_stub_gaze_report_can_be_recovered_once(self) -> None:
        owner_headers = self._gateway_headers(10, "CANDIDATE")
        empty_stub = {
            "total_frames": 0,
            "face_frames": 0,
            "duration_sec": 0.0,
            "camera_active": False,
            "gaze_events": [],
            "gaze_timeline": [],
        }
        stub_res = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json=empty_stub,
        )
        self.assertEqual(stub_res.status_code, 200, stub_res.text)

        real_payload = {
            "total_frames": 150,
            "face_frames": 126,
            "duration_sec": 45.0,
            "camera_active": True,
            "face_presence_pct": 84.0,
            "gaze_center_pct": 77.5,
            "gaze_away_pct": 6.5,
            "gaze_events": [
                {
                    "event_id": "ev_01_10s",
                    "timestamp": "00:10",
                    "direction": "NHIN TRAI",
                    "duration": 3.0,
                    "behavior": "SIDE_OR_DOWN",
                    "penalty": 5.0,
                }
            ],
            "gaze_timeline": [],
            "integrity_score": 52.1,
            "integrity_rank": "LOW",
        }
        recovered = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json=real_payload,
        )
        self.assertEqual(recovered.status_code, 200, recovered.text)
        self.assertTrue(recovered.json()["camera_active"])
        self.assertEqual(recovered.json()["face_frames"], 126)

        tamper_after = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json={**real_payload, "integrity_score": 100.0, "integrity_rank": "HIGH"},
        )
        self.assertEqual(tamper_after.status_code, 409)

    def test_job_report_handles_turn_answer_scores_and_hr_ownership(self) -> None:
        db = self.SessionLocal()
        now = datetime.now(timezone.utc)
        company = Company(company_id=1, name="Acme Tech", location="Da Nang")
        job = Job(
            job_id=50,
            company_company_id=1,
            title="Backend Engineer",
            level=JobLevel.mid,
            location="Da Nang",
            currency=Currency.VND,
            description_raw="Build FastAPI services with PostgreSQL and Docker.",
            description_clean="Build FastAPI services with PostgreSQL and Docker.",
            source_url="https://example.com/jobs/50",
            source_site="prephire_hr",
            status=JobStatus.active,
            created_by_user_id=77,
            scraped_at=now,
        )
        db.add_all([company, job])
        sess = db.query(InterviewSession).filter(InterviewSession.session_id == "sess-owner-10").first()
        sess.source_job_id = 50
        db.add(
            InterviewTurn(
                session_id="sess-owner-10",
                turn_index=0,
                stage="technical",
                criterion="technical_knowledge",
                question_text="Explain PostgreSQL indexing.",
                expected_signal="B-tree indexes",
                question_source="ai",
                prompt_version="v1",
                prompt_hash="abc123",
                answer_text="B-tree indexes accelerate lookups.",
                answer_scores_json={"scores": {"answer_relevance": 4.0, "technical_correctness": 4.5}},
                created_at=now,
            )
        )
        db.commit()
        db.close()

        owner_hr = self._gateway_headers(77, "HR")
        other_hr = self._gateway_headers(88, "HR")

        # Other HR blocked (fail-closed ownership)
        self.assertEqual(
            self._req("GET", "/api/v1/jobs/50/report", headers=other_hr).status_code,
            403,
        )
        # Owner HR succeeds and computes ai_score from answer_scores_json without crashing
        rep = self._req("GET", "/api/v1/jobs/50/report", headers=owner_hr)
        self.assertEqual(rep.status_code, 200, rep.text)
        body = rep.json()
        self.assertEqual(body["total_sessions"], 1)
        self.assertAlmostEqual(body["sessions"][0]["ai_score"], 85.0, places=1)

    def test_crawler_url_validator_blocks_ssrf_bypass(self) -> None:
        self.assertTrue(
            JobCrawler.is_topdev_detail_url("https://topdev.vn/detail-jobs/backend-123")
        )
        self.assertFalse(
            JobCrawler.is_topdev_detail_url("http://topdev.vn/detail-jobs/backend-123")
        )
        self.assertFalse(
            JobCrawler.is_topdev_detail_url("https://topdev.vn.evil.com/detail-jobs/1")
        )
        self.assertFalse(
            JobCrawler.is_topdev_detail_url("https://topdev.vn@127.0.0.1/viec-lam/1")
        )

    def test_health_readiness_and_security_headers(self) -> None:
        res = self._req("GET", "/health/ready", headers={"X-Request-ID": "req-abc-123"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ready")
        self.assertEqual(res.headers.get("X-Request-ID"), "req-abc-123")
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")

    def test_gaze_clip_events_strip_base64_and_preserve_legacy_snapshots(self) -> None:
        owner_headers = self._gateway_headers(10, "CANDIDATE")
        payload = {
            "total_frames": 300,
            "face_frames": 270,
            "duration_sec": 60.0,
            "camera_active": True,
            "face_presence_pct": 90.0,
            "gaze_center_pct": 75.0,
            "gaze_events": [
                {
                    "event_id": "ev_01_12s",
                    "timestamp": "00:12",
                    "direction": "NHIN TRAI",
                    "duration": 4.2,
                    "behavior": "SIDE_OR_DOWN",
                    "penalty": 6.3,
                    "snapshot": "data:image/jpeg;base64,/9j/SHOULD_BE_STRIPPED",
                    "clip_path": "sessions/sess-owner-10/clips/ev_01_12s.webm",
                    "clip_duration_sec": 12.1,
                    "thumbnail_path": "sessions/sess-owner-10/thumbnails/ev_01_12s.jpg",
                    "question_index": 1,
                },
                {
                    "timestamp": "00:40",
                    "direction": "NO_FACE",
                    "duration": 3.0,
                    "behavior": "NO_FACE",
                    "penalty": 7.5,
                    "snapshot": "data:image/jpeg;base64,LEGACY_FALLBACK_OK",
                    "question_index": 2,
                },
            ],
            "gaze_timeline": [],
            "integrity_score": 78.0,
            "integrity_rank": "MEDIUM",
        }
        put_res = self._req(
            "PUT",
            "/api/v1/interview/sessions/sess-owner-10/gaze",
            headers=owner_headers,
            json=payload,
        )
        self.assertEqual(put_res.status_code, 200, put_res.text)
        events = put_res.json()["gaze_events"]
        self.assertEqual(len(events), 2)

        # Clip-backed event has storage paths preserved and inline base64 snapshot stripped
        self.assertEqual(events[0]["event_id"], "ev_01_12s")
        self.assertEqual(
            events[0]["clip_path"], "sessions/sess-owner-10/clips/ev_01_12s.webm"
        )
        self.assertEqual(
            events[0]["thumbnail_path"],
            "sessions/sess-owner-10/thumbnails/ev_01_12s.jpg",
        )
        self.assertAlmostEqual(events[0]["clip_duration_sec"], 12.1, places=1)
        self.assertIsNone(events[0]["snapshot"])

        # Legacy snapshot-only event keeps compact base64 for backward compatibility
        self.assertIsNone(events[1]["clip_path"])
        self.assertEqual(events[1]["snapshot"], "data:image/jpeg;base64,LEGACY_FALLBACK_OK")

    def test_cross_user_gaze_and_hr_cross_job_review_blocked(self) -> None:
        db = self.SessionLocal()
        now = datetime.now(timezone.utc)
        company = Company(company_id=2, name="Other Corp", location="HCM")
        job = Job(
            job_id=60,
            company_company_id=2,
            title="Frontend Engineer",
            level=JobLevel.junior,
            location="HCM",
            currency=Currency.VND,
            description_raw="Build React interfaces.",
            description_clean="Build React interfaces.",
            source_url="https://example.com/jobs/60",
            source_site="prephire_hr",
            status=JobStatus.active,
            created_by_user_id=77,
            scraped_at=now,
        )
        db.add_all([company, job])
        sess = db.query(InterviewSession).filter(InterviewSession.session_id == "sess-owner-10").first()
        sess.source_job_id = 60
        db.commit()
        db.close()

        other_candidate = self._gateway_headers(20, "CANDIDATE")
        other_hr = self._gateway_headers(88, "HR")
        owner_hr = self._gateway_headers(77, "HR")

        # Candidate B cannot read Candidate A's session, gaze report, or HR review
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions/sess-owner-10", headers=other_candidate).status_code,
            403,
        )
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions/sess-owner-10/gaze", headers=other_candidate).status_code,
            403,
        )
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions/sess-owner-10/review", headers=other_candidate).status_code,
            403,
        )

        # HR who does not own job 60 cannot read GET /review
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions/sess-owner-10/review", headers=other_hr).status_code,
            403,
        )

        # HR who owns job 60 can read GET /review
        self.assertEqual(
            self._req("GET", "/api/v1/interview/sessions/sess-owner-10/review", headers=owner_hr).status_code,
            200,
        )

