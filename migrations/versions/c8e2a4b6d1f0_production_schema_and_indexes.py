"""reconcile production columns and add hot-path indexes

Revision ID: c8e2a4b6d1f0
Revises: b9d4e7f2c1a3
Create Date: 2026-12-13 12:30:00.000000
"""

from typing import Sequence, Union

from alembic import op
from sqlalchemy import text


revision: str = "c8e2a4b6d1f0"
down_revision: Union[str, Sequence[str], None] = "b9d4e7f2c1a3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Reconcile columns previously added via runtime DDL
    op.execute(text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS created_by_user_id INTEGER"))
    op.execute(text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS interview_max_questions INTEGER NOT NULL DEFAULT 8"))
    op.execute(text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS interview_time_limit_sec INTEGER NOT NULL DEFAULT 120"))
    op.execute(text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS gaze_tracking_enabled BOOLEAN NOT NULL DEFAULT TRUE"))
    op.execute(text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 0"))

    op.execute(text("ALTER TABLE interview_reviews ADD COLUMN IF NOT EXISTS override_score DOUBLE PRECISION"))
    op.execute(text("ALTER TABLE interview_reviews ADD COLUMN IF NOT EXISTS override_reason TEXT"))

    # 2. Ensure users.is_active & user_notifications table exist cleanly for shared Supabase DB
    op.execute(text("ALTER TABLE public.users ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE"))
    op.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS public.user_notifications (
                notification_id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                title VARCHAR(200) NOT NULL,
                message TEXT NOT NULL,
                category VARCHAR(40) NOT NULL DEFAULT 'system',
                link VARCHAR(255),
                is_read BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
    )

    # 3. Hot-path & FK indexes (idempotent)
    op.execute(text("CREATE INDEX IF NOT EXISTS ix_jobs_company_id ON jobs (company_company_id)"))
    op.execute(text("CREATE INDEX IF NOT EXISTS ix_jobs_status_scraped_at ON jobs (status, scraped_at DESC)"))
    op.execute(text("CREATE INDEX IF NOT EXISTS ix_jobs_created_by_user_id ON jobs (created_by_user_id)"))
    op.execute(text("CREATE INDEX IF NOT EXISTS ix_job_skills_job_id ON job_skills (job_job_id)"))
    op.execute(text("CREATE INDEX IF NOT EXISTS ix_job_skills_skill_id ON job_skills (skill_skill_id)"))
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_interview_sessions_user_created ON interview_sessions (user_id, created_at DESC)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_interview_sessions_job_created ON interview_sessions (source_job_id, created_at DESC)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_interview_reviews_decision ON interview_reviews (decision)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_cv_analysis_results_created_at ON cv_analysis_results (created_at DESC)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_cv_analysis_results_filename ON cv_analysis_results (cv_filename)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_user_notifications_user_created ON public.user_notifications (user_id, created_at DESC)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_user_notifications_user_unread ON public.user_notifications (user_id, is_read)"
        )
    )


def downgrade() -> None:
    op.execute(text("DROP INDEX IF EXISTS ix_user_notifications_user_unread"))
    op.execute(text("DROP INDEX IF EXISTS ix_user_notifications_user_created"))
    op.execute(text("DROP INDEX IF EXISTS ix_cv_analysis_results_filename"))
    op.execute(text("DROP INDEX IF EXISTS ix_cv_analysis_results_created_at"))
    op.execute(text("DROP INDEX IF EXISTS ix_interview_reviews_decision"))
    op.execute(text("DROP INDEX IF EXISTS ix_interview_sessions_job_created"))
    op.execute(text("DROP INDEX IF EXISTS ix_interview_sessions_user_created"))
    op.execute(text("DROP INDEX IF EXISTS ix_job_skills_skill_id"))
    op.execute(text("DROP INDEX IF EXISTS ix_job_skills_job_id"))
    op.execute(text("DROP INDEX IF EXISTS ix_jobs_created_by_user_id"))
    op.execute(text("DROP INDEX IF EXISTS ix_jobs_status_scraped_at"))
    op.execute(text("DROP INDEX IF EXISTS ix_jobs_company_id"))

