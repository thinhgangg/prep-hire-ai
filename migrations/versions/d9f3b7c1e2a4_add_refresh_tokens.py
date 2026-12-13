"""add refresh_tokens table for refresh token rotation and revocation

Revision ID: d9f3b7c1e2a4
Revises: c8e2a4b6d1f0
Create Date: 2026-12-13 12:40:00.000000
"""

from typing import Sequence, Union

from alembic import op
from sqlalchemy import text


revision: str = "d9f3b7c1e2a4"
down_revision: Union[str, Sequence[str], None] = "c8e2a4b6d1f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS public.refresh_tokens (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                family_id VARCHAR(64) NOT NULL,
                jti VARCHAR(64) NOT NULL UNIQUE,
                token_hash VARCHAR(64) NOT NULL UNIQUE,
                expires_at TIMESTAMPTZ NOT NULL,
                revoked_at TIMESTAMPTZ NULL,
                replaced_by_jti VARCHAR(64) NULL,
                user_agent VARCHAR(255) NULL,
                ip_address VARCHAR(64) NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_refresh_tokens_user_revoked "
            "ON public.refresh_tokens (user_id, revoked_at)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_refresh_tokens_family_revoked "
            "ON public.refresh_tokens (family_id, revoked_at)"
        )
    )
    op.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_refresh_tokens_expires_at "
            "ON public.refresh_tokens (expires_at)"
        )
    )


def downgrade() -> None:
    op.execute(text("DROP TABLE IF EXISTS public.refresh_tokens"))

