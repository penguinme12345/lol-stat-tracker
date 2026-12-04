"""Rank snapshots for LP history

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-04 05:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "rank_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("puuid", sa.String(length=100), nullable=False),
        sa.Column("taken_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_game_end_ms", sa.BigInteger(), nullable=False),
        sa.Column("tier", sa.String(length=16), nullable=False),
        sa.Column("division", sa.String(length=4), nullable=True),
        sa.Column("lp", sa.Integer(), nullable=False),
        sa.Column("wins", sa.Integer(), nullable=False),
        sa.Column("losses", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["puuid"], ["players.puuid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rank_snapshots_puuid", "rank_snapshots", ["puuid"])


def downgrade() -> None:
    op.drop_index("ix_rank_snapshots_puuid", table_name="rank_snapshots")
    op.drop_table("rank_snapshots")
