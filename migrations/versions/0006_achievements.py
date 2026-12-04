"""Achievements: per-game badges and site-wide counts

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-04 18:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "matches",
        sa.Column("achievements_counted", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column("player_matches", sa.Column("achievements", sa.JSON(), nullable=True))
    op.create_table(
        "achievement_stats",
        sa.Column("key", sa.String(length=40), nullable=False),
        sa.Column("games", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("key"),
    )
    op.create_table(
        "player_achievements",
        sa.Column("puuid", sa.String(length=100), nullable=False),
        sa.Column("key", sa.String(length=40), nullable=False),
        sa.Column("count", sa.Integer(), nullable=False),
        sa.Column("first_match_id", sa.String(length=40), nullable=True),
        sa.Column("first_end_ms", sa.BigInteger(), nullable=True),
        sa.Column("last_match_id", sa.String(length=40), nullable=True),
        sa.Column("last_end_ms", sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(["puuid"], ["players.puuid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("puuid", "key"),
    )


def downgrade() -> None:
    op.drop_table("player_achievements")
    op.drop_table("achievement_stats")
    op.drop_column("player_matches", "achievements")
    op.drop_column("matches", "achievements_counted")
