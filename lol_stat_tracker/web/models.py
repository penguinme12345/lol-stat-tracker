"""Database tables. Riot payloads are stored zlib-compressed: a timeline is ~1 MB of JSON otherwise."""

from __future__ import annotations

import json
import zlib
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, DateTime, ForeignKey, Index, Integer, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from lol_stat_tracker.web.db import Base

# Bump when feature extraction changes so stored rows can be recomputed from the cached payloads.
FEATURE_VERSION = 2


def utcnow() -> datetime:
    return datetime.now(UTC)


def pack(payload: dict[str, Any] | None) -> bytes | None:
    if payload is None:
        return None
    return zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), level=6)


def unpack(blob: bytes | None) -> dict[str, Any] | None:
    if blob is None:
        return None
    return json.loads(zlib.decompress(blob).decode("utf-8"))


class Player(Base):
    __tablename__ = "players"

    puuid: Mapped[str] = mapped_column(String(100), primary_key=True)
    game_name: Mapped[str] = mapped_column(String(64))
    tag_line: Mapped[str] = mapped_column(String(16))
    # Lower-cased "name#tag" for case-insensitive lookups.
    riot_id_key: Mapped[str] = mapped_column(String(90), index=True)
    platform: Mapped[str] = mapped_column(String(8))
    region: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Ranked Solo/Duo at the last sync; None when unranked or not fetched.
    tier: Mapped[str | None] = mapped_column(String(16), nullable=True)
    division: Mapped[str | None] = mapped_column(String(4), nullable=True)
    lp: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Match(Base):
    """A Riot match, shared by all ten players in it so it's only fetched once."""

    __tablename__ = "matches"

    match_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    region: Mapped[str] = mapped_column(String(16))
    queue_id: Mapped[int] = mapped_column(Integer, default=0)
    game_end_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    payload: Mapped[bytes] = mapped_column(LargeBinary)
    timeline: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Approximate rank of the game: the tier of the ranked player we found it through.
    rank_tier: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    # True once all ten participants' feature rows have been extracted.
    participants_extracted: Mapped[bool] = mapped_column(default=False)
    # True once this game's ten players were added to the site-wide achievement counts.
    achievements_counted: Mapped[bool] = mapped_column(default=False)


class PlayerMatch(Base):
    """One player's view of a match, with the extracted feature row (None for skipped game modes)."""

    __tablename__ = "player_matches"

    puuid: Mapped[str] = mapped_column(ForeignKey("players.puuid", ondelete="CASCADE"), primary_key=True)
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.match_id", ondelete="CASCADE"), primary_key=True)
    game_end_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    supported: Mapped[bool] = mapped_column(default=False)
    features: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    feature_version: Mapped[int] = mapped_column(Integer, default=FEATURE_VERSION)
    # Achievement keys earned in this game (None until checked; [] when none).
    achievements: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    __table_args__ = (Index("ix_player_matches_puuid_end", "puuid", "game_end_ms"),)


class SyncJob(Base):
    __tablename__ = "sync_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    puuid: Mapped[str] = mapped_column(ForeignKey("players.puuid", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|running|done|failed
    total: Mapped[int] = mapped_column(Integer, default=0)
    done: Mapped[int] = mapped_column(Integer, default=0)
    new_matches: Mapped[int] = mapped_column(Integer, default=0)
    message: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class PlayerReport(Base):
    """Coaching output computed at the end of each sync, so page loads never train models."""

    __tablename__ = "player_reports"

    puuid: Mapped[str] = mapped_column(ForeignKey("players.puuid", ondelete="CASCADE"), primary_key=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    games_analyzed: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="ready")  # ready|insufficient_games
    report: Mapped[dict[str, Any]] = mapped_column(JSON)


class MLModel(Base):
    """A trained model shared by every player (e.g. the timeline win-probability model), with its test metrics."""

    __tablename__ = "ml_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    feature_version: Mapped[int] = mapped_column(Integer)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    n_games: Mapped[int] = mapped_column(Integer, default=0)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    # joblib dump, zlib-compressed. Only ever written by our own trainer, never from user input.
    blob: Mapped[bytes] = mapped_column(LargeBinary)
    active: Mapped[bool] = mapped_column(default=True)


class ParticipantGame(Base):
    """Feature row for each of the ten players in a cached game: the population the shared models learn from."""

    __tablename__ = "participant_games"

    match_id: Mapped[str] = mapped_column(ForeignKey("matches.match_id", ondelete="CASCADE"), primary_key=True)
    puuid: Mapped[str] = mapped_column(String(100), primary_key=True)
    role: Mapped[str] = mapped_column(String(16), index=True)
    tier: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    win: Mapped[bool] = mapped_column(default=False)
    game_end_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    features: Mapped[dict[str, Any]] = mapped_column(JSON)
    feature_version: Mapped[int] = mapped_column(Integer, default=FEATURE_VERSION)


class CrawlSeed(Base):
    """A ranked player whose recent games the crawler collects for the population model."""

    __tablename__ = "crawl_seeds"

    puuid: Mapped[str] = mapped_column(String(100), primary_key=True)
    platform: Mapped[str] = mapped_column(String(8))
    tier: Mapped[str] = mapped_column(String(16), index=True)
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    crawled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)


class WriteupClaim(Base):
    """A write-up being made for a player right now, so concurrent requests can't pay for two."""

    __tablename__ = "writeup_claims"

    puuid: Mapped[str] = mapped_column(String(100), primary_key=True)
    claimed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WriteupUsage(Base):
    """New AI write-ups made per UTC day, shared by every process, for the daily cap."""

    __tablename__ = "writeup_usage"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)  # YYYY-MM-DD
    count: Mapped[int] = mapped_column(Integer, default=0)


class RankSnapshot(Base):
    """The player's Ranked Solo/Duo standing as Riot reported it at one sync.

    Riot doesn't say how much LP each game gave, so LP per game is worked out from the change between two
    snapshots (see web.lp). A new row is only stored when something changed.
    """

    __tablename__ = "rank_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    puuid: Mapped[str] = mapped_column(ForeignKey("players.puuid", ondelete="CASCADE"), index=True)
    taken_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Newest Ranked Solo game end time we had stored when the snapshot was taken (0 if none).
    last_game_end_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    tier: Mapped[str] = mapped_column(String(16))
    division: Mapped[str | None] = mapped_column(String(4), nullable=True)
    lp: Mapped[int] = mapped_column(Integer, default=0)
    wins: Mapped[int] = mapped_column(Integer, default=0)
    losses: Mapped[int] = mapped_column(Integer, default=0)


class AchievementStat(Base):
    """How many player-games on the site earned an achievement. The row '__games__' holds the total."""

    __tablename__ = "achievement_stats"

    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    games: Mapped[int] = mapped_column(Integer, default=0)


class PlayerAchievement(Base):
    """A badge a tracked player has unlocked. Kept for good, even after the game ages out of Riot's history."""

    __tablename__ = "player_achievements"

    puuid: Mapped[str] = mapped_column(ForeignKey("players.puuid", ondelete="CASCADE"), primary_key=True)
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=0)
    first_match_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    first_end_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    last_match_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    last_end_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
