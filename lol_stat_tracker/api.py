"""FastAPI backend for the tracker UI."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from lol_stat_tracker.config import MANIFEST_PATH, METRICS_PATH, RAW_DIR, TIMELINE_DIR
from lol_stat_tracker.features import build_dataset
from lol_stat_tracker.ingest import ingest_matches
from lol_stat_tracker.insights import (
    build_last_game_report,
    build_weekly_summary,
    intelligence_deep_report_payload,
    intelligence_report_payload,
    last_game_payload,
    weekly_summary_payload,
)
from lol_stat_tracker.riot_client import RiotAPIError, resolve_region
from lol_stat_tracker.timeline import timeline_summary_for_match
from lol_stat_tracker.train import train_win_model

logger = logging.getLogger(__name__)

# The desktop shell loads index.html from file://, which browsers report as Origin "null".
# Local dev servers for the upcoming web UI are allowed too. Override with ALLOWED_ORIGINS.
DEFAULT_ALLOWED_ORIGINS = "null,http://localhost:5173,http://127.0.0.1:5173"


def _allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(title="LoL Coach Tracker API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

T = TypeVar("T")


def _run(action: Callable[[], T]) -> T:
    """Turn expected failures into readable 4xx errors and hide internals of unexpected ones."""
    try:
        return action()
    except HTTPException:
        raise
    except RiotAPIError as exc:
        status = exc.status_code if exc.status_code in {400, 403, 404} else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail="Something went wrong. Check the backend log.") from exc


class SyncRequest(BaseModel):
    game_name: str = Field(min_length=1)
    tag_line: str = Field(min_length=1)
    region: str = Field(default="americas", description="Routing region (americas/europe/asia/sea) or server (na1)")
    count: int = Field(default=100, ge=1, le=500)

    @field_validator("region")
    @classmethod
    def _valid_region(cls, value: str) -> str:
        return resolve_region(value)


class BuildResponse(BaseModel):
    dataset_path: str


class TrainResponse(BaseModel):
    metrics_path: str
    metrics: dict[str, Any]


class ReportResponse(BaseModel):
    report_path: str
    data: dict[str, Any]


class IntelligenceResponse(BaseModel):
    performance_index: int
    confidence: str
    early_outlook: float
    post_game_model_score: float
    context_bucket: str
    context_sample_size: int
    focus_goal: str
    top_improvements: list[str]
    weekly_trend: str
    ai_feedback: str
    overall_form: dict[str, Any]
    primary_archetype: str
    secondary_archetypes: list[str]
    player_tags: list[dict[str, Any]]
    tier_ratings: dict[str, dict[str, Any]]
    behavioral_dimensions: dict[str, int]
    contribution_pct: list[dict[str, Any]]
    counterfactual_deltas: list[dict[str, Any]]
    niche_improvements: list[str]
    context_warning: str | None
    model_system: dict[str, Any]
    quests: list[dict[str, Any]]
    quest_progress: dict[str, int]
    momentum: dict[str, str]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sync")
def sync_matches(payload: SyncRequest) -> dict[str, Any]:
    saved = _run(
        lambda: ingest_matches(
            game_name=payload.game_name,
            tag_line=payload.tag_line,
            region=payload.region,
            count=payload.count,
        )
    )
    return {"new_matches_downloaded": saved}


@app.post("/build", response_model=BuildResponse)
def build() -> BuildResponse:
    return BuildResponse(dataset_path=_run(build_dataset))


@app.post("/train", response_model=TrainResponse)
def train() -> TrainResponse:
    metrics_path = _run(train_win_model)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return TrainResponse(metrics_path=metrics_path, metrics=metrics)


@app.get("/last-game", response_model=ReportResponse)
def last_game() -> ReportResponse:
    report_path = _run(build_last_game_report)
    return ReportResponse(report_path=report_path, data=_run(last_game_payload))


@app.get("/weekly", response_model=ReportResponse)
def weekly() -> ReportResponse:
    report_path = _run(build_weekly_summary)
    return ReportResponse(report_path=report_path, data=_run(weekly_summary_payload))


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found. Run /train first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/api/intelligence/report", response_model=IntelligenceResponse)
def intelligence_report() -> IntelligenceResponse:
    return IntelligenceResponse(**_run(lambda: intelligence_report_payload()))


@app.get("/api/intelligence/deep-report")
def intelligence_deep_report() -> dict[str, Any]:
    return _run(lambda: intelligence_deep_report_payload())


_MATCH_ID_PATTERN = re.compile(r"^[A-Z0-9]{2,5}_\d{1,20}$")


def _load_match_and_timeline(match_id: str) -> tuple[dict[str, Any], dict[str, Any] | None, str]:
    # match_id becomes part of a file path, so only accept the Riot format (e.g. NA1_5012345678).
    if not _MATCH_ID_PATTERN.match(match_id):
        raise HTTPException(status_code=400, detail="Invalid match id.")
    raw_path = RAW_DIR / f"{match_id}.json"
    if not raw_path.exists():
        raise HTTPException(status_code=404, detail=f"Match not found in cache: {match_id}")

    timeline_path = TIMELINE_DIR / f"{match_id}.json"
    match_payload = json.loads(raw_path.read_text(encoding="utf-8"))
    timeline_payload = json.loads(timeline_path.read_text(encoding="utf-8")) if timeline_path.exists() else None

    target_puuid = ""
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        target_puuid = str(manifest.get("target_puuid", ""))
    if not target_puuid:
        participants = match_payload.get("metadata", {}).get("participants", [])
        if participants:
            target_puuid = str(participants[0])
    return match_payload, timeline_payload, target_puuid


@app.get("/api/matches/{match_id}/timeline/raw")
def timeline_raw(match_id: str) -> dict[str, Any]:
    _, timeline_payload, _ = _load_match_and_timeline(match_id)
    if timeline_payload is None:
        return {"timeline_missing": True, "data": {}}
    return {"timeline_missing": False, "data": timeline_payload}


@app.get("/api/matches/{match_id}/timeline/features")
def timeline_features(match_id: str) -> dict[str, Any]:
    match_payload, timeline_payload, target_puuid = _load_match_and_timeline(match_id)
    summary = timeline_summary_for_match(match_payload, timeline_payload, target_puuid)
    return {
        "timeline_missing": summary["timeline_missing"],
        "participant_id": summary["participant_id"],
        "opponent_participant_id": summary["opponent_participant_id"],
        "team_id": summary["team_id"],
        "diff_reference": summary["diff_reference"],
        "opponent_resolution_quality": summary["opponent_resolution_quality"],
        "features": summary["features"],
    }


@app.get("/api/matches/{match_id}/timeline/summary")
def timeline_summary(match_id: str) -> dict[str, Any]:
    match_payload, timeline_payload, target_puuid = _load_match_and_timeline(match_id)
    summary = timeline_summary_for_match(match_payload, timeline_payload, target_puuid)
    return {
        "match_id": match_id,
        "timeline_missing": summary["timeline_missing"],
        "timeline_warning": summary["timeline_warning"],
        "participant_id": summary["participant_id"],
        "opponent_participant_id": summary["opponent_participant_id"],
        "team_id": summary["team_id"],
        "diff_reference": summary["diff_reference"],
        "opponent_resolution_quality": summary["opponent_resolution_quality"],
        "highlights": {
            "gold_diff_10": summary["features"].get("gold_diff_10", 0.0),
            "xp_diff_10": summary["features"].get("xp_diff_10", 0.0),
            "cs_diff_10": summary["features"].get("cs_diff_10", 0.0),
            "ahead_at_10": summary["features"].get("ahead_at_10", 0),
            "ahead_at_15": summary["features"].get("ahead_at_15", 0),
            "deaths_before_dragon_60s": summary["features"].get("deaths_before_dragon_60s", 0),
            "deaths_before_baron_60s": summary["features"].get("deaths_before_baron_60s", 0),
            "time_to_first_tower_min": summary["features"].get("time_to_first_tower_min", 0.0),
        },
    }
