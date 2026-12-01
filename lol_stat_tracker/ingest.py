"""Data ingestion from Riot API into local raw JSON files."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from lol_stat_tracker.config import MANIFEST_PATH, RAW_DIR, TIMELINE_DIR, ensure_directories, get_api_key
from lol_stat_tracker.riot_client import RiotAPIError, RiotClient

logger = logging.getLogger(__name__)


def _load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"match_ids": [], "timeline_ids": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(manifest: dict[str, Any], path: Path = MANIFEST_PATH) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _try_fetch_timeline(client: RiotClient, match_id: str) -> dict[str, Any] | None:
    try:
        return client.get_match_timeline(match_id)
    except RiotAPIError as exc:
        # A missing timeline should not abort the whole sync; features fall back gracefully.
        logger.warning("Timeline unavailable for %s: %s", match_id, exc)
        return None


def ingest_matches(
    game_name: str,
    tag_line: str,
    region: str = "americas",
    api_key: str | None = None,
    count: int = 100,
    client: RiotClient | None = None,
) -> int:
    ensure_directories()
    client = client or RiotClient(api_key=get_api_key(api_key), region=region)
    manifest = _load_manifest()
    existing = set(manifest.get("match_ids", []))
    existing_timeline = set(manifest.get("timeline_ids", []))

    puuid = client.get_puuid(game_name=game_name, tag_line=tag_line)
    if manifest.get("target_puuid") and manifest["target_puuid"] != puuid:
        logger.info("Switching tracked player; previously cached matches stay on disk.")
    match_ids = client.get_match_ids(puuid=puuid, count=count)

    def checkpoint() -> None:
        manifest["match_ids"] = sorted(existing)
        manifest["timeline_ids"] = sorted(existing_timeline)
        manifest["target_puuid"] = puuid
        _save_manifest(manifest)

    new_saved = 0
    for match_id in match_ids:
        timeline_path = TIMELINE_DIR / f"{match_id}.json"
        if match_id not in existing:
            _write_json(RAW_DIR / f"{match_id}.json", client.get_match(match_id))
            existing.add(match_id)
            new_saved += 1
        if match_id not in existing_timeline and not timeline_path.exists():
            timeline_payload = _try_fetch_timeline(client, match_id)
            if timeline_payload is not None:
                _write_json(timeline_path, timeline_payload)
                existing_timeline.add(match_id)
        elif timeline_path.exists():
            existing_timeline.add(match_id)
        # Save progress regularly so an interrupted sync doesn't re-download everything.
        if new_saved and new_saved % 10 == 0:
            checkpoint()

    checkpoint()
    return new_saved
