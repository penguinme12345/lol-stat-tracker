import json
from pathlib import Path

from fastapi.testclient import TestClient

import lol_stat_tracker.api as api_module
from lol_stat_tracker.api import app


def test_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_intelligence_report_contract(monkeypatch) -> None:
    payload = {
        "summary": "6 wins in your last 10 games.",
        "performance": {"value": None, "basis": None, "text": "n/a"},
        "focus": {"stat": "deaths", "headline": "Get your deaths per game down to 4.0"},
        "strengths": [],
        "weaknesses": [],
        "form": {"last": [1, 0], "wins": 1, "games": 2, "streak": 1, "streak_kind": "loss", "text": "x"},
        "what_ifs": [],
        "personal_adjustment": None,
        "evidence": {"reliability": "low", "reasons": []},
        "model_source": None,
    }
    monkeypatch.setattr(api_module, "intelligence_report_payload", lambda: payload)
    response = TestClient(app).get("/api/intelligence/report")
    assert response.status_code == 200
    assert response.json() == payload


def test_timeline_summary_endpoint(monkeypatch, tmp_path: Path) -> None:
    raw_dir = tmp_path / "matches"
    timeline_dir = tmp_path / "timelines"
    raw_dir.mkdir(parents=True)
    timeline_dir.mkdir(parents=True)
    manifest_path = tmp_path / "manifest.json"

    match_id = "NA1_5012345678"
    target_puuid = "target-puuid"
    match_payload = {
        "metadata": {"matchId": match_id, "participants": [target_puuid, "enemy"]},
        "info": {
            "gameDuration": 1800,
            "participants": [
                {
                    "puuid": target_puuid,
                    "participantId": 1,
                    "teamId": 100,
                    "teamPosition": "MIDDLE",
                    "individualPosition": "MIDDLE",
                },
                {
                    "puuid": "enemy",
                    "participantId": 6,
                    "teamId": 200,
                    "teamPosition": "MIDDLE",
                    "individualPosition": "MIDDLE",
                },
            ],
        },
    }
    timeline_payload = {
        "info": {
            "frames": [
                {
                    "timestamp": 600000,
                    "participantFrames": {
                        "1": {"totalGold": 3500, "xp": 4200, "minionsKilled": 80, "jungleMinionsKilled": 5, "level": 9},
                        "6": {"totalGold": 3000, "xp": 3800, "minionsKilled": 70, "jungleMinionsKilled": 3, "level": 8},
                    },
                    "events": [],
                }
            ]
        }
    }

    (raw_dir / f"{match_id}.json").write_text(json.dumps(match_payload), encoding="utf-8")
    (timeline_dir / f"{match_id}.json").write_text(json.dumps(timeline_payload), encoding="utf-8")
    manifest_path.write_text(json.dumps({"target_puuid": target_puuid}), encoding="utf-8")

    monkeypatch.setattr(api_module, "RAW_DIR", raw_dir)
    monkeypatch.setattr(api_module, "TIMELINE_DIR", timeline_dir)
    monkeypatch.setattr(api_module, "MANIFEST_PATH", manifest_path)

    client = TestClient(app)
    response = client.get(f"/api/matches/{match_id}/timeline/summary")
    assert response.status_code == 200
    payload = response.json()
    assert payload["match_id"] == match_id
    assert "highlights" in payload


def test_cors_does_not_allow_arbitrary_websites() -> None:
    client = TestClient(app)
    response = client.options(
        "/sync",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert response.headers.get("access-control-allow-origin") != "*"
    assert response.headers.get("access-control-allow-origin") != "https://evil.example"


def test_invalid_match_id_rejected() -> None:
    client = TestClient(app)
    response = client.get("/api/matches/..%2F..%2Fsecrets/timeline/raw")
    assert response.status_code in {400, 404}


def test_sync_rejects_unknown_region() -> None:
    client = TestClient(app)
    response = client.post("/sync", json={"game_name": "a", "tag_line": "b", "region": "mars"})
    assert response.status_code == 422


def test_sync_accepts_server_and_hides_riot_details(monkeypatch) -> None:
    from lol_stat_tracker.riot_client import RiotAPIError

    seen = {}

    def fake_ingest(**kwargs):
        seen.update(kwargs)
        raise RiotAPIError("Not found on Riot API (404).", status_code=404)

    monkeypatch.setattr(api_module, "ingest_matches", fake_ingest)
    response = TestClient(app).post("/sync", json={"game_name": "a", "tag_line": "b", "region": "oc1"})
    assert response.status_code == 404
    assert seen["region"] == "sea"
    assert "api_key" not in seen


def test_unexpected_errors_are_not_leaked(monkeypatch) -> None:
    def boom():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(api_module, "build_dataset", boom)
    response = TestClient(app, raise_server_exceptions=False).post("/build")
    assert response.status_code == 500
    assert "secret" not in response.text
