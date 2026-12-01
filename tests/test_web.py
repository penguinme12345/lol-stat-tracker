"""Tests for the hosted web app, using an in-memory fake of the Riot API."""

import os
import random
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lol_stat_tracker.riot_client import RiotAPIError
from lol_stat_tracker.web.app import create_app
from lol_stat_tracker.web.db import Base, Database
from lol_stat_tracker.web.models import Match, PlayerMatch, pack, unpack
from lol_stat_tracker.web.settings import Settings

PUUID = "p" * 78


def get_settings_url(url: str) -> str:
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]


def fake_match(match_id: str, index: int, queue_id: int = 420) -> dict[str, Any]:
    rng = random.Random(index)
    win = rng.random() < 0.5
    participants = []
    for slot in range(10):
        team = 100 if slot < 5 else 200
        is_target = slot == 2
        participants.append(
            {
                "puuid": PUUID if is_target else f"other-{index}-{slot}",
                "participantId": slot + 1,
                "teamId": team,
                "teamPosition": ROLES[slot % 5],
                "championName": rng.choice(["Ahri", "Zed", "Akali"]) if is_target else "Garen",
                "win": win if team == 100 else not win,
                "kills": rng.randint(0, 12) + (3 if win and is_target else 0),
                "deaths": rng.randint(0, 9) + (0 if win or not is_target else 3),
                "assists": rng.randint(0, 15),
                "totalMinionsKilled": rng.randint(100, 250),
                "neutralMinionsKilled": rng.randint(0, 20),
                "totalDamageDealtToChampions": rng.randint(8000, 35000),
                "goldEarned": rng.randint(8000, 16000) + (2000 if win and is_target else 0),
                "visionScore": rng.randint(5, 40),
            }
        )
    return {
        "metadata": {"matchId": match_id, "participants": [p["puuid"] for p in participants]},
        "info": {
            "queueId": queue_id,
            "gameDuration": rng.randint(1300, 2200),
            "gameEndTimestamp": 1_700_000_000_000 + index * 3_600_000,
            "participants": participants,
            "teams": [{"teamId": 100, "objectives": {}}, {"teamId": 200, "objectives": {}}],
        },
    }


def fake_timeline(index: int, minutes: int = 25) -> dict[str, Any]:
    rng = random.Random(index * 7)
    edge = rng.uniform(-40, 60)  # gold/min advantage of participant 3 over lane opponent 8
    frames = []
    for minute in range(minutes + 1):
        participant_frames = {}
        for pid in range(1, 11):
            base = 500 + 380 * minute
            if pid == 3:
                base += edge * minute
            participant_frames[str(pid)] = {
                "totalGold": int(base + rng.uniform(-50, 50)),
                "xp": int(450 * minute),
                "minionsKilled": int(7 * minute),
                "jungleMinionsKilled": 0,
                "level": min(18, 1 + minute // 2),
            }
        events = []
        if minute == 6:
            events.append({"type": "CHAMPION_KILL", "timestamp": 6 * 60_000 + 5000, "killerId": 3, "victimId": 8})
        if minute == 12:
            events.append({"type": "CHAMPION_KILL", "timestamp": 12 * 60_000 + 9000, "killerId": 8, "victimId": 3})
        if minute == 15:
            events.append(
                {"type": "ELITE_MONSTER_KILL", "timestamp": 15 * 60_000, "monsterType": "DRAGON", "killerTeamId": 100}
            )
        if minute == 18:
            events.append(
                {"type": "BUILDING_KILL", "timestamp": 18 * 60_000, "buildingType": "TOWER_BUILDING", "teamId": 200}
            )
        frames.append({"timestamp": minute * 60_000, "participantFrames": participant_frames, "events": events})
    return {"metadata": {}, "info": {"frames": frames}}


class FakeRiot:
    def __init__(self, region: str, n_matches: int = 30, aram_every: int = 5) -> None:
        self.region = region
        self.calls: list[str] = []
        self.ids = [f"NA1_{1000 + i}" for i in range(n_matches)]
        self.aram_every = aram_every

    def get_account(self, game_name: str, tag_line: str) -> dict[str, Any]:
        self.calls.append("account")
        if game_name == "Nobody":
            raise RiotAPIError("Not found on Riot API (404).", status_code=404)
        return {"puuid": PUUID, "gameName": "Tester", "tagLine": "NA1"}

    def get_match_ids(self, puuid: str, count: int = 100, start: int = 0) -> list[str]:
        self.calls.append("ids")
        return self.ids[:count]

    def get_match(self, match_id: str) -> dict[str, Any]:
        self.calls.append(f"match:{match_id}")
        index = int(match_id.split("_")[1]) - 1000
        queue = 450 if self.aram_every and index % self.aram_every == 0 else 420
        return fake_match(match_id, index, queue_id=queue)

    def get_match_timeline(self, match_id: str) -> dict[str, Any]:
        self.calls.append(f"timeline:{match_id}")
        return fake_timeline(int(match_id.split("_")[1]) - 1000)


@pytest.fixture()
def env(tmp_path):
    # Set TEST_DATABASE_URL=postgresql://... to run these against Postgres instead of SQLite.
    url = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'web.db'}"
    db = Database(get_settings_url(url))
    Base.metadata.drop_all(db.engine)
    db.create_all()
    fake = FakeRiot("americas")
    settings = Settings(
        database_url="unused",
        riot_api_key="test",
        sync_match_count=30,
        refresh_cooldown_seconds=120,
        lookups_per_ip_per_minute=5,
        run_worker=False,
        trusted_proxy_hops=0,
        allowed_origins=(),
    )
    ui = tmp_path / "ui"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text("<title>LoL Coach Tracker</title>")
    (ui / "assets" / "app.js").write_text("console.log(1)")
    app = create_app(settings=settings, db=db, client_factory=lambda region: fake, start_worker=False, ui_dir=ui)
    with TestClient(app) as client:
        yield client, app, fake, db


def run_worker(app) -> None:
    while app.state.worker.run_once():
        pass


def test_single_page_app_served(env) -> None:
    client, *_ = env
    assert "LoL Coach Tracker" in client.get("/").text
    # Client-side routes fall back to index.html; assets are served as files; unknown API paths stay 404.
    assert "LoL Coach Tracker" in client.get("/p/na1/Tester-NA1/matches").text
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/api/nope").status_code == 404
    assert client.get("/../../etc/passwd").status_code in {200, 404}
    assert "root:" not in client.get("/..%2F..%2Fetc%2Fpasswd").text


def test_full_lookup_sync_and_report(env) -> None:
    client, app, fake, db = env
    response = client.post("/api/players", json={"riot_id": "tester#na1", "server": "na1"})
    assert response.status_code == 200
    body = response.json()
    assert body["player"]["riot_id"] == "Tester#NA1"
    assert body["job"]["status"] == "queued"
    assert body["job"]["queue_position"] == 1

    run_worker(app)

    job = client.get(f"/api/jobs/{body['job']['id']}").json()
    assert job["status"] == "done", job
    assert job["done"] == job["total"] == 30

    # ARAM games are stored but skipped, and their timelines are never fetched.
    assert "timeline:NA1_1000" not in fake.calls
    assert "timeline:NA1_1001" in fake.calls

    report = client.get(f"/api/players/{PUUID}/report").json()
    assert report["status"] == "ready"
    assert report["games_analyzed"] == 24
    intel = report["report"]["intelligence"]
    assert 0 <= intel["performance_index"] <= 100
    assert intel["focus_goal"]

    matches = client.get(f"/api/players/{PUUID}/matches?limit=5").json()["matches"]
    assert len(matches) == 5
    assert matches[0]["timestamp"] >= matches[1]["timestamp"]


def test_insufficient_games_report(env) -> None:
    client, app, fake, _ = env
    fake.ids = fake.ids[:8]
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    report = client.get(f"/api/players/{PUUID}/report").json()
    assert report["status"] == "insufficient_games"
    assert report["report"]["games_needed"] == 20


def test_matches_are_shared_and_not_refetched(env) -> None:
    client, app, fake, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    with db.session() as session:
        from lol_stat_tracker.web.models import Player

        session.get(Player, PUUID).last_synced_at = None  # skip cooldown
    fake.calls.clear()
    client.post(f"/api/players/{PUUID}/refresh")
    run_worker(app)
    assert not any(c.startswith("match:") for c in fake.calls)


def test_duplicate_lookup_reuses_queued_job(env) -> None:
    client, *_ = env
    first = client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).json()
    second = client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).json()
    assert first["job"]["id"] == second["job"]["id"]


def test_refresh_cooldown(env) -> None:
    client, app, *_ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    response = client.post(f"/api/players/{PUUID}/refresh")
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0


def test_lookup_rate_limit_per_ip(env) -> None:
    client, *_ = env
    codes = [client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).status_code for _ in range(6)]
    assert codes[:5] == [200] * 5
    assert codes[5] == 429


def test_unknown_player_and_bad_input(env) -> None:
    client, *_ = env
    assert client.post("/api/players", json={"riot_id": "Nobody#NA1", "server": "na1"}).status_code == 404
    assert client.post("/api/players", json={"riot_id": "no-tag", "server": "na1"}).status_code == 422
    assert client.post("/api/players", json={"riot_id": "A#B", "server": "mars"}).status_code == 422
    assert client.get("/api/players/unknown/report").status_code == 404


def test_shareable_lookup_does_not_call_riot(env) -> None:
    client, app, fake, _ = env
    assert client.get("/api/lookup/na1/Tester-NA1").status_code == 404
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    fake.calls.clear()
    found = client.get("/api/lookup/na1/tester-na1").json()
    assert found["player"]["puuid"] == PUUID
    assert fake.calls == []


def test_failed_sync_is_reported(env) -> None:
    client, app, fake, _ = env

    def broken(*args, **kwargs):
        raise RiotAPIError("Riot API is busy or unavailable. Try again in a minute.", status_code=503)

    fake.get_match_ids = broken
    job = client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).json()["job"]
    run_worker(app)
    job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "failed"
    assert "busy" in job["error"]


def test_payload_compression_roundtrip(env) -> None:
    _, _, _, db = env
    payload = fake_match("NA1_5", 5)
    with db.session() as session:
        session.add(Match(match_id="NA1_5", region="americas", payload=pack(payload)))
    with db.session() as session:
        assert unpack(session.get(Match, "NA1_5").payload) == payload
        assert session.query(PlayerMatch).count() == 0


def test_match_detail_and_champions(env) -> None:
    client, app, *_ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)

    detail = client.get(f"/api/players/{PUUID}/matches/NA1_1001").json()
    assert len(detail["scoreboard"]) == 10
    assert sum(p["is_player"] for p in detail["scoreboard"]) == 1
    assert sum(p["is_opponent"] for p in detail["scoreboard"]) == 1
    timeline = detail["timeline"]
    assert timeline["has_opponent"]
    assert detail["opponent_estimated"] is False  # roles line up in the fake data
    assert len(timeline["series"]) == 26
    assert {e["type"] for e in timeline["events"]} >= {"kill", "death", "dragon", "tower"}
    tower = next(e for e in timeline["events"] if e["type"] == "tower")
    assert tower["ally"] is True  # team 200 lost it, player is on 100

    assert client.get(f"/api/players/{PUUID}/matches/NA1_9999").status_code == 404

    champions = client.get(f"/api/players/{PUUID}/champions").json()["champions"]
    assert sum(c["games"] for c in champions) == 24
    assert {c["champion"] for c in champions} <= {"Ahri", "Zed", "Akali"}


def test_client_ip_ignores_spoofed_forwarded_entries() -> None:
    from starlette.requests import Request

    from lol_stat_tracker.web.app import resolve_client_ip

    def req(xff: str | None) -> Request:
        headers = [(b"x-forwarded-for", xff.encode())] if xff else []
        return Request({"type": "http", "headers": headers, "client": ("10.0.0.1", 1234)})

    # Behind one proxy, the client's own (spoofable) entries come first and the proxy's entry is last.
    assert resolve_client_ip(req("6.6.6.6, 203.0.113.9"), 1) == "203.0.113.9"
    assert resolve_client_ip(req("203.0.113.9"), 1) == "203.0.113.9"
    assert resolve_client_ip(req(None), 1) == "10.0.0.1"
    assert resolve_client_ip(req("6.6.6.6"), 0) == "10.0.0.1"


def test_sqlite_data_directory_is_created(tmp_path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'nested' / 'dir' / 'web.db'}")
    app = create_app(
        settings=Settings(database_url="unused", riot_api_key="t", run_worker=False, trusted_proxy_hops=0),
        db=db,
        start_worker=False,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert (tmp_path / "nested" / "dir" / "web.db").exists()


def test_win_probability_trains_from_cached_games(env) -> None:
    client, app, fake, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)

    detail = client.get(f"/api/players/{PUUID}/matches/NA1_1001").json()
    assert detail["win_probability"] == {"available": False, "games_cached": 24, "games_needed": 150}

    worker = app.state.worker
    worker.win_model_min_games = 20
    assert worker.train_models() is True
    assert worker.train_models() is False  # nothing new since

    detail = client.get(f"/api/players/{PUUID}/matches/NA1_1001").json()
    wp = detail["win_probability"]
    assert wp["available"] is True
    assert len(wp["series"]) == 26
    assert all(0 <= p["win_prob"] <= 1 for p in wp["series"])
    assert wp["model"]["games"] == 24
    assert {m["text"] for m in wp["moments"]} >= {"You died"}


def test_report_includes_model_evidence(env) -> None:
    client, app, *_ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    intel = client.get(f"/api/players/{PUUID}/report").json()["report"]["intelligence"]
    evidence = intel["evidence"]
    assert evidence["games"] == 24
    assert 0 < evidence["games_tested"] < 24
    assert evidence["reliability"] in {"low", "moderate", "high"}
    if evidence["reliability"] == "low":
        assert intel["counterfactual_deltas"] == []
        assert evidence["reasons"]


def test_win_probability_does_not_retrain_past_the_cap(env) -> None:
    client, app, *_ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    worker = app.state.worker
    worker.win_model_min_games = 10
    worker.win_model_max_games = 12  # far below the 24 cached games
    assert worker.train_models() is True
    assert worker.train_models() is False
