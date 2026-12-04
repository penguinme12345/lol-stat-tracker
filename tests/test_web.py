"""Tests for the hosted web app, using an in-memory fake of the Riot API."""

import os
import random
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lol_stat_tracker.riot_client import RiotAPIError
from lol_stat_tracker.web.app import create_app
from lol_stat_tracker.web.db import Base, Database
from lol_stat_tracker.web.models import Match, Player, PlayerMatch, pack, unpack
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

    def get_match_ids(self, puuid: str, count: int = 100, start: int = 0, queue: int | None = None) -> list[str]:
        self.calls.append("ids")
        if puuid.startswith("seed-"):
            # Crawled players: a few games of their own, beyond the looked-up player's.
            n = int(puuid.rsplit("-", 1)[1])
            return [f"NA1_{2000 + 10 * n + i}" for i in range(min(count, 4))]
        return self.ids[:count]

    def get_match(self, match_id: str) -> dict[str, Any]:
        self.calls.append(f"match:{match_id}")
        index = int(match_id.split("_")[1]) - 1000
        queue = 450 if self.aram_every and index % self.aram_every == 0 else 420
        return fake_match(match_id, index, queue_id=queue)

    def get_ranked_entries(self, platform: str, puuid: str) -> list[dict[str, Any]]:
        self.calls.append("rank")
        return [
            {"queueType": "RANKED_FLEX_SR", "tier": "SILVER", "rank": "I", "leaguePoints": 3},
            {
                "queueType": "RANKED_SOLO_5x5",
                "tier": "GOLD",
                "rank": "II",
                "leaguePoints": 41,
                "wins": 30,
                "losses": 28,
            },
        ]

    def get_league_page(self, platform: str, tier: str, division: str = "I", page: int = 1) -> list[dict[str, Any]]:
        self.calls.append(f"league:{tier}")
        return [{"puuid": f"seed-{tier}-{i}", "tier": tier, "rank": division} for i in range(3)]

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
    coaching = report["report"]["coaching"]
    assert coaching["summary"]
    assert coaching["form"]["games"] == 10
    assert coaching["evidence"]["games"] == 24
    assert "intelligence" not in report["report"]  # the legacy engine is gone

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
    intel = client.get(f"/api/players/{PUUID}/report").json()["report"]["coaching"]
    evidence = intel["evidence"]
    assert evidence["games"] == 24
    assert 0 < evidence["games_tested"] < 24
    assert evidence["reliability"] in {"low", "moderate", "high"}
    if evidence["reliability"] == "low":
        assert intel["what_ifs"] == []
        assert intel["model_source"] is None
        assert evidence["reasons"]


def test_rank_is_stored_and_tags_games(env) -> None:
    client, app, fake, db = env
    body = client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).json()
    run_worker(app)
    player = client.get(f"/api/players/{PUUID}").json()["player"]
    assert player["rank"] == {"tier": "GOLD", "division": "II", "lp": 41}
    with db.session() as session:
        assert session.get(Match, "NA1_1001").rank_tier == "GOLD"
        assert session.get(Match, "NA1_1000").rank_tier is None  # ARAM in the fake: not a ranked game
    assert body["job"]


def test_rank_failure_does_not_fail_sync(env) -> None:
    client, app, fake, _ = env

    def broken(*args, **kwargs):
        raise RiotAPIError("Forbidden", status_code=403)

    fake.get_ranked_entries = broken
    job = client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).json()["job"]
    run_worker(app)
    assert client.get(f"/api/jobs/{job['id']}").json()["status"] == "done"
    assert client.get(f"/api/players/{PUUID}").json()["player"]["rank"] is None


def test_rank_kept_when_lookup_fails_and_cleared_when_unranked(env) -> None:
    from lol_stat_tracker.web.models import Player

    client, app, fake, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)

    def broken(*args, **kwargs):
        raise RiotAPIError("Busy", status_code=503)

    def resync() -> dict:
        with db.session() as session:
            session.get(Player, PUUID).last_synced_at = None
        client.post(f"/api/players/{PUUID}/refresh")
        run_worker(app)
        return client.get(f"/api/players/{PUUID}").json()["player"]["rank"]

    fake.get_ranked_entries = broken
    assert resync()["tier"] == "GOLD"
    fake.get_ranked_entries = lambda *a, **k: []
    assert resync() is None


def test_population_pipeline_end_to_end(env) -> None:
    from lol_stat_tracker.web import population
    from lol_stat_tracker.web.crawler import Crawler
    from lol_stat_tracker.web.models import CrawlSeed, ParticipantGame

    client, app, fake, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)

    # Crawler: league page -> seeds -> each seed's recent games, one step at a time.
    crawler = Crawler(lambda region: fake, matches_per_hour=1000, platforms=("na1",), rng=random.Random(1))
    for _ in range(40):
        crawler.step(db.session)
    with db.session() as session:
        seeds = session.query(CrawlSeed).all()
        assert len(seeds) >= 3 and all(s.crawled_at for s in seeds[:3])
        crawled = session.get(Match, "NA1_2001")  # NA1_2000 is an ARAM game in the fake
        assert crawled is not None and crawled.rank_tier == seeds[0].tier and crawled.timeline is not None

    # Every participant of every cached game gets a feature row.
    worker = app.state.worker
    with db.session() as session:
        while population.extract_pending(session, limit=10):
            pass
        games = session.query(Match).filter(Match.timeline.is_not(None)).count()
        assert session.query(ParticipantGame).count() == games * 10

    worker.population_min_rows = 100
    worker.win_model_min_games = 10_000
    assert worker.train_models() is True
    with db.session() as session:
        from lol_stat_tracker.web.models import Player

        session.get(Player, PUUID).last_synced_at = None
    client.post(f"/api/players/{PUUID}/refresh")
    run_worker(app)
    comparison = client.get(f"/api/players/{PUUID}/report").json()["report"]["population"]
    assert comparison is not None
    assert comparison["role"] in {"MIDDLE", "TOP", "JUNGLE", "BOTTOM", "UTILITY"}
    stats = {s["stat"]: s for s in comparison["stats"]}
    assert "cs_per_min" in stats
    assert 0 <= stats["cs_per_min"]["percentile"] <= 100
    assert stats["deaths"]["better_than_pct"] == 100 - stats["deaths"]["percentile"]
    # Death patterns are compared as averages per game.
    assert set(comparison["death_means"]) >= {"deaths", "deaths_caught_alone", "deaths_before_enemy_objective"}

    # Rows from an older feature extraction are queued to be read again, then replaced.
    with db.session() as session:
        session.query(ParticipantGame).update({ParticipantGame.feature_version: 1})
    # The server's worker does this itself (once per start) before it trains on them.
    worker._stale_checked = False
    assert worker.background_step() is True
    with db.session() as session:
        assert population.mark_stale(session) == 0  # already queued by the worker
    while worker.background_step():
        pass
    with db.session() as session:
        from lol_stat_tracker.web.models import FEATURE_VERSION

        versions = {v for (v,) in session.query(ParticipantGame.feature_version).distinct()}
        assert versions == {FEATURE_VERSION}


def test_crawler_respects_hourly_budget(env) -> None:
    from lol_stat_tracker.web.crawler import Crawler

    _, _, fake, db = env
    now = [0.0]
    crawler = Crawler(
        lambda region: fake, matches_per_hour=2, platforms=("na1",), clock=lambda: now[0], rng=random.Random(0)
    )
    for _ in range(20):
        crawler.step(db.session)
    fetched = [c for c in fake.calls if c.startswith("match:")]
    assert len(fetched) == 2
    now[0] = 3601
    assert crawler.step(db.session) is True


def test_win_probability_does_not_retrain_past_the_cap(env) -> None:
    client, app, *_ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    worker = app.state.worker
    worker.win_model_min_games = 10
    worker.win_model_max_games = 12  # far below the 24 cached games
    assert worker.train_models() is True
    assert worker.train_models() is False


def test_game_mode_filters(env) -> None:
    from lol_stat_tracker.web import queues

    client, app, fake, _ = env
    # Every third game is Normal Draft, the rest Ranked Solo (ARAM games are skipped as before).
    original = fake.get_match

    def mixed(match_id: str) -> dict[str, Any]:
        payload = original(match_id)
        index = int(match_id.split("_")[1]) - 1000
        if payload["info"]["queueId"] == 420 and index % 3 == 0:
            payload["info"]["queueId"] = 400
        return payload

    fake.get_match = mixed
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)

    options = {q["key"]: q["games"] for q in client.get(f"/api/players/{PUUID}/queues").json()["queues"]}
    assert options["all"] == 24
    assert options["solo"] + options["draft"] == 24
    assert options["draft"] > 0
    assert "ranked" not in options  # no Flex games, so "ranked" would just repeat Solo

    draft = client.get(f"/api/players/{PUUID}/matches?limit=100&queue=draft").json()["matches"]
    assert len(draft) == options["draft"] and {m["queue_id"] for m in draft} == {400}
    champs = client.get(f"/api/players/{PUUID}/champions?queue=solo").json()["champions"]
    assert sum(c["games"] for c in champs) == options["solo"]

    report = client.get(f"/api/players/{PUUID}/report?queue=solo").json()
    assert report["queue"] == "solo"
    assert report["games_analyzed"] == options["solo"]
    assert report["report"]["basics"]["games"] == options["solo"]
    assert report["writeup_enabled"] is False
    # Cached with the main report, which doesn't leak the cache to clients.
    assert client.get(f"/api/players/{PUUID}/report?queue=solo").json() == report
    full = client.get(f"/api/players/{PUUID}/report").json()
    assert full["games_analyzed"] == 24 and "by_queue" not in full["report"]

    assert client.get(f"/api/players/{PUUID}/matches?queue=arena").status_code == 422
    assert queues.queue_ids("ranked") == {420, 440}


def test_throws_and_why_you_lost(env) -> None:
    client, app, *_ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    assert client.get(f"/api/players/{PUUID}/throws").json()["available"] is False

    app.state.worker.win_model_min_games = 20
    assert app.state.worker.train_models() is True

    tp = client.get(f"/api/players/{PUUID}/matches/NA1_1001").json()["win_probability"]["turning_points"]
    assert set(tp) == {"costly", "gains", "peak", "low"}
    assert all(p["swing"] < 0 for p in tp["costly"])

    throws = client.get(f"/api/players/{PUUID}/throws?games=10").json()
    assert throws["available"] is True
    assert throws["games"] == 10
    assert len(throws["per_game"]) == 10
    assert all(p["fault"] == "you" for p in throws["worst"])
    assert throws["thrown"] <= throws["losses"]


def test_player_is_rekeyed_after_an_api_key_change(env) -> None:
    """A new Riot key encrypts PUUIDs differently: the old one gets a 400, so the player is looked up again."""
    client, app, fake, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    assert client.get(f"/api/players/{PUUID}/report").status_code == 200

    new = "n" * 78
    original_match = fake.get_match

    def get_account(game_name, tag_line):
        return {"puuid": new, "gameName": "Tester", "tagLine": "NA1"}

    def get_match_ids(puuid, count=100, start=0, queue=None):
        if puuid == PUUID:
            raise RiotAPIError("Riot API rejected the request (400).", status_code=400)
        return fake.ids[:count]

    def get_match(match_id):
        payload = original_match(match_id)
        payload["metadata"]["participants"] = [new if p == PUUID else p for p in payload["metadata"]["participants"]]
        for p in payload["info"]["participants"]:
            if p["puuid"] == PUUID:
                p["puuid"] = new
        return payload

    fake.get_account, fake.get_match_ids, fake.get_match = get_account, get_match_ids, get_match
    with db.session() as session:
        session.get(Player, PUUID).last_synced_at = None  # skip the refresh cooldown
    job = client.post(f"/api/players/{PUUID}/refresh").json()["job"]
    run_worker(app)

    assert client.get(f"/api/jobs/{job['id']}").json()["status"] == "done"
    assert client.get(f"/api/players/{PUUID}").status_code == 404
    found = client.get("/api/lookup/na1/Tester-NA1").json()["player"]
    assert found["puuid"] == new and found["rank"] is not None
    # Cached games were fetched again so the new ID can be found in them, and the report was rebuilt.
    assert len(client.get(f"/api/players/{new}/matches?limit=100").json()["matches"]) == 24
    assert client.get(f"/api/players/{new}/report").json()["games_analyzed"] == 24
    with db.session() as session:
        assert session.query(PlayerMatch).filter_by(puuid=PUUID).count() == 0
