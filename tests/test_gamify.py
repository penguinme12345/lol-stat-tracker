"""Playstyle wheel, titles, per-game tags, matchup pool and LP history."""

import random

import pandas as pd

from lol_stat_tracker.ml import population
from lol_stat_tracker.web import game_tags, lp, playstyle
from lol_stat_tracker.web.models import Player, RankSnapshot
from tests.test_web import PUUID, env, fake_match, run_worker  # noqa: F401  (env is a fixture)


def _population_frame(n: int = 400) -> pd.DataFrame:
    rng = random.Random(3)
    rows = []
    for i in range(n):
        for role in population.ROLES:
            rows.append(
                {
                    "match_id": f"M{i}",
                    "role": role,
                    "tier": "GOLD",
                    "win": rng.random() < 0.5,
                    "cs_per_min": rng.uniform(4, 9),
                    "cs_10": rng.uniform(40, 90),
                    "gold_diff_10": rng.uniform(-800, 800),
                    "xp_diff_10": rng.uniform(-600, 600),
                    "deaths": rng.randint(0, 10),
                    "deaths_before_15": rng.randint(0, 4),
                    "kill_participation": rng.uniform(0.2, 0.8),
                    "damage_per_min": rng.uniform(300, 1100),
                    "vision_per_min": rng.uniform(0.3, 2.5),
                    "control_wards_per_game": rng.randint(0, 5),
                    "dragon_participation_rate": rng.uniform(0, 1),
                    "turret_participation_rate": rng.uniform(0, 1),
                    "solo_kills": rng.randint(0, 4),
                    "kill_share": rng.uniform(0, 0.5),
                }
            )
    return pd.DataFrame(rows)


def _player_games(n: int = 12, role: str = "MIDDLE") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": f"P{i}",
                "timestamp": i,
                "role": role,
                "champion": "Ahri" if i % 3 else "Zed",
                "win": int(i % 4 != 0),
                "kills": 8,
                "deaths": 1,
                "assists": 9,
                "cs_per_min": 8.8,
                "cs_10": 88,
                "gold_diff_10": 700,
                "xp_diff_10": 500,
                "deaths_before_15": 0,
                "kill_participation": 0.75,
                "damage_per_min": 1050,
                "vision_per_min": 0.5,
                "control_wards_per_game": 0,
                "dragon_participation_rate": 0.5,
                "turret_participation_rate": 0.5,
                "solo_kills": 3,
                "kill_share": 0.4,
                "gold_diff_15": 1200,
                "multikill_score": 1,
            }
            for i in range(n)
        ]
    )


def test_wheel_class_and_titles_follow_the_stats() -> None:
    benchmarks = population.build_benchmarks(_population_frame())
    style = playstyle.build(_player_games(), benchmarks, "GOLD")
    wheel = style["wheels"][0]
    assert wheel["role"] == "MIDDLE"
    scores = {a["key"]: a["score"] for a in wheel["axes"]}
    assert scores["combat"] > 85 and scores["survival"] > 85 and scores["vision"] < 30
    assert wheel["class"]["name"] != "Apprentice"
    # Every title says what earns it and shows the player's number.
    by_key = {t["key"]: t for t in style["titles"]}
    assert by_key["axis_combat"]["earned"] and "Firepower" in by_key["axis_combat"]["rule"]
    assert not by_key["axis_vision"]["earned"]
    assert by_key["lamplighter"]["value"] == "0.0 per game"
    assert by_key["axis_combat"]["key"] in style["earned"]


def test_wheel_skips_axes_old_benchmarks_dont_have() -> None:
    frame = _population_frame().drop(columns=["solo_kills", "kill_share"])
    style = playstyle.build(_player_games(), population.build_benchmarks(frame), "GOLD")
    axes = {a["key"]: a for a in style["wheels"][0]["axes"]}
    assert axes["aggression"]["score"] is None
    assert axes["combat"]["score"] is not None


def test_no_benchmarks_still_gives_titles() -> None:
    style = playstyle.build(_player_games(), None, None)
    assert style["wheels"] == []
    assert any(t["key"] == "climber" for t in style["titles"])


def test_game_tags_have_rules_and_values() -> None:
    tags = game_tags.tags(
        {
            "role": "MIDDLE",
            "win": 1,
            "duration_min": 28,
            "kills": 9,
            "deaths": 0,
            "assists": 7,
            "damage_share": 0.34,
            "gold_diff_15": -1500,
            "cs_per_min": 9.1,
        }
    )
    labels = [t["label"] for t in tags]
    assert labels[:2] == ["Untouchable", "Carry Mode"]
    assert "Comeback" in labels and "Harvest Moon" in labels
    assert all(t["rule"] and t["value"] for t in tags)
    # Supports aren't judged on farm.
    assert not any(
        t["label"] == "Starving" for t in game_tags.tags({"role": "UTILITY", "cs_per_min": 1, "duration_min": 30})
    )


def test_matches_have_tags_and_matchups_group_by_opponent(env) -> None:  # noqa: F811
    client, app, _, _ = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    matches = client.get(f"/api/players/{PUUID}/matches?limit=5").json()["matches"]
    assert all("tags" in m for m in matches)
    body = client.get(f"/api/players/{PUUID}/matchups").json()
    assert body["matchups"][0]["opponent"] == "Garen"
    assert body["matchups"][0]["games"] == body["games"]
    assert {r["role"] for r in body["roles"]} == {"MIDDLE"}
    assert client.get(f"/api/players/{PUUID}/matchups?role=TOP").json()["matchups"] == []
    report = client.get(f"/api/players/{PUUID}/report").json()["report"]
    assert "playstyle" in report and report["playstyle"]["titles"]


def test_ladder_value_round_trips() -> None:
    for tier, div, points in [("GOLD", "II", 41), ("IRON", "IV", 0), ("DIAMOND", "I", 99)]:
        assert lp.rank_at(lp.ladder_value(tier, div, points)) == {"tier": tier, "division": div, "lp": points}
    assert lp.rank_at(lp.ladder_value("MASTER", None, 120), "MASTER") == {"tier": "MASTER", "division": None, "lp": 120}


def test_lp_history_exact_split_and_estimated(env) -> None:  # noqa: F811
    client, app, fake, db = env
    assert client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"}).status_code == 200
    run_worker(app)
    first = client.get(f"/api/players/{PUUID}/lp").json()
    assert first["available"] and first["snapshots"] == 1
    # Before tracking started, every game is walked back from the first snapshot.
    assert {p["kind"] for p in first["points"]} == {"estimated"}
    assert first["points"][-1]["rank"] == {"tier": "GOLD", "division": "II", "lp": 41}

    wins, losses, points = 30, 28, 41

    def play(new_ids: list[str], won: int, lost: int, lp_after: int) -> dict:
        nonlocal wins, losses
        wins, losses = wins + won, losses + lost
        fake.ids = new_ids + fake.ids
        fake.get_ranked_entries = lambda *a, **k: [
            {
                "queueType": "RANKED_SOLO_5x5",
                "tier": "GOLD",
                "rank": "II",
                "leaguePoints": lp_after,
                "wins": wins,
                "losses": losses,
            }
        ]
        with db.session() as session:
            session.get(Player, PUUID).last_synced_at = None
        client.post(f"/api/players/{PUUID}/refresh")
        run_worker(app)
        return client.get(f"/api/players/{PUUID}/lp").json()

    # NA1_1031 is a ranked game in the fake (every 5th is ARAM). One game since the last update: exact.
    result = "W" if fake_match("x", 31)["info"]["participants"][2]["win"] else "L"
    after = play(["NA1_1031"], int(result == "W"), int(result == "L"), points + (22 if result == "W" else -18))
    last = after["points"][-1]
    assert last["match_id"] == "NA1_1031" and last["kind"] == "exact"
    assert last["lp_change"] == (22 if result == "W" else -18)
    assert after["summary"]["exact_games"] == 1

    # Two games at once: the total is known, the split is marked.
    two = play(["NA1_1032", "NA1_1033"], 1, 1, last["rank"]["lp"] + 4)
    kinds = {p["match_id"]: p["kind"] for p in two["points"]}
    assert kinds["NA1_1032"] == kinds["NA1_1033"] == "split"
    assert two["points"][-1]["rank"]["lp"] == last["rank"]["lp"] + 4

    # Matches and matchups carry the LP change for tracked games only.
    rows = client.get(f"/api/players/{PUUID}/matches?limit=50").json()["matches"]
    by_id = {r["match_id"]: r for r in rows}
    assert by_id["NA1_1031"]["lp"]["estimated"] is False
    assert by_id["NA1_1032"]["lp"]["estimated"] is True
    assert by_id["NA1_1001"]["lp"] is None
    with db.session() as session:
        assert session.query(RankSnapshot).count() == 3


def test_unchanged_rank_adds_no_snapshot(env) -> None:  # noqa: F811
    client, app, _, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    with db.session() as session:
        session.get(Player, PUUID).last_synced_at = None
    client.post(f"/api/players/{PUUID}/refresh")
    run_worker(app)
    with db.session() as session:
        assert session.query(RankSnapshot).count() == 1


def test_split_shares_are_whole_and_add_up() -> None:
    assert lp._whole([1.5, 1.5], 3) in ([2, 1], [1, 2])
    assert sum(lp._whole([21.4, -18.7, 21.4, -18.7], 5)) == 5


def _seed_history(db, snaps: list[dict], game_ends: list[tuple[str, int, bool]]):
    """Player with Ranked Solo games (match_id, end_ms, win) and the given snapshots, straight into the database."""
    from datetime import UTC, datetime

    from lol_stat_tracker.web.models import Match, PlayerMatch

    with db.session() as session:
        session.add(
            Player(
                puuid=PUUID,
                game_name="T",
                tag_line="NA1",
                riot_id_key="t#na1",
                platform="na1",
                region="americas",
                tier=snaps[-1]["tier"] if snaps[-1].get("ranked", True) else None,
            )
        )
        session.flush()
        for match_id, end, win in game_ends:
            session.add(Match(match_id=match_id, region="americas", queue_id=420, game_end_ms=end, payload=b""))
            session.flush()
            session.add(
                PlayerMatch(puuid=PUUID, match_id=match_id, game_end_ms=end, supported=True, features={"win": int(win)})
            )
        for i, snap in enumerate(snaps):
            fields = {k: v for k, v in snap.items() if k != "ranked"}
            session.add(RankSnapshot(puuid=PUUID, taken_at=datetime(2026, 1, 1 + i, tzinfo=UTC), **fields))


def test_season_reset_starts_a_new_baseline(env) -> None:  # noqa: F811
    _, _, _, db = env
    _seed_history(
        db,
        [
            {"last_game_end_ms": 10, "tier": "GOLD", "division": "I", "lp": 80, "wins": 100, "losses": 90},
            # New season: counters reset, placed in Silver after two games.
            {"last_game_end_ms": 30, "tier": "SILVER", "division": "II", "lp": 10, "wins": 1, "losses": 1},
            {"last_game_end_ms": 40, "tier": "SILVER", "division": "II", "lp": 32, "wins": 2, "losses": 1},
        ],
        [("A", 10, True), ("B", 20, True), ("C", 30, False), ("D", 40, True)],
    )
    with db.session() as session:
        history = lp.history(session, PUUID, opponents=False)
    by_id = {p["match_id"]: p for p in history["points"]}
    assert by_id["B"]["kind"] == by_id["C"]["kind"] == "estimated"  # placements aren't charged the rank drop
    assert abs(by_id["B"]["lp_change"]) < 50 and abs(by_id["C"]["lp_change"]) < 50
    assert by_id["C"]["rank"] == {"tier": "SILVER", "division": "II", "lp": 10}
    assert by_id["D"]["kind"] == "exact" and by_id["D"]["lp_change"] == 22


def test_unranked_now_and_apex_tier_per_point(env) -> None:  # noqa: F811
    _, _, _, db = env
    _seed_history(
        db,
        [
            {"last_game_end_ms": 10, "tier": "MASTER", "division": None, "lp": 150, "wins": 50, "losses": 40},
            {"last_game_end_ms": 20, "tier": "GRANDMASTER", "division": None, "lp": 420, "wins": 51, "losses": 40},
            {"last_game_end_ms": 30, "tier": "GRANDMASTER", "division": None, "lp": 450, "wins": 52, "losses": 40},
            {
                "ranked": False,
                "last_game_end_ms": 30,
                "tier": "GRANDMASTER",
                "division": None,
                "lp": 450,
                "wins": 52,
                "losses": 40,
            },
        ],
        [("A", 10, True), ("B", 20, True), ("C", 30, True)],
    )
    with db.session() as session:
        history = lp.history(session, PUUID, opponents=False)
    by_id = {p["match_id"]: p for p in history["points"]}
    assert by_id["A"]["rank"]["tier"] == "MASTER"
    assert by_id["C"]["rank"]["tier"] == "GRANDMASTER"
    assert history["current"] is None


def test_old_reports_get_a_playstyle_without_an_update(env) -> None:  # noqa: F811
    from lol_stat_tracker.web.models import PlayerReport

    client, app, _, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    client.get(f"/api/players/{PUUID}/report?queue=solo")
    with db.session() as session:
        report = session.get(PlayerReport, PUUID)
        body = dict(report.report)
        body.pop("playstyle")
        by_queue = {
            k: {**v, "report": {x: y for x, y in v["report"].items() if x != "playstyle"}}
            for k, v in body["by_queue"].items()
        }
        report.report = {**body, "by_queue": by_queue}
    for queue in ("all", "solo"):
        style = client.get(f"/api/players/{PUUID}/report?queue={queue}").json()["report"]["playstyle"]
        assert style["titles"]
    with db.session() as session:
        stored = session.get(PlayerReport, PUUID).report
        assert "playstyle" in stored and "playstyle" in stored["by_queue"]["solo"]["report"]
