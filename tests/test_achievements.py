"""Achievements, role titles and the fun class line."""

from lol_stat_tracker.web import achievements, playstyle, role_titles
from lol_stat_tracker.web.models import AchievementStat, Match, PlayerAchievement, PlayerMatch
from tests.test_gamify import _player_games
from tests.test_web import PUUID, env, fake_match, run_worker  # noqa: F401  (env is a fixture)


def _game(**me):
    payload = fake_match("NA1_X", 1)
    target = next(p for p in payload["info"]["participants"] if p["puuid"] == PUUID)
    target.update(me)
    return payload, target


def test_feats_are_checked_on_one_participant() -> None:
    payload, me = _game(pentaKills=1, kills=20, deaths=0, assists=5, win=True, challenges={"soloKills": 6})
    earned = achievements.earned_in(payload, me)
    assert {"penta", "solo3", "solo6"} <= set(earned)
    assert "respawn15" not in earned
    # A game that doesn't count (another mode) gives nothing.
    other = fake_match("NA1_Y", 2, queue_id=450)
    assert achievements.for_player(other, PUUID) is None


def test_missing_challenge_block_never_fails() -> None:
    payload, me = _game(challenges=None)
    assert isinstance(achievements.earned_in(payload, me), list)


def test_sync_saves_badges_and_counts_each_game_once(env) -> None:  # noqa: F811
    client, app, _, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    with db.session() as session:
        assert session.query(Match).filter(Match.achievements_counted.is_(False)).count() == 0
        total = session.get(AchievementStat, achievements.TOTAL_KEY).games
        links = session.query(PlayerMatch).filter(PlayerMatch.puuid == PUUID, PlayerMatch.supported.is_(True)).all()
        # Every player in every counted game, and only games that count (other modes and remakes are skipped).
        assert links and total == len(links) * 10
        assert all(link.achievements is not None for link in links)
        badges = {r.key: r.count for r in session.query(PlayerAchievement).filter_by(puuid=PUUID)}
        expected: dict[str, int] = {}
        for link in links:
            for key in link.achievements:
                expected[key] = expected.get(key, 0) + 1
        assert badges == expected
        # Counting again is a no-op.
        match = session.get(Match, links[0].match_id)
        achievements.count_match(session, match)
        assert session.get(AchievementStat, achievements.TOTAL_KEY).games == total

    data = client.get(f"/api/players/{PUUID}/achievements").json()
    assert data["total"] == len(achievements.ACHIEVEMENTS)
    assert data["site_games"] == total
    first = data["achievements"][0]
    assert {"difficulty", "difficulty_measured", "game_rate", "players_rate", "earned", "count"} <= set(first)
    # Rates are only reported once enough games are counted.
    assert data["measured"] == (total >= achievements.MIN_GAMES_FOR_RARITY)
    rows = client.get(f"/api/players/{PUUID}/matches").json()["matches"]
    assert all("achievements" in r for r in rows)


def test_badges_are_never_dropped(env) -> None:  # noqa: F811
    client, app, _, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    with db.session() as session:
        session.add(PlayerAchievement(puuid=PUUID, key="penta", count=1, first_end_ms=1, last_end_ms=1))
    with db.session() as session:
        achievements.rebuild_player(session, PUUID)
    with db.session() as session:
        assert session.get(PlayerAchievement, (PUUID, "penta")) is not None


def test_difficulty_comes_from_measured_rate() -> None:
    assert achievements._difficulty(0.001, "rare") == ("mythic", True)
    assert achievements._difficulty(0.3, "epic") == ("common", True)
    assert achievements._difficulty(None, "epic") == ("epic", False)


def test_role_titles_use_only_that_roles_games() -> None:
    mid = _player_games(8, "MIDDLE")
    codex = {t["key"]: t for t in role_titles.titles(mid)}
    # 0.75 kill participation as mid clears Roam Lord's 65% bar.
    assert codex["mid_roam"]["earned"] and codex["mid_roam"]["group"] == "MIDDLE"
    # No jungle games: locked, with games still to play.
    assert not codex["jg_gank"]["earned"]
    assert "0 of 5" in codex["jg_gank"]["value"]
    assert len(codex) >= 40
    assert all(t["flavor"] for t in codex.values())


def test_class_is_role_flavoured_with_a_tagline() -> None:
    axes = [
        {"key": a["key"], "label": a["label"], "score": s}
        for a, s in zip(playstyle.AXES, [90, 80, 60, 55, 20, 50, 60, 40], strict=True)
    ]
    top = playstyle.player_class(axes, "TOP")
    assert top["name"] == "Bloodthirsty Juggernaut"
    assert top["tagline"] == "Hits like a truck, but plays with the lights off."
    assert top["weakest"] == "vision" and top["fix"]
    assert playstyle.player_class(axes, "UTILITY")["name"] == "Bloodthirsty Battle Mage"


def test_old_playstyle_versions_are_rebuilt(env) -> None:  # noqa: F811
    from lol_stat_tracker.web.models import PlayerReport

    client, app, _, db = env
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    run_worker(app)
    with db.session() as session:
        report = session.get(PlayerReport, PUUID)
        report.report = {**report.report, "playstyle": {"wheels": [], "titles": [], "earned": [], "benchmarks": False}}
    style = client.get(f"/api/players/{PUUID}/report").json()["report"]["playstyle"]
    assert style["version"] == playstyle.PLAYSTYLE_VERSION
    assert any(t.get("group") == "MIDDLE" for t in style["titles"])
