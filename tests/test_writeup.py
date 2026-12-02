"""Tests for the optional AI write-up, with a fake Anthropic client (no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_web import PUUID, FakeRiot

from lol_stat_tracker.web import writeup
from lol_stat_tracker.web.app import create_app
from lol_stat_tracker.web.db import Database
from lol_stat_tracker.web.models import Base
from lol_stat_tracker.web.settings import Settings


class FakeMessages:
    def __init__(self, text: str = "", stop_reason: str = "end_turn") -> None:
        self.text = text
        self.stop_reason = stop_reason
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=self.text)])


def fake_client(messages: FakeMessages) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def make_app(tmp_path, writer: writeup.Writer | None):
    db = Database(f"sqlite:///{tmp_path / 'web.db'}")
    Base.metadata.drop_all(db.engine)
    db.create_all()
    fake = FakeRiot("americas")
    settings = Settings(
        database_url="unused",
        riot_api_key="test",
        sync_match_count=30,
        refresh_cooldown_seconds=0,
        lookups_per_ip_per_minute=50,
        run_worker=False,
        trusted_proxy_hops=0,
        allowed_origins=(),
    )
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<title>x</title>")
    return create_app(
        settings=settings, db=db, client_factory=lambda r: fake, start_worker=False, ui_dir=ui, writer=writer
    )


def synced(app) -> TestClient:
    client = TestClient(app)
    client.post("/api/players", json={"riot_id": "Tester#NA1", "server": "na1"})
    while app.state.worker.run_once():
        pass
    return client


GOOD = "Your focus is simple: fewer deaths early. Look at your last 10 games."


def test_writeup_is_off_by_default(tmp_path) -> None:
    client = synced(make_app(tmp_path, None))
    assert client.get(f"/api/players/{PUUID}/report").json()["writeup_enabled"] is False
    assert client.post(f"/api/players/{PUUID}/writeup").status_code == 404


def test_writeup_made_once_and_stored(tmp_path) -> None:
    messages = FakeMessages(GOOD)
    app = make_app(tmp_path, writeup.Writer(fake_client(messages), "claude-opus-5-5"))
    client = synced(app)
    assert client.get(f"/api/players/{PUUID}/report").json()["writeup_enabled"] is True

    first = client.post(f"/api/players/{PUUID}/writeup").json()
    assert first["text"] == GOOD and first["cached"] is False
    again = client.post(f"/api/players/{PUUID}/writeup").json()
    assert again["cached"] is True and again["text"] == GOOD
    assert len(messages.calls) == 1
    assert client.get(f"/api/players/{PUUID}/report").json()["report"]["writeup"]["text"] == GOOD

    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["fallbacks"] == "default"
    # It only gets the computed analysis, never raw games.
    assert "match_id" not in call["messages"][0]["content"]
    assert "focus" in call["messages"][0]["content"] or "summary" in call["messages"][0]["content"]


def test_writeup_with_made_up_numbers_is_rejected(tmp_path) -> None:
    messages = FakeMessages("Cut your deaths and you'll win 87.3% more games.")
    client = synced(make_app(tmp_path, writeup.Writer(fake_client(messages), "claude-opus-5-5")))
    response = client.post(f"/api/players/{PUUID}/writeup")
    assert response.status_code == 503 and "didn't match" in response.json()["detail"]
    assert "writeup" not in client.get(f"/api/players/{PUUID}/report").json()["report"]


def test_writeup_refusal() -> None:
    refused = writeup.Writer(fake_client(FakeMessages("", stop_reason="refusal")), "claude-opus-5-5")
    with pytest.raises(writeup.WriteupUnavailable):
        refused.write({"summary": "x"})


def test_daily_cap_and_claims_are_shared_through_the_database(tmp_path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'cap.db'}")
    db.create_all()
    assert writeup.reserve_daily_slot(db, 2) and writeup.reserve_daily_slot(db, 2)
    assert not writeup.reserve_daily_slot(db, 2)
    # A second app process sees the same claim.
    other = Database(f"sqlite:///{tmp_path / 'cap.db'}")
    assert writeup.claim(db, PUUID) and not writeup.claim(other, PUUID)
    writeup.release(db, PUUID)
    assert writeup.claim(other, PUUID)


def test_cap_reached_and_in_flight_requests_are_refused(tmp_path) -> None:
    messages = FakeMessages(GOOD)
    app = make_app(tmp_path, writeup.Writer(fake_client(messages), "claude-opus-5-5"))
    client = synced(app)
    writeup.claim(app.state.db, PUUID)
    assert client.post(f"/api/players/{PUUID}/writeup").status_code == 409
    writeup.release(app.state.db, PUUID)
    for _ in range(200):
        writeup.reserve_daily_slot(app.state.db, 200)
    response = client.post(f"/api/players/{PUUID}/writeup")
    assert response.status_code == 503 and "used up" in response.json()["detail"]
    assert messages.calls == []


def test_note_for_a_replaced_report_is_not_returned(tmp_path) -> None:
    from lol_stat_tracker.web import service

    holder: dict[str, Any] = {}

    class SyncDuringWrite(FakeMessages):
        def create(self, **kwargs: Any) -> Any:
            # A sync finishes while the note is being written.
            with holder["app"].state.db.session() as session:
                service.build_report(session, PUUID)
            return super().create(**kwargs)

    holder["app"] = make_app(tmp_path, writeup.Writer(fake_client(SyncDuringWrite(GOOD)), "claude-opus-5-5"))
    client = synced(holder["app"])
    response = client.post(f"/api/players/{PUUID}/writeup")
    assert response.status_code == 409 and "just updated" in response.json()["detail"]
    assert "writeup" not in client.get(f"/api/players/{PUUID}/report").json()["report"]


def test_unsupported_numbers() -> None:
    given = {"recent": 0.634, "deaths": 3.84, "pct": 73}
    assert writeup.unsupported_numbers("You win 63% and die 3.8 times, beating 73% of games.", given) == []
    assert writeup.unsupported_numbers("That's worth 42 more wins.", given) == [42.0]
    # Small numbers aren't waved through; they have to be in the facts too.
    assert writeup.unsupported_numbers("Aim for 12 wards.", given) == [12.0]
    assert writeup.unsupported_numbers("Over your last 10 games", {"last_10_games": 2.5}) == []


def test_other_models_skip_the_fallback() -> None:
    messages = FakeMessages("Fine.")
    writeup.Writer(fake_client(messages), "claude-haiku-5-5").write({"summary": "x"})
    assert "fallbacks" not in messages.calls[0]


def test_facts_carry_next_habits_and_how_deaths_happen() -> None:
    report = {
        "coaching": {
            "summary": "s",
            "form": {"text": "6 wins in your last 10 games."},
            "focus": {"headline": "Stop getting caught alone: 0.9 a game or fewer", "why": "w", "tip": "t"},
            "next_up": [{"headline": "Get your vision score per minute up to 0.9", "why": "You average 0.7."}],
            "deaths": {
                "patterns": [
                    {"text": "1.4 deaths caught alone per game (25% of your deaths).", "stands_out": True},
                    {"text": "0.1 lost 1v1s per game (2% of your deaths).", "stands_out": False},
                ]
            },
        }
    }
    given = writeup.facts(report, 20)
    assert given["also_work_on"] == [{"goal": "Get your vision score per minute up to 0.9", "why": "You average 0.7."}]
    assert given["how_you_die"] == ["1.4 deaths caught alone per game (25% of your deaths)."]
    assert (
        writeup.unsupported_numbers("You get caught alone 1.4 times a game, a quarter (25%) of your deaths.", given)
        == []
    )
