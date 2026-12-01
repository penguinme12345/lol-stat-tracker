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


GOOD = "Your focus is simple: fewer deaths early. You won 4 of your last 10 games."


def test_writeup_is_off_by_default(tmp_path) -> None:
    client = synced(make_app(tmp_path, None))
    assert client.get(f"/api/players/{PUUID}/report").json()["writeup_enabled"] is False
    assert client.post(f"/api/players/{PUUID}/writeup").status_code == 404


def test_writeup_made_once_and_stored(tmp_path) -> None:
    messages = FakeMessages(GOOD)
    app = make_app(tmp_path, writeup.Writer(fake_client(messages), "claude-opus-5-5", per_day=10))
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
    client = synced(make_app(tmp_path, writeup.Writer(fake_client(messages), "claude-opus-5-5", per_day=10)))
    response = client.post(f"/api/players/{PUUID}/writeup")
    assert response.status_code == 503 and "didn't match" in response.json()["detail"]
    assert "writeup" not in client.get(f"/api/players/{PUUID}/report").json()["report"]


def test_writeup_refusal_and_daily_cap(tmp_path) -> None:
    refused = writeup.Writer(fake_client(FakeMessages("", stop_reason="refusal")), "claude-opus-5-5", per_day=1)
    with pytest.raises(writeup.WriteupUnavailable):
        refused.write({"summary": "x"})
    with pytest.raises(writeup.WriteupUnavailable, match="used up"):
        refused.write({"summary": "x"})


def test_unsupported_numbers() -> None:
    given = {"recent": 0.634, "deaths": 3.84, "pct": 73}
    assert writeup.unsupported_numbers("You win 63% and die 3.8 times, beating 73% of games.", given) == []
    assert writeup.unsupported_numbers("That's worth 42 more wins.", given) == [42.0]


def test_other_models_skip_the_fallback() -> None:
    messages = FakeMessages("Fine.")
    writeup.Writer(fake_client(messages), "claude-haiku-5-5", per_day=5).write({"summary": "x"})
    assert "fallbacks" not in messages.calls[0]
