from typing import Any

import pytest

from lol_stat_tracker.riot_client import (
    RateLimiter,
    RiotAPIError,
    RiotClient,
    _parse_rate_limits,
    _parse_retry_after,
    resolve_region,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.ok = 200 <= status_code < 300

    def json(self) -> Any:
        return self._payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 30) -> FakeResponse:
        self.calls.append((url, params))
        return self.responses.pop(0)


class NoopLimiter(RateLimiter):
    def acquire(self) -> None:
        return None


def make_client(monkeypatch, responses: list[FakeResponse], region: str = "americas") -> tuple[RiotClient, FakeSession]:
    monkeypatch.delenv("RIOT_PROXY_URL", raising=False)
    client = RiotClient(api_key="RGAPI-test", region=region, rate_limiter=NoopLimiter(), sleep=lambda _: None)
    session = FakeSession(responses)
    client.session = session  # type: ignore[assignment]
    return client, session


@pytest.mark.parametrize(
    ("value", "expected"),
    [("americas", "americas"), ("NA1", "americas"), ("euw1", "europe"), ("kr", "asia"), ("oc1", "sea"), ("sea", "sea")],
)
def test_resolve_region(value: str, expected: str) -> None:
    assert resolve_region(value) == expected


def test_resolve_region_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        resolve_region("evil.example?")


def test_match_ids_paginate_past_100(monkeypatch) -> None:
    first = [f"NA1_{i}" for i in range(100)]
    second = [f"NA1_{i}" for i in range(100, 150)]
    client, session = make_client(monkeypatch, [FakeResponse(200, first), FakeResponse(200, second)])

    ids = client.get_match_ids("puuid", count=150)

    assert ids == first + second
    assert [params for _, params in session.calls] == [{"start": 0, "count": 100}, {"start": 100, "count": 50}]


def test_match_ids_stop_when_history_runs_out(monkeypatch) -> None:
    client, session = make_client(monkeypatch, [FakeResponse(200, ["NA1_1", "NA1_2"])])
    assert client.get_match_ids("puuid", count=300) == ["NA1_1", "NA1_2"]
    assert len(session.calls) == 1


def test_riot_id_is_url_encoded(monkeypatch) -> None:
    client, session = make_client(monkeypatch, [FakeResponse(200, {"puuid": "abc"})])
    client.get_puuid("Faker Fan/#1", "#NA1")
    url = session.calls[0][0]
    assert url.endswith("/riot/account/v1/accounts/by-riot-id/Faker%20Fan%2F%231/NA1")


def test_retries_429_then_succeeds(monkeypatch) -> None:
    client, session = make_client(
        monkeypatch,
        [FakeResponse(429, headers={"Retry-After": "not-a-number"}), FakeResponse(200, {"metadata": {}})],
    )
    assert client.get_match("NA1_1") == {"metadata": {}}
    assert len(session.calls) == 2


def test_forbidden_gives_readable_error(monkeypatch) -> None:
    client, _ = make_client(monkeypatch, [FakeResponse(403, {})])
    with pytest.raises(RiotAPIError) as excinfo:
        client.get_match("NA1_1")
    assert excinfo.value.status_code == 403
    assert "expire" in str(excinfo.value)


def test_sea_routing_uses_sea_host(monkeypatch) -> None:
    client, session = make_client(monkeypatch, [FakeResponse(200, {})], region="oc1")
    client.get_match("OC1_1")
    assert session.calls[0][0].startswith("https://sea.api.riotgames.com/")


def test_parse_helpers() -> None:
    assert _parse_retry_after("3") == 3.0
    assert _parse_retry_after(None) == 1.0
    assert _parse_retry_after("soon") == 1.0
    assert _parse_rate_limits("20:1,100:120") == ((20, 1.0), (100, 120.0))


def test_rate_limiter_waits_when_window_full() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(limits=((2, 10.0),), clock=lambda: now[0], sleep=fake_sleep)
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    assert sleeps == [10.0]


def test_league_endpoints_use_platform_host(monkeypatch) -> None:
    client, session = make_client(
        monkeypatch,
        [
            FakeResponse(200, [{"puuid": "a"}]),
            FakeResponse(200, {"entries": [{"puuid": "b"}]}),
            FakeResponse(200, [{"queueType": "RANKED_SOLO_5x5", "tier": "GOLD", "rank": "IV"}]),
            FakeResponse(200, []),
        ],
    )
    assert client.get_league_page("na1", "gold", "II", page=2) == [{"puuid": "a"}]
    assert client.get_league_page("br1", "MASTER") == [{"puuid": "b", "tier": "MASTER"}]
    client.get_ranked_entries("NA1", "p/1")
    client.get_match_ids("puuid", count=5, queue=420)
    urls = [url for url, _ in session.calls]
    assert urls[0] == "https://na1.api.riotgames.com/lol/league/v4/entries/RANKED_SOLO_5x5/GOLD/II"
    assert session.calls[0][1] == {"page": 2}
    assert urls[1] == "https://br1.api.riotgames.com/lol/league/v4/masterleagues/by-queue/RANKED_SOLO_5x5"
    assert urls[2] == "https://na1.api.riotgames.com/lol/league/v4/entries/by-puuid/p%2F1"
    assert session.calls[3][1] == {"start": 0, "count": 5, "queue": 420}


def test_league_rejects_server_outside_region(monkeypatch) -> None:
    client, _ = make_client(monkeypatch, [])
    with pytest.raises(ValueError):
        client.get_league_page("euw1", "GOLD")
