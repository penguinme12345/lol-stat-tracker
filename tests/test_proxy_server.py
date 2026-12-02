from fastapi.testclient import TestClient

import lol_stat_tracker.proxy_server as proxy
from lol_stat_tracker.proxy_server import app

AUTH = {"Authorization": "Bearer demo-secret"}


def _setup(monkeypatch) -> list[str]:
    monkeypatch.setenv("DEMO_ACCESS_TOKEN", "demo-secret")
    monkeypatch.setenv("RIOT_API_KEY", "RGAPI-test")
    proxy._rate_windows.clear()
    forwarded: list[str] = []

    def fake_forward(url, params=None):
        forwarded.append(url)
        return proxy.JSONResponse(content={"ok": True})

    monkeypatch.setattr(proxy, "_forward", fake_forward)
    return forwarded


def test_proxy_rejects_missing_token(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_ACCESS_TOKEN", "demo-secret")
    client = TestClient(app)
    response = client.get("/riot/matches/americas/NA1_123")
    assert response.status_code == 401


def test_proxy_rejects_wrong_token(monkeypatch) -> None:
    _setup(monkeypatch)
    response = TestClient(app).get("/riot/matches/americas/NA1_123", headers={"Authorization": "Bearer nope"})
    assert response.status_code == 401


def test_proxy_forwards_valid_request(monkeypatch) -> None:
    forwarded = _setup(monkeypatch)
    response = TestClient(app).get("/riot/matches/sea/OC1_123/timeline", headers=AUTH)
    assert response.status_code == 200
    assert forwarded == ["https://sea.api.riotgames.com/lol/match/v5/matches/OC1_123/timeline"]


def test_proxy_rejects_region_that_changes_host(monkeypatch) -> None:
    # "%3F" decodes to "?" which would turn the hostname into evil.example and leak the Riot key.
    forwarded = _setup(monkeypatch)
    response = TestClient(app).get("/riot/matches/evil.example%3F/NA1_123", headers=AUTH)
    assert response.status_code == 400
    assert forwarded == []


def test_proxy_rejects_bad_match_id(monkeypatch) -> None:
    forwarded = _setup(monkeypatch)
    response = TestClient(app).get("/riot/matches/americas/not-a-match", headers=AUTH)
    assert response.status_code == 400
    assert forwarded == []


def test_proxy_caps_match_id_count(monkeypatch) -> None:
    _setup(monkeypatch)
    puuid = "a" * 78
    response = TestClient(app).get(f"/riot/matches/by-puuid/americas/{puuid}/ids?count=500", headers=AUTH)
    assert response.status_code == 422
