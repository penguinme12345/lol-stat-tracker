"""Lightweight Riot API proxy for demo distribution."""

from __future__ import annotations

import hmac
import os
import re
import time
from collections import defaultdict, deque
from typing import Any
from urllib.parse import quote

import requests
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="LoL Coach Tracker Riot Proxy", version="1.0.0")

_session = requests.Session()
_rate_windows: dict[str, deque[float]] = defaultdict(deque)


def _env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise HTTPException(status_code=500, detail=f"Server missing required env var: {name}")
    return value


ALLOWED_REGIONS = {"americas", "europe", "asia", "sea"}
_MATCH_ID_RE = re.compile(r"^[A-Z0-9]{2,5}_\d{1,20}$")
_PUUID_RE = re.compile(r"^[A-Za-z0-9_-]{20,100}$")


def _validate_auth(authorization: str | None) -> None:
    expected = _env("DEMO_ACCESS_TOKEN")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header.")
    received = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(received.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Unauthorized.")


def _riot_base(region: str) -> str:
    # The region is interpolated into the hostname, so it must come from a fixed list.
    # Anything else could point the request (and the Riot key header) at another host.
    if region not in ALLOWED_REGIONS:
        raise HTTPException(status_code=400, detail="Unknown region.")
    return f"https://{region}.api.riotgames.com"


def _check(pattern: re.Pattern[str], value: str, name: str) -> str:
    if not pattern.match(value):
        raise HTTPException(status_code=400, detail=f"Invalid {name}.")
    return value


def _client_ip(request: Request) -> str:
    # Behind a hosting provider's load balancer the socket peer is the balancer, so
    # optionally trust the first X-Forwarded-For entry when TRUST_PROXY_HEADERS=1.
    if os.getenv("TRUST_PROXY_HEADERS", "").strip() in {"1", "true", "yes"}:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(ip: str, limit: int = 120, window_seconds: int = 60) -> None:
    now = time.time()
    window = _rate_windows[ip]
    while window and now - window[0] > window_seconds:
        window.popleft()
    if not window:
        _rate_windows.pop(ip, None)
        window = _rate_windows[ip]
    if len(window) >= limit:
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")
    window.append(now)


def _forward(url: str, params: dict[str, Any] | None = None) -> JSONResponse:
    headers = {"X-Riot-Token": _env("RIOT_API_KEY")}
    response = _session.get(url, params=params, headers=headers, timeout=30, allow_redirects=False)
    content_type = response.headers.get("content-type", "")
    if "application/json" in content_type:
        data: Any = response.json()
    else:
        data = {"detail": response.text}
    passthrough = {}
    if "Retry-After" in response.headers:
        passthrough["Retry-After"] = response.headers["Retry-After"]
    return JSONResponse(status_code=response.status_code, content=data, headers=passthrough)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/riot/account/by-riot-id/{region}/{game_name}/{tag_line}")
def account_by_riot_id(
    region: str,
    game_name: str,
    tag_line: str,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    _validate_auth(authorization)
    _enforce_rate_limit(_client_ip(request))
    url = (
        f"{_riot_base(region)}/riot/account/v1/accounts/"
        f"by-riot-id/{quote(game_name, safe='')}/{quote(tag_line, safe='')}"
    )
    return _forward(url)


@app.get("/riot/matches/by-puuid/{region}/{puuid}/ids")
def match_ids(
    region: str,
    puuid: str,
    request: Request,
    start: int = Query(default=0, ge=0, le=10_000),
    count: int = Query(default=100, ge=1, le=100),
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    _validate_auth(authorization)
    _enforce_rate_limit(_client_ip(request))
    _check(_PUUID_RE, puuid, "puuid")
    url = f"{_riot_base(region)}/lol/match/v5/matches/by-puuid/{quote(puuid, safe='')}/ids"
    return _forward(url, params={"start": start, "count": count})


@app.get("/riot/matches/{region}/{match_id}")
def match_by_id(
    region: str,
    match_id: str,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    _validate_auth(authorization)
    _enforce_rate_limit(_client_ip(request))
    _check(_MATCH_ID_RE, match_id, "match id")
    url = f"{_riot_base(region)}/lol/match/v5/matches/{quote(match_id, safe='')}"
    return _forward(url)


@app.get("/riot/matches/{region}/{match_id}/timeline")
def match_timeline_by_id(
    region: str,
    match_id: str,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    _validate_auth(authorization)
    _enforce_rate_limit(_client_ip(request))
    _check(_MATCH_ID_RE, match_id, "match id")
    url = f"{_riot_base(region)}/lol/match/v5/matches/{quote(match_id, safe='')}/timeline"
    return _forward(url)
