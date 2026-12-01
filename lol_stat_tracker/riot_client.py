"""Riot API client with routing, pagination, rate limiting and retry/backoff."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import requests

# Regional routing values accepted by account-v1 and match-v5.
REGIONS = ("americas", "europe", "asia", "sea")

# Platform (server) -> regional routing for match-v5.
# OCE and the SEA servers moved to the "sea" cluster; see the Riot developer portal.
PLATFORM_ROUTING = {
    "na1": "americas",
    "br1": "americas",
    "la1": "americas",
    "la2": "americas",
    "euw1": "europe",
    "eun1": "europe",
    "tr1": "europe",
    "ru": "europe",
    "me1": "europe",
    "kr": "asia",
    "jp1": "asia",
    "oc1": "sea",
    "ph2": "sea",
    "sg2": "sea",
    "th2": "sea",
    "tw2": "sea",
    "vn2": "sea",
}

# Riot's match-v5 /ids endpoint returns at most 100 ids per call.
MATCH_IDS_PAGE_SIZE = 100

# Default development-key limits: 20 requests / 1s and 100 requests / 120s.
DEFAULT_RATE_LIMITS: tuple[tuple[int, float], ...] = ((20, 1.0), (100, 120.0))


class RiotAPIError(RuntimeError):
    """Raised when Riot API returns an unrecoverable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def resolve_region(value: str) -> str:
    """Accept a routing region ("americas") or a platform/server ("na1", "OC1") and return the routing region."""
    key = (value or "").strip().lower()
    if key in REGIONS:
        return key
    if key in PLATFORM_ROUTING:
        return PLATFORM_ROUTING[key]
    raise ValueError(f"Unknown region or server '{value}'. Use one of {', '.join(REGIONS)} or a server like na1/euw1.")


def _parse_retry_after(value: str | None, default: float = 1.0) -> float:
    try:
        return max(float(value), 0.5) if value is not None else default
    except (TypeError, ValueError):
        return default


def _parse_rate_limits(raw: str | None) -> tuple[tuple[int, float], ...]:
    """Parse "20:1,100:120" (Riot's header format) into ((20, 1.0), (100, 120.0))."""
    if not raw:
        return DEFAULT_RATE_LIMITS
    limits: list[tuple[int, float]] = []
    for part in raw.split(","):
        count, _, seconds = part.strip().partition(":")
        try:
            limits.append((int(count), float(seconds)))
        except ValueError:
            continue
    return tuple(limits) or DEFAULT_RATE_LIMITS


class RateLimiter:
    """Client-side sliding-window limiter so we stay under Riot's limits instead of relying on 429s."""

    def __init__(
        self,
        limits: tuple[tuple[int, float], ...] = DEFAULT_RATE_LIMITS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.limits = limits
        self._clock = clock
        self._sleep = sleep
        self._windows = [deque() for _ in limits]
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                wait = 0.0
                for (max_calls, period), window in zip(self.limits, self._windows, strict=True):
                    while window and now - window[0] >= period:
                        window.popleft()
                    if len(window) >= max_calls:
                        wait = max(wait, period - (now - window[0]))
                if wait <= 0:
                    for window in self._windows:
                        window.append(now)
                    return
            self._sleep(wait)


class RiotClient:
    def __init__(
        self,
        api_key: str | None = None,
        region: str = "americas",
        timeout: int = 30,
        rate_limiter: RateLimiter | None = None,
        max_attempts: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.region = resolve_region(region)
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._sleep = sleep
        self.rate_limiter = rate_limiter or RateLimiter(_parse_rate_limits(os.getenv("RIOT_RATE_LIMITS")))
        self.proxy_base_url = os.getenv("RIOT_PROXY_URL", "").strip().rstrip("/")
        self.proxy_access_token = os.getenv("RIOT_PROXY_ACCESS_TOKEN", "").strip()
        self.use_proxy = bool(self.proxy_base_url)
        self.session = requests.Session()
        if self.use_proxy:
            if not self.proxy_access_token:
                raise RiotAPIError("RIOT_PROXY_ACCESS_TOKEN is required when RIOT_PROXY_URL is set.")
            self.session.headers.update({"Authorization": f"Bearer {self.proxy_access_token}"})
        elif self.api_key:
            self.session.headers.update({"X-Riot-Token": self.api_key})

    def _request(self, url: str, params: dict[str, Any] | None = None) -> Any:
        for attempt in range(self.max_attempts):
            self.rate_limiter.acquire()
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.max_attempts - 1:
                    raise RiotAPIError(f"Could not reach Riot API: {exc}") from exc
                self._sleep(2**attempt)
                continue
            if response.status_code == 429:
                self._sleep(_parse_retry_after(response.headers.get("Retry-After")))
                continue
            if 500 <= response.status_code < 600:
                self._sleep(2**attempt)
                continue
            if response.ok:
                return response.json()
            raise RiotAPIError(_error_message(response.status_code), status_code=response.status_code)
        raise RiotAPIError("Riot API is busy or unavailable. Try again in a minute.", status_code=503)

    def _base(self) -> str:
        return f"https://{self.region}.api.riotgames.com"

    def _proxy_url(self, path: str) -> str:
        return f"{self.proxy_base_url}{path}"

    def get_account(self, game_name: str, tag_line: str) -> dict[str, Any]:
        """Look up a Riot ID. Returns {"puuid", "gameName", "tagLine"}."""
        name = quote(game_name.strip(), safe="")
        tag = quote(tag_line.strip().lstrip("#"), safe="")
        # account-v1 is only served from americas/europe/asia; any of them works for any player.
        account_region = "asia" if self.region == "sea" else self.region
        if self.use_proxy:
            url = self._proxy_url(f"/riot/account/by-riot-id/{account_region}/{name}/{tag}")
        else:
            url = f"https://{account_region}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{name}/{tag}"
        payload = self._request(url)
        if not isinstance(payload, dict) or not payload.get("puuid"):
            raise RiotAPIError("Missing puuid in account response.")
        return payload

    def get_puuid(self, game_name: str, tag_line: str) -> str:
        return str(self.get_account(game_name, tag_line)["puuid"])

    def get_match_ids_page(self, puuid: str, count: int = MATCH_IDS_PAGE_SIZE, start: int = 0) -> list[str]:
        count = max(1, min(int(count), MATCH_IDS_PAGE_SIZE))
        encoded = quote(puuid, safe="")
        if self.use_proxy:
            url = self._proxy_url(f"/riot/matches/by-puuid/{self.region}/{encoded}/ids")
        else:
            url = f"{self._base()}/lol/match/v5/matches/by-puuid/{encoded}/ids"
        payload = self._request(url, params={"start": start, "count": count})
        if not isinstance(payload, list):
            raise RiotAPIError("Unexpected match id response format.")
        return [str(match_id) for match_id in payload]

    def get_match_ids(self, puuid: str, count: int = 100, start: int = 0) -> list[str]:
        """Fetch up to `count` most recent match ids, paging past Riot's 100-per-call cap."""
        ids: list[str] = []
        offset = start
        while len(ids) < count:
            page_size = min(MATCH_IDS_PAGE_SIZE, count - len(ids))
            page = self.get_match_ids_page(puuid, count=page_size, start=offset)
            ids.extend(page)
            if len(page) < page_size:
                break
            offset += len(page)
        return ids

    def get_match(self, match_id: str) -> dict[str, Any]:
        encoded = quote(match_id, safe="")
        if self.use_proxy:
            url = self._proxy_url(f"/riot/matches/{self.region}/{encoded}")
        else:
            url = f"{self._base()}/lol/match/v5/matches/{encoded}"
        payload = self._request(url)
        if not isinstance(payload, dict):
            raise RiotAPIError(f"Unexpected match response format for {match_id}.")
        return payload

    def get_match_timeline(self, match_id: str) -> dict[str, Any]:
        encoded = quote(match_id, safe="")
        if self.use_proxy:
            url = self._proxy_url(f"/riot/matches/{self.region}/{encoded}/timeline")
        else:
            url = f"{self._base()}/lol/match/v5/matches/{encoded}/timeline"
        payload = self._request(url)
        if not isinstance(payload, dict):
            raise RiotAPIError(f"Unexpected timeline response format for {match_id}.")
        return payload


def _error_message(status_code: int) -> str:
    messages = {
        400: "Riot API rejected the request (400). Check the Riot ID and region.",
        401: "Riot API key is missing (401).",
        403: "Riot API key is invalid or expired (403). Development keys expire every 24 hours.",
        404: "Not found on Riot API (404). Check the Riot ID, tag line and region.",
    }
    return messages.get(status_code, f"Riot API error {status_code}.")
