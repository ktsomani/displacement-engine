from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from displacement.db import Database

logger = logging.getLogger(__name__)

Sleeper = Callable[[float], Awaitable[None]]
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5
MAX_RESET_WAIT = 120.0
SECONDARY_WAITS = (60.0, 120.0, 240.0)
GITHUB_MIN_INTERVAL = 0.75


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def hinted_wait(response: httpx.Response) -> float | None:
    """Seconds the server asked for, or None when it gave no usable hint."""
    hinted = _retry_after_seconds(response)
    if hinted is not None and hinted >= 0:
        return hinted
    reset = response.headers.get("x-ratelimit-reset", "")
    if response.headers.get("x-ratelimit-remaining") == "0" and reset.isdigit():
        wait = int(reset) - time.time() + 1
        if wait > 0:
            return min(wait, MAX_RESET_WAIT)
    # With quota left, the reset time belongs to the primary limit and says nothing
    # about the secondary limit that caused this response.
    return None


def backoff_seconds(response: httpx.Response, delay: float) -> float:
    hinted = hinted_wait(response)
    return delay if hinted is None else hinted


def secondary_wait(step: int) -> float:
    """GitHub asks for at least a minute after a secondary limit. Jitter only adds."""
    return SECONDARY_WAITS[step] * random.uniform(1.0, 1.1)


def is_rate_limited(response: httpx.Response) -> bool:
    if response.status_code == 429 or response.status_code >= 500:
        return True
    if response.status_code == 403:
        if response.headers.get("retry-after") or (
            response.headers.get("x-ratelimit-remaining") == "0"
        ):
            return True
        text = response.text.lower()
        return "rate limit" in text or "secondary rate" in text
    return False


async def request_with_backoff(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    sleeper: Sleeper | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    **kwargs: Any,
) -> httpx.Response:
    """Retry 403 rate limits, 429, and 5xx with exponential backoff."""
    sleep = sleeper or asyncio.sleep
    delay = 0.5
    last: httpx.Response | None = None
    for attempt in range(1, max_attempts + 1):
        response = await client.request(method, url, **kwargs)
        last = response
        if not is_rate_limited(response):
            return response
        wait = backoff_seconds(response, delay)
        logger.warning(
            "%s %s returned %s (attempt %s/%s); backing off %.1fs",
            method,
            url,
            response.status_code,
            attempt,
            max_attempts,
            wait,
        )
        if attempt == max_attempts:
            return response
        await sleep(wait)
        delay = min(delay * 2, 32)
    assert last is not None
    return last


class GitHubClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        token: str | None,
        db: Database,
        *,
        sleeper: Sleeper | None = None,
        min_interval: float = GITHUB_MIN_INTERVAL,
    ):
        self.client = client
        self.token = token
        self.db = db
        self.sleeper = sleeper or asyncio.sleep
        self.min_interval = min_interval
        self._gate = asyncio.Semaphore(1)
        self._last_request: float | None = None

    async def _pace(self) -> None:
        if self._last_request is not None:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                await self.sleeper(wait)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Send one GitHub request at a time, spaced out, and retry when limited.

        The gate stays closed while backing off, so no other request extends the block.
        """
        async with self._gate:
            delay = 0.5
            secondary = 0
            for attempt in range(1, MAX_ATTEMPTS + 1):
                await self._pace()
                response = await self.client.request(
                    method, url, headers=self._headers(), **kwargs
                )
                self._last_request = time.monotonic()
                if not is_rate_limited(response) or attempt == MAX_ATTEMPTS:
                    return response
                wait = hinted_wait(response)
                if wait is None and response.status_code >= 500:
                    wait = delay
                    delay = min(delay * 2, 32)
                elif wait is None:
                    if secondary == len(SECONDARY_WAITS):
                        return response
                    wait = secondary_wait(secondary)
                    secondary += 1
                logger.warning(
                    "GitHub %s returned %s; waiting %.1fs", url, response.status_code, wait
                )
                await self.sleeper(wait)
            return response

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "displacement-engine",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _record_headers(self, response: httpx.Response, bucket: str) -> None:
        remaining = response.headers.get("x-ratelimit-remaining")
        reset_at = response.headers.get("x-ratelimit-reset")
        if remaining is None and reset_at is None:
            return
        self.db.save_rate_limit(
            bucket,
            int(remaining) if remaining is not None else None,
            reset_at,
        )

    def _record_graphql_limit(self, payload: dict[str, Any]) -> None:
        data = payload.get("data") or {}
        limit = data.get("rateLimit") or {}
        if not limit:
            return
        remaining = limit.get("remaining")
        self.db.save_rate_limit(
            "github_graphql",
            int(remaining) if remaining is not None else None,
            limit.get("resetAt"),
        )

    async def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        url = "https://api.github.com/graphql"
        delay = 0.5
        last_payload: dict[str, Any] = {}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = await self._send(
                "POST", url, json={"query": query, "variables": variables}
            )
            self._record_headers(response, "github_graphql_rest_headers")
            response.raise_for_status()
            payload = response.json()
            last_payload = payload
            self._record_graphql_limit(payload)
            errors = payload.get("errors") or []
            rate_error = any("rate limit" in (err.get("message") or "").lower() for err in errors)
            if rate_error and not (payload.get("data") or {}):
                if attempt > len(SECONDARY_WAITS):
                    raise RuntimeError(errors[0].get("message", "GitHub rate limit"))
                await self.sleeper(secondary_wait(attempt - 1))
                continue
            remaining = ((payload.get("data") or {}).get("rateLimit") or {}).get("remaining")
            if remaining == 0 and attempt < MAX_ATTEMPTS:
                logger.warning("GitHub GraphQL rateLimit.remaining is 0; backing off")
                await self.sleeper(delay)
                delay = min(delay * 2, 32)
                continue
            return payload
        return last_payload

    async def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        response = await self._send("GET", url, params=params)
        self._record_headers(response, "github_rest")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Expected JSON object from {url}")
        return payload
