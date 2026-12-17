from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from displacement.db import Database
from displacement.models import Event
from displacement.net import GitHubClient, backoff_seconds
from displacement.resolve import resolve_authors
from tests.conftest import load_json
from tests.test_ingest import _asleep, _config
from tests.test_scoring import _db, _triage, _triaged_ids
from tests.test_triage_enrich import _gemini, _noop


def test_backoff_waits_for_the_github_reset_time():
    def wait(**headers: str) -> float:
        names = {key.replace("_", "-"): value for key, value in headers.items()}
        return backoff_seconds(httpx.Response(403, headers=names), 0.5)

    soon = str(int(time.time()) + 40)
    assert 38 <= wait(x_ratelimit_remaining="0", x_ratelimit_reset=soon) <= 41
    assert wait(x_ratelimit_remaining="0", x_ratelimit_reset=str(10**11)) == 120
    assert wait(x_ratelimit_remaining="0", x_ratelimit_reset="1") == 0.5
    assert wait(x_ratelimit_remaining="9", x_ratelimit_reset=soon) == 0.5
    assert wait(retry_after="7", x_ratelimit_remaining="0", x_ratelimit_reset=soon) == 7


def _client(http, tmp_path, sleeps, **kwargs) -> GitHubClient:
    db = Database(tmp_path / "engine.db")
    db.init()
    return GitHubClient(http, "token", db, sleeper=_asleep(sleeps), **kwargs)


@pytest.mark.parametrize("status", [403, 429])
@pytest.mark.parametrize(
    "headers",
    [{}, {"x-ratelimit-remaining": "19", "x-ratelimit-reset": "99999999999"}],
)
def test_secondary_limit_waits_60_120_240_then_gives_up(tmp_path, status, headers):
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={"message": "You have exceeded a secondary rate limit"},
            headers=headers,
        )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            github = _client(http, tmp_path, sleeps, min_interval=0)
            with pytest.raises(httpx.HTTPStatusError):
                await github.get_json("https://api.github.com/search/commits")

    asyncio.run(scenario())
    assert len(sleeps) == 3
    for actual, base in zip(sleeps, (60, 120, 240), strict=True):
        assert base <= actual <= base * 1.1


def test_permission_errors_are_not_retried(tmp_path):
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "Resource not accessible by token"})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            github = _client(http, tmp_path, sleeps)
            with pytest.raises(httpx.HTTPStatusError):
                await github.get_json("https://api.github.com/x")

    asyncio.run(scenario())
    assert sleeps == []


def test_github_requests_are_serialized_and_spaced(tmp_path):
    sleeps: list[float] = []
    active = {"now": 0, "peak": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        active["now"] += 1
        active["peak"] = max(active["peak"], active["now"])
        await asyncio.sleep(0)
        active["now"] -= 1
        return httpx.Response(200, json={})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            github = _client(http, tmp_path, sleeps)
            await asyncio.gather(
                *(github.get_json(f"https://api.github.com/{n}") for n in range(3))
            )

    asyncio.run(scenario())
    assert active["peak"] == 1
    assert len(sleeps) == 2
    assert all(0.5 < wait <= 0.75 for wait in sleeps)


@pytest.mark.parametrize(("status", "cached"), [(403, False), (503, False), (422, True)])
def test_failed_commit_search_is_cached_only_when_permanent(tmp_path, status, cached):
    db = Database(tmp_path / "engine.db")
    db.init()
    db.upsert_event(
        Event(
            event_id="gh:1",
            source="github_issue",
            source_url="https://github.com/acme/widget/issues/1",
            title="t",
            author_login="hobbyist",
        ),
        "run-1",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search/commits":
            return httpx.Response(status, json={"message": "API rate limit exceeded"})
        return httpx.Response(200, json=load_json("github_profile_hobbyist.json"))

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            github = GitHubClient(client, "token", db, sleeper=_asleep([]))
            await resolve_authors(github, db, _config(), "run-1", None)

    asyncio.run(scenario())
    assert (db.get_profile("hobbyist") is not None) is cached
    assert "hobbyist" in db.resolutions_for_run("run-1")
    db.close()


class _Unavailable(Exception):
    status_code = 503


class ReadTimeout(Exception):
    pass


@pytest.mark.parametrize("error", [_Unavailable(), ReadTimeout()])
def test_gemini_retries_when_unavailable(error):
    good = load_json("gemini_triage.json")
    gemini, interactions = _gemini([error, good], sleeper=_noop)
    result, _ = asyncio.run(gemini.triage(good["verbatim_quote"], "acme-corp.example"))
    assert result.severity == 5
    assert len(interactions.calls) == 2


def test_one_bad_gemini_call_does_not_lose_the_run(tmp_path):
    good = load_json("gemini_triage.json")
    quote = good["verbatim_quote"]
    db = _db(tmp_path, [("a", quote), ("b", quote)])
    gemini, _ = _gemini([ValueError("bad output"), good], sleeper=_noop)
    _triage(db, gemini)
    assert _triaged_ids(db) == ["gh:1"]
    db.close()


def test_triage_stops_after_repeated_failures(tmp_path):
    db = _db(tmp_path, [(name, "OOM") for name in "abcde"])
    gemini, interactions = _gemini([ValueError("x")] * 5, sleeper=_noop)
    _triage(db, gemini)
    assert len(interactions.calls) == 3
    db.close()
