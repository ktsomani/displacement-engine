from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import httpx

from displacement.db import Database
from displacement.ingest import ingest_github, ingest_hn, normalize_hn_hit, within_lookback
from displacement.models import Competitor, EngineConfig
from displacement.net import GitHubClient
from tests.conftest import load_json

NOW = datetime(2026, 12, 13, tzinfo=UTC)


def _config() -> EngineConfig:
    return EngineConfig(
        lookback_days=30,
        max_pages=3,
        page_size=10,
        competitors=[Competitor(owner="acme", repo="widget")],
        hn_queries=["continue.dev IDE"],
        mega_orgs=["kubernetes"],
    )


def test_within_lookback_and_hn_normalize():
    assert within_lookback("2026-12-12T00:00:00Z", 30, now=NOW)
    assert not within_lookback("2020-01-01T00:00:00Z", 30, now=NOW)
    event = normalize_hn_hit(load_json("hn_search.json")["hits"][0])
    assert event is not None
    assert event.event_id == "hn:9001"
    assert event.source_url.endswith("id=9001")
    assert "40GB" in event.body


def test_graphql_backoff_on_429_and_records_rate_limit(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    calls = {"n": 0}
    sleeps: list[float] = []
    success = load_json("github_issues.json")

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={"message": "rate limit exceeded"},
                headers={"retry-after": "0"},
            )
        return httpx.Response(200, json=success)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            github = GitHubClient(
                client, "token", db, sleeper=_asleep(sleeps), min_interval=0
            )
            payload = await github.graphql("query { rateLimit { remaining resetAt } }", {})
        return payload

    payload = asyncio.run(scenario())
    assert calls["n"] == 2
    assert sleeps == [0.0]
    assert payload["data"]["rateLimit"]["remaining"] == 4800
    row = db.conn.execute(
        "SELECT remaining, reset_at FROM rate_limits WHERE bucket = 'github_graphql'"
    ).fetchone()
    assert row["remaining"] == 4800
    assert row["reset_at"] == "2026-12-14T00:00:00Z"
    db.close()


def test_cached_event_page_is_not_refetched(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    issues = load_json("github_issues.json")
    discussions = load_json("github_discussions.json")
    counts = {"issues": 0, "discussions": 0}

    # Pretend a previous run already stored every issue on the first page.
    from displacement.ingest import normalize_github_node

    for node in issues["data"]["repository"]["issues"]["nodes"]:
        event = normalize_github_node(node, "acme/widget", "github_issue")
        assert event is not None
        db.upsert_event(event, "previous")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        query = body["query"]
        if "issues(" in query:
            counts["issues"] += 1
            assert body["variables"]["cursor"] is None
            return httpx.Response(200, json=issues)
        counts["discussions"] += 1
        return httpx.Response(200, json=discussions)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            github = GitHubClient(client, "token", db, sleeper=_asleep([]))
            return await ingest_github(github, db, _config(), "run-2", now=NOW)

    stats = asyncio.run(scenario())
    assert counts == {"issues": 1, "discussions": 1}
    assert stats["threads_inserted"] == 0
    assert stats["threads_scanned"] == 3
    db.close()


def test_hn_ingest_dedupes(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    payload = load_json("hn_search.json")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "hn.algolia.com"
        assert "created_at_i>" in request.url.params["numericFilters"]
        return httpx.Response(200, json=payload)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            first = await ingest_hn(client, db, _config(), "run-hn", now=NOW)
            second = await ingest_hn(client, db, _config(), "run-hn", now=NOW)
        return first, second

    first, second = asyncio.run(scenario())
    assert first["threads_inserted"] == 1
    assert second["threads_inserted"] == 0
    assert db.event_exists("hn:9001")
    db.close()


def _asleep(log: list[float]):
    async def _sleep(seconds: float) -> None:
        log.append(seconds)

    return _sleep
