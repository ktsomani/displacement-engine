from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx

from displacement.db import Database
from displacement.models import EngineConfig, Event, Resolution
from displacement.triage_and_enrich import (
    GeminiTriage,
    ProvenanceError,
    RpmLimiter,
    enrich_domain,
    pick_apollo,
    pick_hunter,
    triage_and_enrich,
)
from tests.conftest import load_json


class _Interactions:
    def __init__(self, payloads: list[object]):
        self.payloads = list(payloads)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return SimpleNamespace(output_text=json.dumps(payload))


def _gemini(payloads, sleeper=None) -> tuple[GeminiTriage, _Interactions]:
    interactions = _Interactions(payloads)
    sdk = SimpleNamespace(interactions=interactions)
    client = GeminiTriage(
        api_key="test",
        model="gemini-4-hydrogen",
        rpm=10_000,
        client=sdk,
        sleeper=sleeper,
    )
    return client, interactions


def test_gemini_structured_output_requires_exact_quote():
    good = load_json("gemini_triage.json")
    gemini, interactions = _gemini([good])
    thread = (
        "Indexer OOM on large monorepos\n\n"
        "We keep hitting OOM when indexing a 40GB monorepo. The process dies at 32GB RSS."
    )

    async def sleeper(_: float) -> None:
        return None

    result, model = asyncio.run(gemini.triage(thread, "acme-corp.example"))
    assert model == "gemini-4-hydrogen"
    assert result.verbatim_quote in thread
    sent = interactions.calls[0]
    assert sent["model"] == "gemini-4-hydrogen"
    assert sent["response_format"]["mime_type"] == "application/json"
    assert "scaling" in sent["response_format"]["schema"]["properties"]["pain_category"]["enum"]

    bad = dict(good)
    bad["verbatim_quote"] = "This sentence was not in the thread."
    gemini_bad, _ = _gemini([bad])
    try:
        asyncio.run(gemini_bad.triage(thread, "acme-corp.example"))
    except ProvenanceError:
        pass
    else:
        raise AssertionError("expected provenance rejection")


def test_gemini_backs_off_on_429():
    sleeps: list[float] = []

    async def sleeper(seconds: float) -> None:
        sleeps.append(seconds)

    good = load_json("gemini_triage.json")
    gemini, interactions = _gemini(
        [RuntimeError("429 resource_exhausted"), good],
        sleeper=sleeper,
    )
    thread = good["verbatim_quote"]
    result, _ = asyncio.run(gemini.triage(thread, "acme-corp.example"))
    assert result.severity == 5
    assert len(interactions.calls) == 2
    assert sleeps


def test_rpm_limiter_spaces_calls():
    clock = {"now": 0.0}
    slept: list[float] = []

    async def sleeper(seconds: float) -> None:
        slept.append(seconds)
        clock["now"] += seconds

    limiter = RpmLimiter(5, sleeper=sleeper, clock=lambda: clock["now"])

    async def scenario():
        await limiter.acquire()
        await limiter.acquire()

    asyncio.run(scenario())
    assert slept == [12.0]


def test_apollo_stops_before_hunter_when_verified():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        assert request.url.host == "api.apollo.io"
        body = json.loads(request.content)
        assert "VP of Engineering" in body["person_titles"]
        assert body["q_organization_domains_list"] == ["acme-corp.example"]
        return httpx.Response(200, json=load_json("apollo_verified.json"))

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await enrich_domain(
                client,
                domain="acme-corp.example",
                apollo_key="apollo",
                hunter_key="hunter",
                economics=SimpleNamespace(
                    free_tier=True,
                    apollo_projected_usd=0.20,
                    hunter_projected_usd=0.10,
                ),
                dry_run=False,
                sleeper=_noop,
            )

    hit = asyncio.run(scenario())
    assert calls == ["api.apollo.io"]
    assert hit.provider_used == "apollo"
    assert hit.email == "ada@acme-corp.example"
    assert hit.verified is True
    assert hit.actual_spend_usd == 0.0
    assert hit.projected_scale_cost_usd == 0.20
    assert pick_apollo(load_json("apollo_verified.json")) is not None


def test_apollo_falls_through_to_hunter():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "api.apollo.io":
            return httpx.Response(200, json=load_json("apollo_unverified.json"))
        assert request.url.host == "api.hunter.io"
        assert request.url.params["domain"] == "acme-corp.example"
        return httpx.Response(200, json=load_json("hunter_verified.json"))

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await enrich_domain(
                client,
                domain="acme-corp.example",
                apollo_key="apollo",
                hunter_key="hunter",
                economics=SimpleNamespace(
                    free_tier=True,
                    apollo_projected_usd=0.20,
                    hunter_projected_usd=0.10,
                ),
                dry_run=False,
                sleeper=_noop,
            )

    hit = asyncio.run(scenario())
    assert calls == ["api.apollo.io", "api.hunter.io"]
    assert hit.provider_used == "hunter"
    assert hit.verified is True
    assert hit.actual_spend_usd == 0.0
    assert hit.projected_scale_cost_usd == 0.30
    assert pick_hunter(load_json("hunter_verified.json")) is not None


def test_icp_gate_blocks_llm_and_enrichment(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    quote = load_json("gemini_triage.json")["verbatim_quote"]
    db.upsert_event(
        Event(
            event_id="gh:pat",
            source="github_issue",
            source_url="https://github.com/acme/widget/issues/42",
            repo="acme/widget",
            title="Indexer OOM",
            body=quote,
            author_login="pat",
            created_at="2026-12-12T00:00:00Z",
        ),
        "run-1",
    )
    db.upsert_event(
        Event(
            event_id="gh:hobby",
            source="github_issue",
            source_url="https://github.com/acme/widget/issues/43",
            repo="acme/widget",
            title="Thanks",
            body="Thanks for the project!",
            author_login="hobbyist",
            created_at="2026-12-11T00:00:00Z",
        ),
        "run-1",
    )
    db.save_resolution(
        "run-1",
        Resolution(
            author_login="pat",
            domain="acme-corp.example",
            resolution_source="org",
            resolution_confidence="high",
            icp_pass=True,
        ),
    )
    db.save_resolution(
        "run-1",
        Resolution(author_login="hobbyist", drop_reason="unresolved"),
    )
    gemini, interactions = _gemini([load_json("gemini_triage.json")])
    config = EngineConfig(
        max_triage=10,
        competitors=[],
        economics={"free_tier": True, "apollo_projected_usd": 0.2, "hunter_projected_usd": 0.1},
    )

    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"enrichment HTTP during dry-run: {request.url}")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(explode)) as client:
            return await triage_and_enrich(
                db,
                config,
                "run-1",
                gemini=gemini,
                http=client,
                apollo_key="x",
                hunter_key="y",
                dry_run=True,
                sleeper=_noop,
            )

    stats = asyncio.run(scenario())
    assert stats["llm_calls"] == 1
    assert len(interactions.calls) == 1
    assert "hobbyist" not in interactions.calls[0]["input"]
    row = db.conn.execute("SELECT * FROM triages").fetchone()
    assert row["event_id"] == "gh:pat"
    assert row["verbatim_quote"] == quote
    assert row["source_url"].endswith("/42")
    assert row["author_login"] == "pat"
    enrichment = db.conn.execute("SELECT * FROM enrichments").fetchone()
    assert enrichment["provider_used"] == "dry_run"
    assert enrichment["actual_spend_usd"] == 0
    assert enrichment["verified"] == 0
    requests = json.loads(enrichment["request_json"])
    assert requests[0]["provider"] == "apollo"
    assert requests[0]["payload"]["q_organization_domains_list"] == ["acme-corp.example"]
    db.close()


async def _noop(_: float) -> None:
    return None
