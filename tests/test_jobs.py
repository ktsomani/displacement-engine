from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from displacement.db import Database
from displacement.jobs import html_to_text, ingest_jobs, score_job
from displacement.models import EngineConfig
from displacement.resolve import resolve_authors
from displacement.triage_and_enrich import GeminiTriage
from tests.conftest import load_json
from tests.test_scoring import _triage, _triaged_ids
from tests.test_triage_enrich import _gemini, _noop

# Wording taken from live posts (Baseten, Temporal, Fivetran).
BASETEN = (
    "Own and evolve core observability platforms, driving migrations and architectural "
    "improvements that improve reliability, reduce cost, and scale"
)
TEMPORAL = "Own the unit economics of observability: cost per ingested series, per query"
FIVETRAN = (
    "A strong operational mindset: observability (Datadog or similar), SLOs, on-call, "
    "incident management, and leading systems through migrations without downtime"
)


@pytest.mark.parametrize(
    ("title", "text", "expected"),
    [
        ("Software Engineer - Observability", BASETEN, 5),
        ("Senior Engineering Manager", TEMPORAL, 3),
        ("Lead Full Stack Engineer", FIVETRAN, 0),
        ("SRE", "Experience with Datadog, Prometheus and Grafana", 2),
        ("Accountant", "Reduce cost across the business", 0),
    ],
)
def test_score_job(title, text, expected):
    assert score_job(title, text)[0] == expected


def test_html_to_text_handles_double_escaping():
    raw = "&lt;p&gt;Run Grafana &amp;amp; Loki&lt;/p&gt;&lt;li&gt;Cut cost&lt;/li&gt;"
    assert html_to_text(raw) == "Run Grafana & Loki\nCut cost"


def _config(**kwargs) -> EngineConfig:
    boards = [
        {"provider": "ashby", "slug": "base", "domain": "base.example"},
        {"provider": "greenhouse", "slug": "quiet", "domain": "quiet.example"},
        {"provider": "ashby", "slug": "broken", "domain": "broken.example"},
        {"provider": "greenhouse", "slug": "temp", "domain": "temp.example"},
    ]
    return EngineConfig(competitors=[], job_boards=boards, **kwargs)


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "broken" in url:
        return httpx.Response(404, json={"error": "not found"})
    if "quiet" in url:
        return httpx.Response(200, json={"jobs": [{"id": 1, "title": "Chef", "absolute_url": "u"}]})
    if "temp" in url:
        job = {"id": 2, "title": "EM", "absolute_url": "https://t/2", "content": TEMPORAL}
        return httpx.Response(200, json={"jobs": [job]})
    jobs = [
        {"id": "a", "title": "SRE", "jobUrl": "https://b/a", "descriptionPlain": BASETEN},
        {"id": "b", "title": "Observability", "jobUrl": "https://b/b", "descriptionPlain": BASETEN},
    ]
    return httpx.Response(200, json={"jobs": jobs})


def _ingest(db: Database, targets=None, **kwargs) -> dict[str, int]:
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            return await ingest_jobs(client, db, _config(**kwargs), "run-1", targets, sleeper=_noop)

    return asyncio.run(scenario())


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "engine.db")
    database.init()
    yield database
    database.close()


def test_ingest_keeps_best_post_per_company_and_survives_a_broken_board(db):
    stats = _ingest(db)
    assert stats == {"posts_scanned": 4, "companies_matched": 2, "kept": 2}
    ids = {event.event_id for event in db.scanned_events("run-1")}
    assert ids == {"job:ashby:base:b", "job:greenhouse:temp:2"}
    resolution = db.resolutions_for_run("run-1")["ashby:base"]
    assert (resolution.domain, resolution.resolution_confidence) == ("base.example", "high")


@pytest.mark.parametrize("ids", [("a", "b"), ("b", "a")])
def test_tied_posts_do_not_depend_on_board_order(db, ids):
    jobs = [
        {"id": i, "title": "EM", "jobUrl": f"https://b/{i}", "descriptionPlain": TEMPORAL}
        for i in ids
    ]
    board = {"provider": "ashby", "slug": "base", "domain": "base.example"}

    async def scenario():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"jobs": jobs}))
        async with httpx.AsyncClient(transport=transport) as client:
            config = EngineConfig(competitors=[], job_boards=[board])
            await ingest_jobs(client, db, config, "run-1", None, sleeper=_noop)

    asyncio.run(scenario())
    assert [event.event_id for event in db.scanned_events("run-1")] == ["job:ashby:base:a"]


def test_ingest_keeps_the_highest_scores_and_respects_targets(db):
    _ingest(db, targets={"other.example"}, max_job_posts=1)
    assert [event.event_id for event in db.scanned_events("run-1")] == ["job:ashby:base:b"]
    assert db.resolutions_for_run("run-1")["ashby:base"].drop_reason == "outside_icp"


def test_job_posts_never_trigger_a_github_lookup(db):
    _ingest(db)
    asyncio.run(resolve_authors(None, db, _config(), "run-1", None))
    assert db.resolutions_for_run("run-1")["ashby:base"].domain == "base.example"


def test_job_posts_qualify_with_gemini_but_not_with_keywords(db):
    _ingest(db)
    _triage(db, GeminiTriage(api_key=None, allow_fallback=True))
    assert _triaged_ids(db) == []
    verdict = {**load_json("gemini_triage.json"), "severity": 4}
    gemini, interactions = _gemini(
        [{**verdict, "verbatim_quote": BASETEN}, {**verdict, "verbatim_quote": TEMPORAL}]
    )
    # Answer each post with the verdict whose quote it contains, in whatever order they come.
    original = interactions.create

    def create(**kwargs):
        interactions.payloads.sort(key=lambda p: p["verbatim_quote"] not in kwargs["input"])
        return original(**kwargs)

    interactions.create = create
    _triage(db, gemini)
    assert {row["domain"] for row in db.qualified_for_run("run-1")} == {
        "base.example",
        "temp.example",
    }
    assert BASETEN in interactions.calls[0]["input"], "the strongest post is scored first"
    assert json.dumps(interactions.calls[0]["system_instruction"]).count("[Job post]") == 1
