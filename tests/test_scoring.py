from __future__ import annotations

import asyncio

import httpx
import pytest

from displacement.db import Database
from displacement.models import EngineConfig, Event, Resolution
from displacement.triage_and_enrich import (
    FALLBACK_MODEL,
    GeminiTriage,
    fallback_triage,
    is_launch_post,
    triage_and_enrich,
)
from tests.conftest import load_json
from tests.test_triage_enrich import _gemini

# From browser-use discussion 6628, which was wrongly qualified as scaling 4/5.
TIDYUSE_TITLE = "Local per-profile proxy, domain-scoped auth vaults, and 42 MiB headless pools"
TIDYUSE_QUOTE = (
    "- Proxy `user:pass` credentials are stripped from OS process `argv` and MCP receipts, "
    "and answered in memory via CDP `Fetch.authRequired`."
)


@pytest.mark.parametrize(
    "thread",
    [
        f"{TIDYUSE_TITLE}\n\n{TIDYUSE_QUOTE}",
        "The processor runs in another room.",
        "Debugging tips for new users.",
    ],
)
def test_fallback_ignores_incidental_words(thread):
    result = fallback_triage(thread, "acme-corp.example")
    assert (result.pain_category, result.severity) == ("noise", 1)


@pytest.mark.parametrize(
    ("thread", "category"),
    [
        ("The indexer was OOMKilled again.", "scaling"),
        ("There is a memory leak in the worker.", "scaling"),
        ("Every request times out.", "scaling"),
        ("It raises TimeoutError under load.", "scaling"),
        ("We need SSO before rollout.", "missing_enterprise_feature"),
        ("The index gets corrupted.", "reliability"),
        ("It fails with a ValueError.", "basic_bug"),
        ("The app crashes on start.", "basic_bug"),
    ],
)
def test_fallback_still_finds_pain(thread, category):
    assert fallback_triage(thread, "acme-corp.example").pain_category == category


def test_launch_titles():
    for title in ("Show: RunLater", "Show HN: BankBridge", "[Show HN] Tool", "Introducing Foo"):
        assert is_launch_post(title)
    for title in ("Show line numbers in diff", "Showing wrong model", "Indexer OOM"):
        assert not is_launch_post(title)


def _db(tmp_path, titles: list[tuple[str, str]]) -> Database:
    db = Database(tmp_path / "engine.db")
    db.init()
    for index, (author, title) in enumerate(titles):
        db.upsert_event(
            Event(
                event_id=f"gh:{index}",
                source="github_issue",
                source_url=f"https://github.com/acme/widget/issues/{index}",
                title=title,
                author_login=author,
                created_at=f"2026-12-{20 - index:02d}T00:00:00Z",
            ),
            "run-1",
        )
        db.save_resolution(
            "run-1",
            Resolution(author_login=author, domain=f"{author}.example", icp_pass=True),
        )
    return db


def _triage(db: Database, gemini: GeminiTriage, **config) -> dict[str, int]:
    async def scenario():
        async with httpx.AsyncClient() as client:
            return await triage_and_enrich(
                db,
                EngineConfig(competitors=[], **config),
                "run-1",
                gemini=gemini,
                http=client,
                apollo_key=None,
                hunter_key=None,
                dry_run=True,
            )

    return asyncio.run(scenario())


def _triaged_ids(db: Database) -> list[str]:
    return [r["event_id"] for r in db.conn.execute("SELECT event_id FROM triages ORDER BY 1")]


def test_launches_and_prolific_authors_do_not_use_up_slots(tmp_path):
    db = _db(
        tmp_path,
        [("a", "Show: my tool"), ("a", "OOM 1"), ("a", "OOM 2"), ("a", "OOM 3"), ("b", "OOM 4")],
    )
    gemini = GeminiTriage(api_key=None, allow_fallback=True)
    _triage(db, gemini, max_triage=3, max_triage_per_author=2)
    assert _triaged_ids(db) == ["gh:1", "gh:2", "gh:4"]
    db.close()


def _age_verdicts(db: Database) -> None:
    db.conn.execute("UPDATE triages SET model = 'local-grounded-fallback'")
    db.conn.commit()


def test_old_fallback_verdict_is_dropped_even_when_thread_is_now_skipped(tmp_path):
    db = _db(tmp_path, [("a", "OOM on start")])
    gemini = GeminiTriage(api_key=None, allow_fallback=True)
    _triage(db, gemini)
    assert len(db.qualified_for_run("run-1")) == 1
    _age_verdicts(db)
    db.conn.execute("UPDATE events SET title = 'Show: no OOM here'")
    _triage(db, gemini)
    assert db.qualified_for_run("run-1") == []
    assert not db.enrichment_exists("gh:0")
    db.close()


def test_gemini_replaces_fallback_but_keeps_its_own_verdicts(tmp_path):
    good = load_json("gemini_triage.json")
    db = _db(tmp_path, [("a", good["verbatim_quote"])])
    _triage(db, GeminiTriage(api_key=None, allow_fallback=True))
    assert db.triage_model("gh:0") == FALLBACK_MODEL
    gemini, interactions = _gemini([good])
    _triage(db, gemini)
    _triage(db, gemini)
    assert db.triage_model("gh:0") == "gemini-4-hydrogen"
    assert len(interactions.calls) == 1
    db.close()
