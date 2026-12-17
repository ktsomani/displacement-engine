from __future__ import annotations

import asyncio
import json

import httpx

from displacement.db import Database
from displacement.models import AuthorProfile, OrgMembership
from displacement.net import GitHubClient
from displacement.resolve import (
    choose_resolution,
    email_domain,
    is_commercial_domain,
    passes_icp,
    resolve_authors,
)
from tests.conftest import load_json
from tests.test_ingest import NOW, _asleep, _config


def test_noreply_gmail_and_edu_are_not_commercial():
    assert email_domain("123+pat@users.noreply.github.com") is None
    assert email_domain("pat@gmail.com") is None
    assert email_domain("pat@yahoo.com") is None
    assert email_domain("pat@proton.me") is None
    assert email_domain("pat@icloud.com") is None
    assert email_domain("student@university.edu") is None
    assert email_domain("pat@newco.example") == "newco.example"
    assert not is_commercial_domain("hobbyist.github.io")
    assert is_commercial_domain("acme-corp.example")


def test_stale_bio_loses_to_recent_commit_email():
    profile = AuthorProfile(
        login="pat",
        company="oldco.example",
        blog="https://oldco.example/about",
        email="pat@gmail.com",
        organizations=[
            OrgMembership(login="kubernetes", website_url="https://kubernetes.io"),
        ],
        commit_emails=[
            "123+pat@users.noreply.github.com",
            "pat@gmail.com",
            "pat@newco.example",
        ],
    )
    resolution = choose_resolution(profile, mega_orgs={"kubernetes"})
    assert resolution.domain == "newco.example"
    assert resolution.resolution_source == "commit_email"
    assert resolution.resolution_confidence == "high"


def test_bio_only_is_medium_and_mega_orgs_are_ignored():
    profile = AuthorProfile(
        login="hobbyist",
        company="Just me",
        blog="https://hobbyist.github.io",
        email="hobby@gmail.com",
        organizations=[OrgMembership(login="kubernetes", website_url="https://kubernetes.io")],
        commit_emails=["123+hobbyist@users.noreply.github.com", "hobbyist@yahoo.com"],
    )
    dropped = choose_resolution(profile, mega_orgs={"kubernetes"})
    assert dropped.domain is None
    assert dropped.drop_reason == "unresolved"

    employed = AuthorProfile(
        login="pat",
        company="@acme-corp",
        organizations=[
            OrgMembership(login="kubernetes", website_url="https://kubernetes.io"),
            OrgMembership(login="acme-corp", website_url="https://acme-corp.example"),
        ],
    )
    kept = choose_resolution(employed, mega_orgs={"kubernetes"})
    assert kept.domain == "acme-corp.example"
    assert kept.resolution_source == "org"
    assert kept.resolution_confidence == "high"
    assert passes_icp(kept.domain, {"acme-corp.example"})
    assert not passes_icp("widgets.example", {"acme-corp.example"})


def test_profile_cache_skips_network_and_commit_filter(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if request.url.path == "/search/commits":
            author = request.url.params["q"]
            if author in {"author:outsider", "author:hobbyist"}:
                return httpx.Response(200, json=load_json("github_commits_noreply.json"))
            raise AssertionError(f"unexpected commit search {author}")
        body = json.loads(request.content)
        query = body["query"]
        login = body["variables"]["login"]
        if "user(login:" in query:
            return httpx.Response(200, json=load_json(f"github_profile_{login}.json"))
        raise AssertionError(query)

    from displacement.models import Event

    for event_id, login in (
        ("gh:1", "hobbyist"),
        ("gh:2", "pat"),
        ("gh:3", "outsider"),
    ):
        db.upsert_event(
            Event(
                event_id=event_id,
                source="github_issue",
                source_url=f"https://github.com/acme/widget/issues/{event_id}",
                repo="acme/widget",
                title="t",
                body="b",
                author_login=login,
                created_at="2026-12-12T00:00:00Z",
            ),
            "run-1",
        )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            github = GitHubClient(client, "token", db, sleeper=_asleep([]))
            config = _config()
            await resolve_authors(github, db, config, "run-1", {"acme-corp.example"})
            calls_after_first = calls["n"]
            await resolve_authors(github, db, config, "run-1", {"acme-corp.example"})
        return calls_after_first

    first_calls = asyncio.run(scenario())
    # hobbyist + pat + outsider user queries, plus one commit search for outsider
    # (pat is resolved by org, hobbyist has no commercial hint so commits are fetched too).
    assert first_calls >= 4
    second = calls["n"]
    assert second == first_calls

    rows = {
        row["author_login"]: row
        for row in db.conn.execute("SELECT * FROM resolutions WHERE run_id = 'run-1'")
    }
    assert rows["hobbyist"]["domain"] is None
    assert rows["pat"]["domain"] == "acme-corp.example"
    assert rows["pat"]["resolution_confidence"] == "high"
    assert rows["pat"]["icp_pass"] == 1
    assert rows["outsider"]["domain"] == "widgets.example"
    assert rows["outsider"]["icp_pass"] == 0
    assert rows["outsider"]["drop_reason"] == "outside_icp"
    db.close()
    assert NOW.year == 2026


def test_profile_query_drops_email_when_token_lacks_scope(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    from displacement.models import Event

    db.upsert_event(
        Event(
            event_id="gh:pat",
            source="github_issue",
            source_url="https://github.com/acme/widget/issues/1",
            repo="acme/widget",
            title="t",
            body="b",
            author_login="pat",
            created_at="2026-12-12T00:00:00Z",
        ),
        "run-1",
    )
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        query = body["query"]
        queries.append(query)
        if "email" in query:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "rateLimit": {"remaining": 10, "resetAt": "2026-12-14T00:00:00Z"},
                        "user": None,
                    },
                    "errors": [
                        {
                            "message": (
                                "The 'email' field requires one of the following scopes: "
                                "['user:email', 'read:user']"
                            )
                        }
                    ],
                },
            )
        return httpx.Response(200, json=load_json("github_profile_pat.json"))

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            github = GitHubClient(client, "token", db, sleeper=_asleep([]))
            await resolve_authors(github, db, _config(), "run-1", None)

    asyncio.run(scenario())
    assert any("email" in query for query in queries)
    assert any("email" not in query for query in queries)
    row = db.conn.execute(
        "SELECT domain, resolution_confidence, icp_pass FROM resolutions WHERE author_login = 'pat'"
    ).fetchone()
    assert row["domain"] == "acme-corp.example"
    assert row["resolution_confidence"] == "high"
    assert row["icp_pass"] == 1
    db.close()
