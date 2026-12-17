from __future__ import annotations

import asyncio
import json

import httpx

from displacement.db import Database
from displacement.route import PROTECTED_FIELDS, blank_fill, lock_properties, route_qualified


def _seed(db: Database) -> None:
    db.conn.execute(
        """
        INSERT INTO events (
            event_id, source, source_url, repo, title, body, author_login, created_at, first_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "gh:pat",
            "github_issue",
            "https://github.com/acme/widget/issues/42",
            "acme/widget",
            "Indexer OOM",
            "We keep hitting OOM when indexing a 40GB monorepo.",
            "pat",
            "2026-12-12T00:00:00Z",
            "2026-12-13T00:00:00+00:00",
        ),
    )
    db.conn.execute(
        """
        INSERT INTO triages (
            event_id, author_login, domain, source_url, pain_category, severity,
            verbatim_quote, public_help_draft, account_brief, model,
            resolution_confidence, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "gh:pat",
            "pat",
            "acme-corp.example",
            "https://github.com/acme/widget/issues/42",
            "scaling",
            5,
            "We keep hitting OOM when indexing a 40GB monorepo.",
            "Shard the walk.",
            "Acme is memory bound. Offer a technical comparison.",
            "gemini-4-hydrogen",
            "high",
            "2026-12-13T00:00:00+00:00",
        ),
    )
    db.conn.execute(
        """
        INSERT INTO enrichments (
            event_id, domain, provider_used, contact_name, contact_title, email,
            verified, actual_spend_usd, projected_scale_cost_usd, request_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "gh:pat",
            "acme-corp.example",
            "apollo",
            "Ada Lovelace",
            "CTO",
            "ada@acme-corp.example",
            1,
            0.0,
            0.2,
            "[]",
            "2026-12-13T00:00:00+00:00",
        ),
    )
    db.conn.execute(
        "INSERT INTO scans (run_id, event_id) VALUES ('run-1', 'gh:pat')"
    )
    db.conn.execute(
        """
        INSERT INTO resolutions (
            run_id, author_login, domain, resolution_source, resolution_confidence,
            icp_pass, drop_reason, resolved_at
        ) VALUES (
            'run-1', 'pat', 'acme-corp.example', 'org', 'high', 1, NULL, '2026-12-13T00:00:00+00:00'
        )
        """
    )
    db.conn.commit()


def test_owned_fields_lock_strips_ae_fields():
    poisoned = {
        "domain": "acme-corp.example",
        "name": "Acme",
        "lifecyclestage": "customer",
        "notes": "human note",
        "hubspot_owner_id": "42",
        "dealstage": "closedwon",
    }
    locked = lock_properties("companies", poisoned)
    assert locked == {"domain": "acme-corp.example", "name": "Acme"}
    for field in PROTECTED_FIELDS:
        assert field not in locked
    filled = blank_fill(
        poisoned,
        {"name": "Human Name", "domain": "acme-corp.example", "lifecyclestage": "customer"},
        "companies",
    )
    assert "name" not in filled
    assert "lifecyclestage" not in filled
    assert "notes" not in filled
    assert "hubspot_owner_id" not in filled


def test_hubspot_update_never_sends_protected_fields(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    _seed(db)
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method + " " + request.url.path, body))
        blob = json.dumps(body)
        for field in PROTECTED_FIELDS:
            assert f'"{field}"' not in blob
        if request.url.path.endswith("/companies/search"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "55",
                            "properties": {
                                "name": "Human Name",
                                "domain": "acme-corp.example",
                                "description": "AE wrote this",
                                "website": "",
                                "lifecyclestage": "customer",
                                "notes": "do not touch",
                                "hubspot_owner_id": "9",
                            },
                        }
                    ]
                },
            )
        if request.url.path.endswith("/companies/55"):
            assert body["properties"] == {"website": "https://acme-corp.example"}
            return httpx.Response(200, json={"id": "55"})
        if request.url.path.endswith("/contacts/search"):
            return httpx.Response(200, json={"results": []})
        if request.url.path.endswith("/contacts"):
            props = body["properties"]
            assert set(props) <= {"email", "firstname", "lastname", "jobtitle", "company"}
            assert props["email"] == "ada@acme-corp.example"
            return httpx.Response(200, json={"id": "77"})
        raise AssertionError(request.url.path)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await route_qualified(
                db,
                "run-1",
                http=client,
                dry_run=False,
                hubspot_token="token",
                slack_webhook=None,
                discord_webhook=None,
            )

    result = asyncio.run(scenario())
    assert result["duplicates_prevented"] == 1
    assert result["fields_protected"] == 6
    methods = [item[0] for item in seen]
    assert any(path.endswith("/companies/55") for path in methods)
    db.close()


def test_dry_run_writes_payloads_without_network(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    _seed(db)

    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"network call during dry-run: {request.url}")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(explode)) as client:
            return await route_qualified(
                db,
                "run-1",
                http=client,
                dry_run=True,
                hubspot_token="token",
                slack_webhook="https://hooks.slack.com/services/test",
                discord_webhook=None,
            )

    result = asyncio.run(scenario())
    hubspot = result["payloads"]["hubspot"][0]
    blob = json.dumps(result["payloads"])
    for field in PROTECTED_FIELDS:
        assert f'"{field}"' not in blob
    assert hubspot["company"]["action"] == "would_create"
    assert "40GB" in result["payloads"]["slack"][0]["text"] or any(
        "40GB" in json.dumps(block) for block in result["payloads"]["slack"][0]["blocks"]
    )
    card = json.dumps(result["payloads"]["slack"][0])
    assert "https://github.com/acme/widget/issues/42" in card
    assert "ada@acme-corp.example" in card
    assert "$0.00" in card
    db.close()
