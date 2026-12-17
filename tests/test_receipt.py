from __future__ import annotations

from displacement.cli import render_receipt
from displacement.db import Database
from tests.test_route import _seed


def test_receipt_metrics_are_sql_aggregates(tmp_path):
    db = Database(tmp_path / "engine.db")
    db.init()
    db.start_run("run-1", dry_run=True, config_path="competitors.yaml")
    _seed(db)
    from displacement.models import Event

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
    db.save_crm(
        run_id="run-1",
        event_id="gh:pat",
        domain="acme-corp.example",
        email="ada@acme-corp.example",
        action="skipped_existing",
        duplicates_prevented=1,
        fields_protected=6,
        dry_run=True,
        payload={"properties": {"domain": "acme-corp.example"}},
    )
    text = render_receipt(db, "run-1")
    assert "| Threads Scanned | 2 |" in text
    assert "| Resolved Commercial % | 50.0% |" in text
    assert "| ICP + Severity ≥ 4 Count | 1 |" in text
    assert "| Enrichment Coverage Denominator | 1 |" in text
    assert "| Enrichment Coverage | 1/1 |" in text
    assert "| Actual Spend | $0.00 |" in text
    assert "| Projected Unit Cost at Scale | $0.20 |" in text
    assert "| CRM Duplicates Prevented | 1 |" in text
    assert "| Rep Fields Protected | 6 |" in text
    assert "gh:pat" in text
    assert "https://github.com/acme/widget/issues/42" in text
    db.close()
