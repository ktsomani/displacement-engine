from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from displacement.models import (
    AuthorProfile,
    EnrichmentHit,
    Event,
    Resolution,
    TriageRecord,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    dry_run INTEGER NOT NULL,
    config_path TEXT
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    source_url TEXT NOT NULL,
    repo TEXT,
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    author_login TEXT,
    created_at TEXT,
    first_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scans (
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    PRIMARY KEY (run_id, event_id)
);

CREATE TABLE IF NOT EXISTS profiles (
    author_login TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resolutions (
    run_id TEXT NOT NULL,
    author_login TEXT NOT NULL,
    domain TEXT,
    resolution_source TEXT,
    resolution_confidence TEXT,
    icp_pass INTEGER NOT NULL DEFAULT 0,
    drop_reason TEXT,
    resolved_at TEXT NOT NULL,
    PRIMARY KEY (run_id, author_login)
);

CREATE TABLE IF NOT EXISTS triages (
    event_id TEXT PRIMARY KEY,
    author_login TEXT NOT NULL,
    domain TEXT NOT NULL,
    source_url TEXT NOT NULL,
    pain_category TEXT NOT NULL,
    severity INTEGER NOT NULL CHECK (severity BETWEEN 1 AND 5),
    verbatim_quote TEXT NOT NULL,
    public_help_draft TEXT NOT NULL,
    account_brief TEXT NOT NULL,
    model TEXT NOT NULL,
    resolution_confidence TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS enrichments (
    event_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    provider_used TEXT,
    contact_name TEXT,
    contact_title TEXT,
    email TEXT,
    verified INTEGER NOT NULL DEFAULT 0,
    actual_spend_usd REAL NOT NULL,
    projected_scale_cost_usd REAL NOT NULL,
    request_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS crm_syncs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_id TEXT,
    domain TEXT,
    email TEXT,
    action TEXT NOT NULL,
    duplicates_prevented INTEGER NOT NULL DEFAULT 0,
    fields_protected INTEGER NOT NULL DEFAULT 0,
    dry_run INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rate_limits (
    bucket TEXT PRIMARY KEY,
    remaining INTEGER,
    reset_at TEXT,
    updated_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _parse_ts(value: str) -> datetime:
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")

    def init(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def start_run(self, run_id: str, *, dry_run: bool, config_path: str) -> None:
        self.conn.execute(
            "INSERT INTO runs (run_id, started_at, dry_run, config_path) VALUES (?, ?, ?, ?)",
            (run_id, utcnow(), int(dry_run), config_path),
        )
        self.conn.commit()

    def finish_run(self, run_id: str) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at = ? WHERE run_id = ?",
            (utcnow(), run_id),
        )
        self.conn.commit()

    def latest_run_id(self) -> str | None:
        row = self.conn.execute(
            "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return None if row is None else str(row["run_id"])

    def event_exists(self, event_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return row is not None

    def upsert_event(self, event: Event, run_id: str) -> bool:
        """Insert a new thread. Returns True when the event_id was not stored yet."""
        inserted = False
        if not self.event_exists(event.event_id):
            self.conn.execute(
                """
                INSERT INTO events (
                    event_id, source, source_url, repo, title, body,
                    author_login, created_at, first_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.source,
                    event.source_url,
                    event.repo,
                    event.title,
                    event.body,
                    event.author_login,
                    event.created_at,
                    utcnow(),
                ),
            )
            inserted = True
        self.conn.execute(
            "INSERT OR IGNORE INTO scans (run_id, event_id) VALUES (?, ?)",
            (run_id, event.event_id),
        )
        self.conn.commit()
        return inserted

    def scanned_events(self, run_id: str) -> list[Event]:
        rows = self.conn.execute(
            """
            SELECT e.* FROM events e
            JOIN scans s ON s.event_id = e.event_id
            WHERE s.run_id = ?
            ORDER BY e.created_at DESC
            """,
            (run_id,),
        ).fetchall()
        return [_event_from_row(row) for row in rows]

    def save_profile(self, profile: AuthorProfile) -> None:
        self.conn.execute(
            """
            INSERT INTO profiles (author_login, payload_json, fetched_at)
            VALUES (?, ?, ?)
            ON CONFLICT(author_login) DO UPDATE SET
                payload_json = excluded.payload_json,
                fetched_at = excluded.fetched_at
            """,
            (profile.login, profile.model_dump_json(), utcnow()),
        )
        self.conn.commit()

    def get_profile(self, login: str, *, max_age_days: int = 7) -> AuthorProfile | None:
        row = self.conn.execute(
            "SELECT payload_json, fetched_at FROM profiles WHERE author_login = ?",
            (login,),
        ).fetchone()
        if row is None:
            return None
        fetched = _parse_ts(str(row["fetched_at"]))
        if datetime.now(UTC) - fetched > timedelta(days=max_age_days):
            return None
        return AuthorProfile.model_validate_json(row["payload_json"])

    def save_resolution(self, run_id: str, resolution: Resolution) -> None:
        self.conn.execute(
            """
            INSERT INTO resolutions (
                run_id, author_login, domain, resolution_source,
                resolution_confidence, icp_pass, drop_reason, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, author_login) DO UPDATE SET
                domain = excluded.domain,
                resolution_source = excluded.resolution_source,
                resolution_confidence = excluded.resolution_confidence,
                icp_pass = excluded.icp_pass,
                drop_reason = excluded.drop_reason,
                resolved_at = excluded.resolved_at
            """,
            (
                run_id,
                resolution.author_login,
                resolution.domain,
                resolution.resolution_source,
                resolution.resolution_confidence,
                int(resolution.icp_pass),
                resolution.drop_reason,
                utcnow(),
            ),
        )
        self.conn.commit()

    def resolutions_for_run(self, run_id: str) -> dict[str, Resolution]:
        rows = self.conn.execute(
            "SELECT * FROM resolutions WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        out: dict[str, Resolution] = {}
        for row in rows:
            resolution = Resolution(
                author_login=row["author_login"],
                domain=row["domain"],
                resolution_source=row["resolution_source"],
                resolution_confidence=row["resolution_confidence"],
                icp_pass=bool(row["icp_pass"]),
                drop_reason=row["drop_reason"],
            )
            out[resolution.author_login] = resolution
        return out

    def triage_exists(self, event_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM triages WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return row is not None

    def triage_model(self, event_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT model FROM triages WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return None if row is None else str(row["model"])

    def discard_triage(self, event_id: str) -> None:
        """Remove a replaced verdict and its simulated enrichment. Paid lookups are kept."""
        self.conn.execute(
            "DELETE FROM enrichments WHERE event_id = ? AND provider_used = 'dry_run'",
            (event_id,),
        )
        self.conn.execute("DELETE FROM triages WHERE event_id = ?", (event_id,))
        self.conn.commit()

    def save_triage(self, record: TriageRecord) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO triages (
                event_id, author_login, domain, source_url, pain_category, severity,
                verbatim_quote, public_help_draft, account_brief, model,
                resolution_confidence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.event_id,
                record.author_login,
                record.domain,
                record.source_url,
                record.pain_category,
                record.severity,
                record.verbatim_quote,
                record.public_help_draft,
                record.account_brief,
                record.model,
                record.resolution_confidence,
                utcnow(),
            ),
        )
        self.conn.commit()

    def enrichment_exists(self, event_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM enrichments WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return row is not None

    def save_enrichment(self, event_id: str, domain: str, hit: EnrichmentHit) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO enrichments (
                event_id, domain, provider_used, contact_name, contact_title, email,
                verified, actual_spend_usd, projected_scale_cost_usd, request_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                domain,
                hit.provider_used,
                hit.contact_name,
                hit.contact_title,
                hit.email,
                int(hit.verified),
                hit.actual_spend_usd,
                hit.projected_scale_cost_usd,
                json.dumps(hit.requests),
                utcnow(),
            ),
        )
        self.conn.commit()

    def save_crm(
        self,
        *,
        run_id: str,
        event_id: str | None,
        domain: str | None,
        email: str | None,
        action: str,
        duplicates_prevented: int,
        fields_protected: int,
        dry_run: bool,
        payload: dict,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO crm_syncs (
                run_id, event_id, domain, email, action, duplicates_prevented,
                fields_protected, dry_run, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                event_id,
                domain,
                email,
                action,
                duplicates_prevented,
                fields_protected,
                int(dry_run),
                json.dumps(payload, sort_keys=True),
                utcnow(),
            ),
        )
        self.conn.commit()

    def domain_synced(self, domain: str) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM crm_syncs
            WHERE domain = ?
              AND action IN ('created', 'would_create', 'updated', 'skipped_existing')
            """,
            (domain,),
        ).fetchone()
        return row is not None

    def save_rate_limit(self, bucket: str, remaining: int | None, reset_at: str | None) -> None:
        self.conn.execute(
            """
            INSERT INTO rate_limits (bucket, remaining, reset_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(bucket) DO UPDATE SET
                remaining = excluded.remaining,
                reset_at = excluded.reset_at,
                updated_at = excluded.updated_at
            """,
            (bucket, remaining, reset_at, utcnow()),
        )
        self.conn.commit()

    def qualified_for_run(self, run_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            """
            SELECT t.*, e.repo, r.resolution_confidence AS res_confidence,
                   n.provider_used, n.contact_name, n.contact_title, n.email,
                   n.verified, n.actual_spend_usd, n.projected_scale_cost_usd
            FROM scans s
            JOIN triages t ON t.event_id = s.event_id
            JOIN events e ON e.event_id = t.event_id
            LEFT JOIN resolutions r
              ON r.run_id = s.run_id AND r.author_login = t.author_login
            LEFT JOIN enrichments n ON n.event_id = t.event_id
            WHERE s.run_id = ?
              AND t.severity >= 4
              AND t.pain_category != 'noise'
            ORDER BY t.severity DESC, t.domain
            """,
            (run_id,),
        ).fetchall()

    def receipt_metrics(self, run_id: str) -> dict[str, float | int]:
        threads = self._scalar(
            "SELECT COUNT(*) FROM scans WHERE run_id = ?",
            (run_id,),
        )
        resolved = self._scalar(
            """
            SELECT COUNT(*) FROM scans s
            JOIN events e ON e.event_id = s.event_id
            JOIN resolutions r
              ON r.run_id = s.run_id AND r.author_login = e.author_login
            WHERE s.run_id = ? AND r.domain IS NOT NULL AND r.domain != ''
            """,
            (run_id,),
        )
        icp = self._scalar(
            """
            SELECT COUNT(*) FROM scans s
            JOIN events e ON e.event_id = s.event_id
            JOIN resolutions r
              ON r.run_id = s.run_id AND r.author_login = e.author_login
            WHERE s.run_id = ? AND r.icp_pass = 1
            """,
            (run_id,),
        )
        qualified = self._scalar(
            """
            SELECT COUNT(*) FROM scans s
            JOIN triages t ON t.event_id = s.event_id
            WHERE s.run_id = ?
              AND t.severity >= 4
              AND t.pain_category != 'noise'
            """,
            (run_id,),
        )
        verified = self._scalar(
            """
            SELECT COUNT(*) FROM scans s
            JOIN enrichments n ON n.event_id = s.event_id
            WHERE s.run_id = ? AND n.verified = 1
            """,
            (run_id,),
        )
        actual = self._scalar(
            """
            SELECT COALESCE(SUM(n.actual_spend_usd), 0) FROM scans s
            JOIN enrichments n ON n.event_id = s.event_id
            WHERE s.run_id = ?
            """,
            (run_id,),
        )
        projected = self._scalar(
            """
            SELECT COALESCE(SUM(n.projected_scale_cost_usd), 0) FROM scans s
            JOIN enrichments n ON n.event_id = s.event_id
            WHERE s.run_id = ?
            """,
            (run_id,),
        )
        dupes = self._scalar(
            "SELECT COALESCE(SUM(duplicates_prevented), 0) FROM crm_syncs WHERE run_id = ?",
            (run_id,),
        )
        protected = self._scalar(
            "SELECT COALESCE(SUM(fields_protected), 0) FROM crm_syncs WHERE run_id = ?",
            (run_id,),
        )
        return {
            "threads_scanned": threads,
            "resolved_commercial": resolved,
            "passed_icp_gate": icp,
            "icp_severity_ge_4": qualified,
            "enrichment_verified": verified,
            "actual_spend_usd": actual,
            "projected_spend_usd": projected,
            "crm_duplicates_prevented": dupes,
            "rep_fields_protected": protected,
        }

    def _scalar(self, sql: str, params: tuple) -> float:
        row = self.conn.execute(sql, params).fetchone()
        if row is None or row[0] is None:
            return 0
        return row[0]


def _event_from_row(row: sqlite3.Row) -> Event:
    return Event(
        event_id=row["event_id"],
        source=row["source"],
        source_url=row["source_url"],
        repo=row["repo"],
        title=row["title"],
        body=row["body"],
        author_login=row["author_login"],
        created_at=row["created_at"],
    )
