from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from displacement.db import Database
from displacement.net import request_with_backoff

logger = logging.getLogger(__name__)

# Fields this engine is allowed to write. Everything else is stripped.
OWNED_FIELDS = {
    "companies": frozenset({"name", "domain", "website", "description"}),
    "contacts": frozenset({"email", "firstname", "lastname", "jobtitle", "company"}),
}

# Human-owned AE fields. These are never present in a payload we send.
PROTECTED_FIELDS = frozenset({"lifecyclestage", "notes", "hubspot_owner_id"})


def lock_properties(object_type: str, properties: dict[str, Any]) -> dict[str, str]:
    allowed = OWNED_FIELDS[object_type]
    locked: dict[str, str] = {}
    for key, value in properties.items():
        if key in PROTECTED_FIELDS or key not in allowed:
            continue
        if value is None:
            continue
        text = str(value).strip()
        if text:
            locked[key] = text
    return locked


def blank_fill(
    desired: dict[str, Any],
    existing: dict[str, Any] | None,
    object_type: str,
) -> dict[str, str]:
    """On update, only fill owned fields that are currently empty."""
    locked = lock_properties(object_type, desired)
    if not existing:
        return locked
    filled: dict[str, str] = {}
    for key, value in locked.items():
        current = existing.get(key)
        if current is None or str(current).strip() == "":
            filled[key] = value
    return filled


def company_desired(domain: str, brief: str | None) -> dict[str, str]:
    label = domain.split(".")[0].replace("-", " ").title()
    desired = {
        "domain": domain,
        "name": label,
        "website": f"https://{domain}",
    }
    if brief:
        desired["description"] = brief[:500]
    return desired


def contact_desired(
    *,
    email: str,
    name: str | None,
    title: str | None,
    domain: str,
) -> dict[str, str]:
    first, _, last = (name or "").partition(" ")
    return {
        "email": email,
        "firstname": first,
        "lastname": last,
        "jobtitle": title or "",
        "company": domain,
    }


def build_slack_card(
    *,
    domain: str,
    confidence: str | None,
    pain_category: str,
    severity: int,
    verbatim_quote: str,
    source_url: str,
    contact_name: str | None,
    contact_title: str | None,
    email: str | None,
    actual_spend_usd: float,
    projected_scale_cost_usd: float,
) -> dict[str, Any]:
    decision = "not enriched"
    if email:
        who = contact_name or "Decision-maker"
        role = f", {contact_title}" if contact_title else ""
        decision = f"{who}{role} <{email}>"
    text = (
        f"{domain} | {pain_category} severity {severity} | "
        f"confidence {confidence or 'unknown'} | {decision}"
    )
    return {
        "text": text,
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": domain}},
            {
                "type": "section",
                "fields": [
                    {
                        "type": "mrkdwn",
                        "text": f"*Resolution confidence*\n{confidence or 'unknown'}",
                    },
                    {"type": "mrkdwn", "text": f"*Pain*\n{pain_category} · {severity}/5"},
                    {"type": "mrkdwn", "text": f"*Decision-maker*\n{decision}"},
                    {
                        "type": "mrkdwn",
                        "text": (
                            f"*Cost*\nactual ${actual_spend_usd:.2f} · "
                            f"projected ${projected_scale_cost_usd:.2f}"
                        ),
                    },
                ],
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"> {verbatim_quote}\n<{source_url}|source>"},
            },
        ],
    }


def _protected_count(*payloads: dict[str, Any]) -> int:
    """Each object we build explicitly excludes the protected AE fields."""
    return len(PROTECTED_FIELDS) * len(payloads)


class HubSpotClient:
    def __init__(self, client: httpx.AsyncClient, token: str, sleeper=None):
        self.client = client
        self.token = token
        self.sleeper = sleeper

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    async def _search(
        self,
        object_type: str,
        property_name: str,
        value: str,
    ) -> dict[str, Any] | None:
        response = await request_with_backoff(
            self.client,
            "POST",
            f"https://api.hubapi.com/crm/v3/objects/{object_type}/search",
            headers=self._headers(),
            json={
                "filterGroups": [
                    {
                        "filters": [
                            {"propertyName": property_name, "operator": "EQ", "value": value}
                        ]
                    }
                ],
                "properties": sorted(
                    OWNED_FIELDS["companies" if object_type == "companies" else "contacts"]
                ),
                "limit": 1,
            },
            sleeper=self.sleeper,
        )
        response.raise_for_status()
        results = response.json().get("results") or []
        return results[0] if results else None

    async def upsert(
        self,
        object_type: str,
        id_property: str,
        id_value: str,
        desired: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        existing = await self._search(object_type, id_property, id_value)
        properties = blank_fill(
            desired,
            (existing or {}).get("properties"),
            object_type,
        )
        if existing:
            if not properties:
                return "skipped_existing", {"id": existing.get("id"), "properties": {}}
            response = await request_with_backoff(
                self.client,
                "PATCH",
                f"https://api.hubapi.com/crm/v3/objects/{object_type}/{existing['id']}",
                headers=self._headers(),
                json={"properties": properties},
                sleeper=self.sleeper,
            )
            response.raise_for_status()
            return "updated", {"id": existing["id"], "properties": properties}
        if not properties:
            return "skipped_existing", {"properties": {}}
        response = await request_with_backoff(
            self.client,
            "POST",
            f"https://api.hubapi.com/crm/v3/objects/{object_type}",
            headers=self._headers(),
            json={"properties": properties},
            sleeper=self.sleeper,
        )
        response.raise_for_status()
        return "created", {"id": response.json().get("id"), "properties": properties}


def _assert_locked(payload: dict[str, Any]) -> None:
    blob = json.dumps(payload)
    for field in PROTECTED_FIELDS:
        if f'"{field}"' in blob:
            raise RuntimeError(f"protected field {field} leaked into a CRM payload")


async def route_qualified(
    db: Database,
    run_id: str,
    *,
    http: httpx.AsyncClient,
    dry_run: bool,
    hubspot_token: str | None,
    slack_webhook: str | None,
    discord_webhook: str | None,
    sleeper=None,
) -> dict[str, Any]:
    rows = db.qualified_for_run(run_id)
    best: dict[str, Any] = {}
    for row in rows:
        current = best.get(row["domain"])
        if current is None or row["severity"] > current["severity"]:
            best[row["domain"]] = row

    hubspot = None
    if not dry_run and hubspot_token:
        hubspot = HubSpotClient(http, hubspot_token, sleeper=sleeper)

    payloads: dict[str, list] = {"hubspot": [], "slack": [], "discord": [], "enrichment": []}
    duplicates = 0
    protected = 0

    for domain, row in best.items():
        confidence = row["res_confidence"] or row["resolution_confidence"]
        actual = float(row["actual_spend_usd"] or 0)
        projected = float(row["projected_scale_cost_usd"] or 0)
        card = build_slack_card(
            domain=domain,
            confidence=confidence,
            pain_category=row["pain_category"],
            severity=row["severity"],
            verbatim_quote=row["verbatim_quote"],
            source_url=row["source_url"],
            contact_name=row["contact_name"],
            contact_title=row["contact_title"],
            email=row["email"] if row["verified"] else None,
            actual_spend_usd=actual,
            projected_scale_cost_usd=projected,
        )
        company_props = company_desired(domain, row["account_brief"])
        contact_props = None
        if row["verified"] and row["email"]:
            contact_props = contact_desired(
                email=row["email"],
                name=row["contact_name"],
                title=row["contact_title"],
                domain=domain,
            )

        company_action = "would_create"
        contact_action = None
        company_body: dict[str, Any]
        contact_body: dict[str, Any] | None = None

        if dry_run or hubspot is None:
            if db.domain_synced(domain):
                company_action = "skipped_existing"
                company_body = {
                    "properties": blank_fill(
                        company_props,
                        {
                            "name": "kept",
                            "domain": domain,
                            "website": "kept",
                            "description": "kept",
                        },
                        "companies",
                    )
                }
                duplicates += 1
            else:
                company_action = "would_create"
                company_body = {"properties": lock_properties("companies", company_props)}
            if contact_props:
                contact_action = "would_create"
                contact_body = {"properties": lock_properties("contacts", contact_props)}
        else:
            company_action, company_body = await hubspot.upsert(
                "companies", "domain", domain, company_props
            )
            if company_action in {"skipped_existing", "updated"}:
                duplicates += 1
            if contact_props and row["email"]:
                contact_action, contact_body = await hubspot.upsert(
                    "contacts", "email", row["email"], contact_props
                )
                if contact_action in {"skipped_existing", "updated"}:
                    duplicates += 1

        objects = [company_body]
        if contact_body is not None:
            objects.append(contact_body)
        for body in objects:
            _assert_locked(body)
        fields_protected = _protected_count(*objects)
        protected += fields_protected

        record = {
            "domain": domain,
            "event_id": row["event_id"],
            "source_url": row["source_url"],
            "author_login": row["author_login"],
            "company": {"action": company_action, **company_body},
            "contact": None if contact_body is None else {"action": contact_action, **contact_body},
        }
        payloads["hubspot"].append(record)
        payloads["slack"].append(card)
        enrichment_rows = db.conn.execute(
            """
            SELECT n.event_id, n.domain, n.provider_used, n.request_json,
                   n.actual_spend_usd, n.projected_scale_cost_usd
            FROM scans s
            JOIN enrichments n ON n.event_id = s.event_id
            WHERE s.run_id = ? AND n.domain = ?
            """,
            (run_id, domain),
        ).fetchall()
        for enrichment in enrichment_rows:
            payloads["enrichment"].append(
                {
                    "event_id": enrichment["event_id"],
                    "domain": enrichment["domain"],
                    "provider_used": enrichment["provider_used"],
                    "actual_spend_usd": enrichment["actual_spend_usd"],
                    "projected_scale_cost_usd": enrichment["projected_scale_cost_usd"],
                    "requests": json.loads(enrichment["request_json"] or "[]"),
                }
            )
        if discord_webhook or dry_run:
            payloads["discord"].append({"content": card["text"]})

        db.save_crm(
            run_id=run_id,
            event_id=row["event_id"],
            domain=domain,
            email=row["email"],
            action=company_action,
            duplicates_prevented=1 if company_action in {"skipped_existing", "updated"} else 0,
            fields_protected=fields_protected,
            dry_run=dry_run or hubspot is None,
            payload=record,
        )

        if not dry_run and slack_webhook:
            response = await request_with_backoff(
                http, "POST", slack_webhook, json=card, sleeper=sleeper
            )
            response.raise_for_status()
        if not dry_run and discord_webhook:
            response = await request_with_backoff(
                http,
                "POST",
                discord_webhook,
                json={"content": card["text"]},
                sleeper=sleeper,
            )
            response.raise_for_status()

    logger.info(
        "route accounts=%s duplicates_prevented=%s fields_protected=%s dry_run=%s",
        len(best),
        duplicates,
        protected,
        dry_run or hubspot is None,
    )
    return {
        "accounts": len(best),
        "duplicates_prevented": duplicates,
        "fields_protected": protected,
        "payloads": payloads,
    }
