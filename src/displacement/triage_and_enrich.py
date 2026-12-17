from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from displacement.db import Database
from displacement.jobs import score_job
from displacement.models import (
    EngineConfig,
    EnrichmentHit,
    Event,
    Resolution,
    TriageRecord,
    TriageResult,
)
from displacement.net import request_with_backoff

logger = logging.getLogger(__name__)

Sleeper = Callable[[float], Awaitable[None]]
MAX_TRIAGE_FAILURES = 3
GEMINI_TIMEOUT_MS = 60_000

DECISION_MAKER_TITLES = [
    "VP of Engineering",
    "VP Engineering",
    "CTO",
    "Chief Technology Officer",
    "Head of Platform",
]

BANNED_BRIEF_PHRASES = (
    "i saw your",
    "github issue",
    "your issue",
    "your post",
    "your thread",
    "on github",
)

GEMINI_RESPONSE_FORMAT = {
    "type": "text",
    "mime_type": "application/json",
    "schema": {
        "type": "object",
        "properties": {
            "pain_category": {
                "type": "string",
                "enum": [
                    "scaling",
                    "pricing",
                    "missing_enterprise_feature",
                    "reliability",
                    "basic_bug",
                    "noise",
                ],
            },
            "severity": {"type": "integer"},
            "verbatim_quote": {"type": "string"},
            "public_help_draft": {"type": "string"},
            "account_brief": {"type": "string"},
        },
        "required": [
            "pain_category",
            "severity",
            "verbatim_quote",
            "public_help_draft",
            "account_brief",
        ],
    },
}

SYSTEM_INSTRUCTION = (
    "You triage one public developer thread for SigNoz, an open source observability "
    "platform built on OpenTelemetry (logs, metrics and traces). "
    "Use severity 4 or 5 only when a commercial team running these tools in its own "
    "environment is hitting one of: observability scaling limits (ingest volume, "
    "cardinality, retention, query speed, collector memory or dropped data); Datadog or "
    "New Relic pricing shock; or the ongoing burden of operating and maintaining "
    "OpenTelemetry, Grafana or Jaeger. Severity 5 also needs evidence that the team is "
    "blocked or looking to switch. "
    "Use severity 3 or lower for ordinary bugs, feature requests, docs, internal project "
    "work by maintainers or contributors, and hobby or homelab use. "
    "If the thread does not show a team affected in its own environment, do not go above 3. "
    "The company domain is inferred from a public profile, so do not treat it as evidence "
    "that the company itself is evaluating, buying or switching. "
    "A title starting with [Job post] is the employer's own hiring page, so the domain is "
    "certain, and these rules replace the ones above. Use severity 4 when a main duty of "
    "the role is running, scaling, migrating or cutting the cost of the company's own "
    "observability stack, and 5 when the post says it is leaving or replacing a tool. Use "
    "2 when tools appear only as skills or in a general on-call duty. Use noise and 1 when "
    "the company sells observability or the work is an observability feature for its "
    "customers. Quote the sentence that describes the duty. A job post shows a priority, "
    "not an intent to buy, so do not claim the company is evaluating vendors. "
    "verbatim_quote MUST be an exact contiguous substring of the thread, copied "
    "character for character. Do not invent companies, emails, metrics, or quotes. "
    "public_help_draft is a zero-pitch technical workaround a DevRel engineer could "
    "post publicly. account_brief is exactly two sentences for an account executive. "
    "Never tell the AE to say they saw a GitHub issue, post, or thread. "
    "Use pain_category noise and severity 1 for praise, spam, "
    "unrelated chatter, or an author announcing or promoting their own tool."
)

_TITLE_RE = re.compile(
    r"\b(cto|vp of engineering|vp engineering|chief technology officer|head of platform)\b",
    re.IGNORECASE,
)

FALLBACK_MODEL = "local-grounded-fallback-v2"
_FALLBACK_PREFIX = "local-grounded-fallback"


def _terms(*patterns: str) -> re.Pattern[str]:
    """Match whole terms only, so "sso" does not hit "processor"."""
    return re.compile(rf"\b(?:{'|'.join(patterns)})\b", re.IGNORECASE)


_FALLBACK_RULES: list[tuple[str, re.Pattern[str], int]] = [
    (
        "reliability",
        _terms(
            r"outages?", r"data loss", r"corrupt(?:s|ed|ing|ion)?", r"unavailable", r"incidents?"
        ),
        5,
    ),
    ("pricing", _terms(r"pricing", r"expensive", r"too costly", r"license costs?", r"billing"), 4),
    (
        "missing_enterprise_feature",
        _terms(r"sso", r"saml", r"scim", r"soc ?2", r"audit logs?", r"rbac"),
        4,
    ),
    # Bare "memory" is not pain: "answered in memory" describes a feature.
    (
        "scaling",
        _terms(
            r"oom(?:s|[- ]?killed)?",
            r"out of memory",
            r"memory (?:leak(?:s|ed|ing)?|usage|consumption|pressure|exhaust(?:ed|ion))",
            r"(?:does not|doesn't) scale",
            r"latency",
            r"time(?:d |s )?outs?",
            r"timeouterror",
        ),
        4,
    ),
    (
        "basic_bug",
        _terms(r"bugs?", r"\w*errors?", r"\w*exceptions?", r"crash(?:es|ed|ing)?", r"tracebacks?"),
        2,
    ),
]

# Titles only. Body phrases such as "we just launched" also appear in real complaints.
_LAUNCH_TITLE_RE = re.compile(
    r"^\W*(?:show(?:\s+hn|\s+and\s+tell)?\s*[:\]\u2013\u2014-]|(?:introducing|announcing)\b)",
    re.IGNORECASE,
)


def is_launch_post(title: str) -> bool:
    """True when the title announces the author's own project."""
    return _LAUNCH_TITLE_RE.match(title) is not None


class ProvenanceError(ValueError):
    pass


class RpmLimiter:
    """Strict requests-per-minute gate. Default 5 RPM keeps the Gemini free tier idle."""

    def __init__(self, rpm: float, sleeper: Sleeper | None = None, clock=time.monotonic):
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.interval = 60.0 / rpm
        self.sleeper = sleeper or asyncio.sleep
        self.clock = clock
        self._next = 0.0

    async def acquire(self) -> None:
        now = self.clock()
        wait = self._next - now
        if wait > 0:
            await self.sleeper(wait)
        self._next = self.clock() + self.interval


def assert_verbatim(quote: str, thread: str) -> str:
    cleaned = quote.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        inner = cleaned[1:-1]
        if inner and inner in thread:
            cleaned = inner
    if not cleaned or cleaned not in thread:
        raise ProvenanceError("verbatim_quote is not an exact substring of the source thread")
    return cleaned


def sanitize_brief(brief: str, domain: str, category: str, severity: int) -> str:
    lowered = brief.lower()
    if not brief.strip() or any(phrase in lowered for phrase in BANNED_BRIEF_PHRASES):
        label = category.replace("_", " ")
        return (
            f"{domain} is showing {label} pain at severity {severity}. "
            "Lead with a technical comparison and a concrete workaround, "
            "without describing how the signal was collected."
        )
    return brief.strip()


def fallback_triage(thread: str, domain: str) -> TriageResult:
    """Grounded heuristic used only when GEMINI_API_KEY is absent during dry-run.

    The quote is sliced from the thread. Nothing is invented.
    """
    parts = re.split(r"(?<=[.!?])\s+", thread.strip())
    sentences = [part.strip() for part in parts if part.strip()] or [thread.strip()]
    for category, pattern, severity in _FALLBACK_RULES:
        for sentence in sentences:
            if sentence in thread and pattern.search(sentence):
                return TriageResult(
                    pain_category=category,  # type: ignore[arg-type]
                    severity=severity,
                    verbatim_quote=sentence,
                    public_help_draft=_help_draft(category),
                    account_brief=sanitize_brief("", domain, category, severity),
                )
    quote = sentences[0] if sentences[0] in thread else thread.strip()
    return TriageResult(
        pain_category="noise",
        severity=1,
        verbatim_quote=quote,
        public_help_draft="No product workaround is warranted for this thread.",
        account_brief=sanitize_brief("", domain, "noise", 1),
    )


def _help_draft(category: str) -> str:
    drafts = {
        "scaling": (
            "Cap worker heap, shard the walk by top-level directory, and stream "
            "results instead of buffering the full tree in memory."
        ),
        "pricing": (
            "Publish the per-seat and overage formula next to the feature matrix, "
            "and offer a self-serve usage export so finance can model the bill."
        ),
        "missing_enterprise_feature": (
            "Document the current SSO/RBAC gap, the audit events you already emit, "
            "and a concrete configuration that covers the closest supported control."
        ),
        "reliability": (
            "Add a health endpoint and a retry budget with jitter, and publish the "
            "last incident window so operators can correlate failures."
        ),
        "basic_bug": (
            "Include the version, a minimal reproduction, and the exact error string "
            "so the failure can be confirmed against the current release."
        ),
        "noise": "No product workaround is warranted for this thread.",
    }
    return drafts.get(category, drafts["noise"])


def _is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    timed_out = "timeout" in type(exc).__name__.lower()
    return timed_out or _is_429(exc) or (isinstance(status, int) and status >= 500)


def _is_429(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    text = str(exc).lower()
    return (
        status == 429
        or "429" in text
        or "resource_exhausted" in text
        or "too many requests" in text
    )


def parse_verdict(raw: str, thread: str, domain: str) -> TriageResult:
    """Every model goes through the same schema, quote and brief checks."""
    parsed = TriageResult.model_validate_json(raw)
    parsed.verbatim_quote = assert_verbatim(parsed.verbatim_quote, thread)
    parsed.account_brief = sanitize_brief(
        parsed.account_brief, domain, parsed.pain_category, parsed.severity
    )
    return parsed


class BackupModel:
    """Any OpenAI-compatible endpoint. Used only when Gemini is missing or failing."""

    def __init__(self, *, api_key: str, base_url: str, model: str, transport=None):
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._transport = transport

    async def complete(self, prompt: str) -> str:
        schema = json.dumps(GEMINI_RESPONSE_FORMAT["schema"])
        system = f"{SYSTEM_INSTRUCTION} Reply with one JSON object matching this schema: {schema}"
        async with httpx.AsyncClient(timeout=90.0, transport=self._transport) as client:
            response = await client.post(
                self._url,
                headers=self._headers,
                json={
                    "model": self.model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
        response.raise_for_status()
        payload = response.json()
        usage = payload.get("usage") or {}
        logger.info(
            "backup model %s used %s input and %s output tokens (billed by the provider)",
            self.model,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        content = payload["choices"][0]["message"]["content"].strip()
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", content)


class GeminiTriage:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-4-hydrogen",
        rpm: float = 5,
        client: Any | None = None,
        sleeper: Sleeper | None = None,
        allow_fallback: bool = False,
        backup: BackupModel | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.client = client
        self.allow_fallback = allow_fallback
        self.backup = backup
        self._quota_spent = False
        self.limiter = RpmLimiter(rpm, sleeper=sleeper)
        self.sleeper = sleeper or asyncio.sleep
        self.calls = 0

    def _sdk(self):
        if self.client is not None:
            return self.client
        if not self.api_key:
            return None
        from google import genai

        # Without a timeout, one stalled call can hold up the run for minutes.
        self.client = genai.Client(
            api_key=self.api_key,
            http_options={"timeout": GEMINI_TIMEOUT_MS, "retry_options": {"attempts": 1}},
        )
        return self.client

    def ready(self) -> bool:
        return self._sdk() is not None or self.backup is not None

    def supersedes(self, model: str) -> bool:
        """Keyword verdicts are provisional: Gemini or a newer rule set replaces them."""
        if not model.startswith(_FALLBACK_PREFIX):
            return False
        if self.ready():
            return True
        return self.allow_fallback and model != FALLBACK_MODEL

    async def triage(self, thread: str, domain: str) -> tuple[TriageResult, str]:
        sdk = self._sdk()
        if sdk is None and self.backup is None:
            if not self.allow_fallback:
                raise RuntimeError("GEMINI_API_KEY is required for triage")
            result = fallback_triage(thread, domain)
            result.verbatim_quote = assert_verbatim(result.verbatim_quote, thread)
            result.account_brief = sanitize_brief(
                result.account_brief, domain, result.pain_category, result.severity
            )
            return result, FALLBACK_MODEL

        prompt = (
            f"Company domain: {domain}\n\n"
            "Thread:\n"
            "-----\n"
            f"{thread}\n"
            "-----"
        )
        if sdk is not None and not self._quota_spent:
            try:
                return await self._ask_gemini(sdk, prompt, thread, domain), self.model
            except ProvenanceError:
                raise
            except Exception as exc:
                if self.backup is None:
                    raise
                # Do not repeat the full retry cycle for every remaining thread.
                self._quota_spent = _is_429(exc)
                logger.warning("Gemini failed (%s); using the backup", type(exc).__name__)
        raw = await self.backup.complete(prompt)
        self.calls += 1
        return parse_verdict(raw, thread, domain), self.backup.model

    async def _ask_gemini(self, sdk: Any, prompt: str, thread: str, domain: str) -> TriageResult:
        delay = 1.0
        last_error: BaseException | None = None
        for attempt in range(4):
            await self.limiter.acquire()
            try:
                interaction = await asyncio.to_thread(
                    sdk.interactions.create,
                    model=self.model,
                    input=prompt,
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_format=GEMINI_RESPONSE_FORMAT,
                )
                self.calls += 1
                raw = interaction.output_text
                if not isinstance(raw, str):
                    raw = json.dumps(raw)
                return parse_verdict(raw, thread, domain)
            except ProvenanceError:
                self.calls += 1
                last_error = ProvenanceError("model quote failed provenance check")
                logger.info("discarding triage attempt; quote was not in the thread")
                break
            except Exception as exc:
                last_error = exc
                if _is_transient(exc) and attempt < 3:
                    logger.warning("Gemini unavailable; backing off %.1fs", delay)
                    await self.sleeper(delay)
                    delay = min(delay * 2, 32)
                    continue
                raise
        raise ProvenanceError(str(last_error) if last_error else "triage failed")


def title_matches(title: str | None) -> bool:
    if not title:
        return False
    return _TITLE_RE.search(title) is not None


def pick_apollo(payload: dict[str, Any]) -> EnrichmentHit | None:
    people = payload.get("people") or payload.get("contacts") or []
    for person in people:
        email = person.get("email")
        status = (person.get("email_status") or "").lower()
        title = person.get("title") or person.get("headline") or ""
        if not email or status != "verified" or not title_matches(title):
            continue
        first = person.get("first_name") or ""
        last = person.get("last_name") or ""
        name = (person.get("name") or f"{first} {last}").strip() or None
        return EnrichmentHit(
            provider_used="apollo",
            email=email,
            contact_name=name,
            contact_title=title,
            verified=True,
        )
    return None


def pick_hunter(payload: dict[str, Any]) -> EnrichmentHit | None:
    data = payload.get("data") or {}
    emails = data.get("emails") or []
    for item in emails:
        email = item.get("value")
        title = item.get("position") or item.get("position_raw") or ""
        verification = ((item.get("verification") or {}).get("status") or "").lower()
        if not email or verification != "valid" or not title_matches(title):
            continue
        first = item.get("first_name") or ""
        last = item.get("last_name") or ""
        name = f"{first} {last}".strip() or None
        return EnrichmentHit(
            provider_used="hunter",
            email=email,
            contact_name=name,
            contact_title=title,
            verified=True,
        )
    return None


def apollo_body(domain: str) -> dict[str, Any]:
    return {
        "q_organization_domains_list": [domain],
        "person_titles": list(DECISION_MAKER_TITLES),
        "page": 1,
        "per_page": 5,
    }


def costs(free_tier: bool, projected: float) -> tuple[float, float]:
    projected = round(projected + 0.0, 2)
    actual = 0.0 if free_tier else projected
    return actual, projected


async def enrich_domain(
    client: httpx.AsyncClient,
    *,
    domain: str,
    apollo_key: str | None,
    hunter_key: str | None,
    economics,
    dry_run: bool,
    sleeper: Sleeper | None = None,
) -> EnrichmentHit:
    """Apollo then Hunter. Stop at the first verified decision-maker email."""
    body = apollo_body(domain)
    requests: list[dict] = [{"provider": "apollo", "payload": body}]
    apollo_cost = float(economics.apollo_projected_usd)
    hunter_cost = float(economics.hunter_projected_usd)

    if dry_run:
        actual, projected = costs(True, apollo_cost)
        return EnrichmentHit(
            provider_used="dry_run",
            verified=False,
            actual_spend_usd=actual,
            projected_scale_cost_usd=projected,
            requests=requests,
        )

    projected = 0.0
    if apollo_key:
        response = await request_with_backoff(
            client,
            "POST",
            "https://api.apollo.io/api/v1/mixed_people/api_search",
            headers={"x-api-key": apollo_key, "Content-Type": "application/json"},
            json=body,
            sleeper=sleeper,
        )
        projected += apollo_cost
        if response.status_code < 400:
            hit = pick_apollo(response.json())
            if hit and hit.verified:
                actual, projected_total = costs(economics.free_tier, projected)
                hit.actual_spend_usd = actual
                hit.projected_scale_cost_usd = projected_total
                hit.requests = requests
                return hit
        else:
            logger.info(
                "Apollo returned %s for %s; continuing to Hunter",
                response.status_code,
                domain,
            )
    else:
        logger.info("APOLLO_API_KEY missing; skipping Apollo for %s", domain)

    hunter_params = {
        "domain": domain,
        "seniority": "executive",
        "department": "executive",
        "limit": 5,
        "api_key": hunter_key or "",
    }
    requests.append({"provider": "hunter", "payload": {**hunter_params, "api_key": "***"}})
    if not hunter_key:
        actual, projected_total = costs(economics.free_tier, projected)
        return EnrichmentHit(
            provider_used="none",
            verified=False,
            actual_spend_usd=actual,
            projected_scale_cost_usd=projected_total,
            requests=requests,
        )

    response = await request_with_backoff(
        client,
        "GET",
        "https://api.hunter.io/v2/domain-search",
        params=hunter_params,
        sleeper=sleeper,
    )
    projected += hunter_cost
    hit = pick_hunter(response.json()) if response.status_code < 400 else None
    if hit and hit.verified:
        actual, projected_total = costs(economics.free_tier, projected)
        hit.actual_spend_usd = actual
        hit.projected_scale_cost_usd = projected_total
        hit.requests = requests
        return hit
    actual, projected_total = costs(economics.free_tier, projected)
    return EnrichmentHit(
        provider_used="none",
        verified=False,
        actual_spend_usd=actual,
        projected_scale_cost_usd=projected_total,
        requests=requests,
    )


def _triage_order(event: Event) -> int:
    """Job posts first, strongest first, because the employer is certain."""
    return -score_job(event.title, event.body)[0] if event.source == "job_post" else 1


def _eligible(record: TriageRecord) -> bool:
    return record.severity >= 4 and record.pain_category != "noise"


async def triage_and_enrich(
    db: Database,
    config: EngineConfig,
    run_id: str,
    *,
    gemini: GeminiTriage,
    http: httpx.AsyncClient,
    apollo_key: str | None,
    hunter_key: str | None,
    dry_run: bool,
    sleeper: Sleeper | None = None,
) -> dict[str, int]:
    resolutions = db.resolutions_for_run(run_id)
    llm_calls_before = gemini.calls
    triaged = 0
    failures = 0
    enriched = 0
    verified = 0
    per_author: Counter[str] = Counter()
    events = sorted(db.scanned_events(run_id), key=_triage_order)
    # Clear replaced verdicts up front so they cannot reach the receipt or routing,
    # even for threads that are skipped or fall past the cap below.
    for event in events:
        model = db.triage_model(event.event_id)
        if model is not None and gemini.supersedes(model):
            db.discard_triage(event.event_id)
    for event in events:
        if triaged >= config.max_triage:
            break
        if not event.author_login:
            continue
        resolution: Resolution | None = resolutions.get(event.author_login)
        if resolution is None or not resolution.icp_pass or not resolution.domain:
            continue
        if db.triage_exists(event.event_id):
            existing = _load_existing(db, event)
            if existing and _eligible(existing) and not db.enrichment_exists(event.event_id):
                hit = await _maybe_enrich(
                    db, config, http, event, existing, apollo_key, hunter_key, dry_run, sleeper
                )
                enriched += 1
                verified += int(hit.verified)
            continue
        if event.source == "job_post" and not gemini.ready():
            # Keyword rules find pain words in complaints. Job posts list them as skills.
            logger.info("skipping %s; job posts need Gemini", event.event_id)
            continue
        if is_launch_post(event.title):
            logger.info("skipping %s; launch post", event.event_id)
            continue
        if per_author[event.author_login] >= config.max_triage_per_author:
            logger.info("deferring %s; author cap reached", event.event_id)
            continue
        per_author[event.author_login] += 1
        try:
            result, model_name = await gemini.triage(event.thread_text(), resolution.domain)
        except ProvenanceError:
            logger.info("dropping %s after provenance failure", event.event_id)
            continue
        except Exception as exc:
            if not gemini.ready():
                raise
            # One bad call must not lose the run. The thread stays untriaged for next time.
            failures += 1
            logger.warning("triage failed for %s: %s", event.event_id, type(exc).__name__)
            if failures >= MAX_TRIAGE_FAILURES:
                logger.error("stopping triage after %s failures in a row", failures)
                break
            continue
        failures = 0
        record = TriageRecord(
            event_id=event.event_id,
            author_login=event.author_login,
            domain=resolution.domain,
            source_url=event.source_url,
            pain_category=result.pain_category,
            severity=result.severity,
            verbatim_quote=result.verbatim_quote,
            public_help_draft=result.public_help_draft,
            account_brief=result.account_brief,
            model=model_name,
            resolution_confidence=resolution.resolution_confidence,
        )
        if record.verbatim_quote not in event.thread_text():
            logger.info("dropping %s; quote failed local provenance check", event.event_id)
            continue
        db.save_triage(record)
        triaged += 1
        if _eligible(record):
            hit = await _maybe_enrich(
                db, config, http, event, record, apollo_key, hunter_key, dry_run, sleeper
            )
            enriched += 1
            verified += int(hit.verified)
    logger.info(
        "triage new=%s llm_calls=%s enriched=%s verified=%s",
        triaged,
        gemini.calls - llm_calls_before,
        enriched,
        verified,
    )
    return {
        "triaged": triaged,
        "llm_calls": gemini.calls - llm_calls_before,
        "enriched": enriched,
        "verified": verified,
    }


async def _maybe_enrich(
    db: Database,
    config: EngineConfig,
    http: httpx.AsyncClient,
    event: Event,
    record: TriageRecord,
    apollo_key: str | None,
    hunter_key: str | None,
    dry_run: bool,
    sleeper: Sleeper | None,
) -> EnrichmentHit:
    if db.enrichment_exists(event.event_id):
        return EnrichmentHit(provider_used="cached", verified=False)
    hit = await enrich_domain(
        http,
        domain=record.domain,
        apollo_key=apollo_key,
        hunter_key=hunter_key,
        economics=config.economics,
        dry_run=dry_run,
        sleeper=sleeper,
    )
    db.save_enrichment(event.event_id, record.domain, hit)
    return hit


def _load_existing(db: Database, event: Event) -> TriageRecord | None:
    row = db.conn.execute("SELECT * FROM triages WHERE event_id = ?", (event.event_id,)).fetchone()
    if row is None:
        return None
    return TriageRecord(
        event_id=row["event_id"],
        author_login=row["author_login"],
        domain=row["domain"],
        source_url=row["source_url"],
        pain_category=row["pain_category"],
        severity=row["severity"],
        verbatim_quote=row["verbatim_quote"],
        public_help_draft=row["public_help_draft"],
        account_brief=row["account_brief"],
        model=row["model"],
        resolution_confidence=row["resolution_confidence"],
    )


def dump_requests(hit: EnrichmentHit) -> str:
    return json.dumps(hit.requests)
