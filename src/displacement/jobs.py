"""Public job boards as a signal source.

A job post names the employer, so no author has to be matched to a company. Posts are
scored with plain rules first. Only the best post per company reaches Gemini.
"""

from __future__ import annotations

import html
import logging
import re
from typing import Any

import httpx

from displacement.db import Database
from displacement.models import EngineConfig, Event, JobBoard, Resolution
from displacement.net import request_with_backoff
from displacement.resolve import passes_icp

logger = logging.getLogger(__name__)

BOARD_URLS = {
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{slug}",
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
}

_PAID = re.compile(r"\b(?:datadog|new relic)\b", re.IGNORECASE)
_OPEN = re.compile(r"\b(?:opentelemetry|otel|grafana|prometheus|jaeger)\b", re.IGNORECASE)
_ROLE = re.compile(r"\b(?:observability|telemetry)\b", re.IGNORECASE)
_TOPIC = (
    r"(?:observability|telemetry|datadog|new relic|opentelemetry|otel|grafana|prometheus|jaeger)"
)
_CHANGE = r"(?:migrat\w*|consolidat\w*|replac\w*|self-host\w*|costs?|spend)"
# The words must be close together. "Observability ... leading migrations" at opposite
# ends of a long list is two separate skills, not an observability migration.
_CHANGE_NEAR_TOPIC = re.compile(
    rf"\b{_TOPIC}\b[^.\n]{{0,60}}\b{_CHANGE}\b|\b{_CHANGE}\b[^.\n]{{0,60}}\b{_TOPIC}\b",
    re.IGNORECASE,
)


def score_job(title: str, text: str) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    if _CHANGE_NEAR_TOPIC.search(text):
        score += 3
        reasons.append("observability cost or migration")
    if _PAID.search(text) and _OPEN.search(text):
        score += 2
        reasons.append("paid and open source tools together")
    if _ROLE.search(title):
        score += 2
        reasons.append("dedicated observability role")
    return score, reasons


def html_to_text(content: str) -> str:
    """Greenhouse escapes its HTML once more inside JSON. Keep block breaks as newlines."""
    text = re.sub(r"(?i)<br\s*/?>|</(?:p|li|div|h\d|ul|ol)>", "\n", html.unescape(content))
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).replace("\xa0", " ")
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def normalize_job(board: JobBoard, job: dict[str, Any]) -> Event | None:
    job_id, title = job.get("id"), (job.get("title") or "").strip()
    url = job.get("jobUrl") or job.get("absolute_url")
    if not job_id or not title or not url:
        return None
    body = job.get("descriptionPlain") or html_to_text(job.get("content") or "")
    return Event(
        event_id=f"job:{board.provider}:{board.slug}:{job_id}",
        source="job_post",
        source_url=url,
        title=f"[Job post] {title}",
        body=body.strip(),
        author_login=f"{board.provider}:{board.slug}",
        created_at=job.get("publishedAt") or job.get("first_published") or job.get("updated_at"),
    )


async def ingest_jobs(
    client: httpx.AsyncClient,
    db: Database,
    config: EngineConfig,
    run_id: str,
    targets: set[str] | None,
    *,
    sleeper=None,
) -> dict[str, int]:
    scanned = 0
    best: list[tuple[int, Event, JobBoard]] = []
    for board in config.job_boards:
        try:
            response = await request_with_backoff(
                client, "GET", BOARD_URLS[board.provider].format(slug=board.slug), sleeper=sleeper
            )
            response.raise_for_status()
            jobs = response.json().get("jobs") or []
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("job board %s skipped: %s", board.slug, type(exc).__name__)
            continue
        scanned += len(jobs)
        top: tuple[int, Event] | None = None
        for job in jobs:
            event = normalize_job(board, job)
            if event is None:
                continue
            score, reasons = score_job(event.title, event.body)
            # Break ties by id, so a board that reorders its posts does not change the lead.
            if score >= config.job_min_score and (
                top is None or (-score, event.event_id) < (-top[0], top[1].event_id)
            ):
                top = (score, event)
                logger.debug("%s score=%s %s", event.event_id, score, reasons)
        if top is not None:
            best.append((*top, board))

    best.sort(key=lambda item: (-item[0], item[1].event_id))
    kept = best[: config.max_job_posts]
    for score, event, board in kept:
        db.upsert_event(event, run_id)
        icp = passes_icp(board.domain, targets)
        db.save_resolution(
            run_id,
            Resolution(
                author_login=event.author_login or "",
                domain=board.domain,
                resolution_source="job_board",
                resolution_confidence="high",
                icp_pass=icp,
                drop_reason=None if icp else "outside_icp",
            ),
        )
        logger.info("job signal %s score=%s %s", board.domain, score, event.title)
    logger.info(
        "job ingest boards=%s posts=%s companies_matched=%s kept=%s",
        len(config.job_boards),
        scanned,
        len(best),
        len(kept),
    )
    return {"posts_scanned": scanned, "companies_matched": len(best), "kept": len(kept)}
