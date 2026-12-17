from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from displacement.db import Database
from displacement.models import EngineConfig, Event
from displacement.net import GitHubClient, request_with_backoff

logger = logging.getLogger(__name__)

ISSUES_QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  rateLimit { remaining resetAt }
  repository(owner: $owner, name: $name) {
    issues(
      first: $pageSize
      after: $cursor
      orderBy: {field: UPDATED_AT, direction: DESC}
      states: [OPEN]
    ) {
      pageInfo { hasNextPage endCursor }
      nodes {
        id
        number
        title
        url
        body
        createdAt
        updatedAt
        author { login }
      }
    }
  }
}
"""

DISCUSSIONS_QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  rateLimit { remaining resetAt }
  repository(owner: $owner, name: $name) {
    discussions(
      first: $pageSize
      after: $cursor
      orderBy: {field: UPDATED_AT, direction: DESC}
    ) {
      pageInfo { hasNextPage endCursor }
      nodes {
        id
        number
        title
        url
        body
        createdAt
        updatedAt
        author { login }
      }
    }
  }
}
"""


def within_lookback(timestamp: str | None, days: int, *, now: datetime | None = None) -> bool:
    if not timestamp:
        return False
    current = now or datetime.now(UTC)
    text = timestamp.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed >= current - timedelta(days=days)


def normalize_github_node(
    node: dict[str, Any],
    repo: str,
    source: str,
) -> Event | None:
    node_id = node.get("id")
    url = node.get("url")
    if not node_id or not url:
        return None
    author = node.get("author") or {}
    login = author.get("login")
    kind = "github_issue" if source == "github_issue" else "github_discussion"
    return Event(
        event_id=f"gh:{node_id}",
        source=kind,  # type: ignore[arg-type]
        source_url=url,
        repo=repo,
        title=(node.get("title") or "").strip(),
        body=(node.get("body") or "").strip(),
        author_login=login,
        created_at=node.get("createdAt"),
    )


def normalize_hn_hit(hit: dict[str, Any]) -> Event | None:
    object_id = hit.get("objectID")
    if not object_id:
        return None
    title = (hit.get("title") or hit.get("story_title") or "").strip()
    body = (hit.get("story_text") or hit.get("comment_text") or "").strip()
    created = hit.get("created_at")
    return Event(
        event_id=f"hn:{object_id}",
        source="hn",
        source_url=f"https://news.ycombinator.com/item?id={object_id}",
        repo=None,
        title=title,
        body=body,
        author_login=hit.get("author"),
        created_at=created,
    )


async def _paginate_connection(
    github: GitHubClient,
    *,
    db: Database,
    run_id: str,
    query: str,
    owner: str,
    repo: str,
    connection: str,
    source: str,
    lookback_days: int,
    max_pages: int,
    page_size: int,
    now: datetime | None = None,
) -> tuple[int, int]:
    """Return (scanned, newly_inserted). Stops when a page is entirely cached or stale."""
    cursor: str | None = None
    scanned = 0
    inserted = 0
    for _page in range(max_pages):
        payload = await github.graphql(
            query,
            {"owner": owner, "name": repo, "cursor": cursor, "pageSize": page_size},
        )
        data = payload.get("data") or {}
        repository = data.get("repository")
        if not repository:
            errors = payload.get("errors") or []
            message = errors[0]["message"] if errors else "repository unavailable"
            logger.warning("Skipping %s/%s %s: %s", owner, repo, connection, message)
            break
        block = repository.get(connection)
        if not block:
            logger.info("%s/%s has no %s connection", owner, repo, connection)
            break
        nodes = [node for node in (block.get("nodes") or []) if node]
        page_info = block.get("pageInfo") or {}
        novel = 0
        saw_stale = False
        for node in nodes:
            activity = node.get("updatedAt") or node.get("createdAt")
            if not within_lookback(activity, lookback_days, now=now):
                saw_stale = True
                continue
            event = normalize_github_node(node, f"{owner}/{repo}", source)
            if event is None:
                continue
            scanned += 1
            if db.upsert_event(event, run_id):
                inserted += 1
                novel += 1
        if saw_stale or novel == 0 or not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")
        if not cursor:
            break
    return scanned, inserted


async def ingest_github(
    github: GitHubClient,
    db: Database,
    config: EngineConfig,
    run_id: str,
    *,
    now: datetime | None = None,
) -> dict[str, int]:
    scanned = 0
    inserted = 0
    for competitor in config.competitors:
        for query, connection, source in (
            (ISSUES_QUERY, "issues", "github_issue"),
            (DISCUSSIONS_QUERY, "discussions", "github_discussion"),
        ):
            page_scanned, page_inserted = await _paginate_connection(
                github,
                db=db,
                run_id=run_id,
                query=query,
                owner=competitor.owner,
                repo=competitor.repo,
                connection=connection,
                source=source,
                lookback_days=config.lookback_days,
                max_pages=config.max_pages,
                page_size=config.page_size,
                now=now,
            )
            scanned += page_scanned
            inserted += page_inserted
    logger.info("github ingest scanned=%s new=%s", scanned, inserted)
    return {"threads_scanned": scanned, "threads_inserted": inserted}


async def ingest_hn(
    client,
    db: Database,
    config: EngineConfig,
    run_id: str,
    *,
    sleeper=None,
    now: datetime | None = None,
) -> dict[str, int]:
    scanned = 0
    inserted = 0
    if not config.hn_queries:
        return {"threads_scanned": 0, "threads_inserted": 0}
    current = now or datetime.now(UTC)
    cutoff = int((current - timedelta(days=config.lookback_days)).timestamp())
    for query in config.hn_queries:
        response = await request_with_backoff(
            client,
            "GET",
            "https://hn.algolia.com/api/v1/search_by_date",
            params={
                "query": query,
                "tags": "story",
                "hitsPerPage": config.max_hn_hits,
                "numericFilters": f"created_at_i>{cutoff}",
            },
            sleeper=sleeper,
        )
        response.raise_for_status()
        payload = response.json()
        for hit in (payload.get("hits") or [])[: config.max_hn_hits]:
            event = normalize_hn_hit(hit)
            if event is None:
                continue
            scanned += 1
            if db.upsert_event(event, run_id):
                inserted += 1
    logger.info("hn ingest scanned=%s new=%s", scanned, inserted)
    return {"threads_scanned": scanned, "threads_inserted": inserted}
