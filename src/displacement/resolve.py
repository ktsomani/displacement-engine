from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx

from displacement.db import Database
from displacement.models import AuthorProfile, EngineConfig, OrgMembership, Resolution
from displacement.net import GitHubClient

logger = logging.getLogger(__name__)

FREE_EMAIL_DOMAINS = {
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "yahoo.co.uk",
    "ymail.com",
    "proton.me",
    "protonmail.com",
    "pm.me",
    "icloud.com",
    "me.com",
    "mac.com",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "msn.com",
    "aol.com",
    "gmx.com",
    "gmx.net",
    "mail.com",
    "yandex.com",
    "yandex.ru",
    "fastmail.com",
    "zoho.com",
    "duck.com",
    "hey.com",
    "qq.com",
    "163.com",
}

BLOCKED_DOMAINS = {
    "github.com",
    "github.io",
    "noreply.github.com",
    "users.noreply.github.com",
    "localhost",
}

EDU_SUFFIXES = (".edu", ".ac.uk", ".edu.au", ".edu.cn", ".edu.sg", ".ac.jp", ".ac.in")

# `blog` was removed from the User type; the public site is `websiteUrl`.
# `email` requires read:user / user:email. A missing scope nulls the whole user,
# so the public query is the fallback and commit search still supplies work email.
USER_QUERY = """
query($login: String!) {
  rateLimit { remaining resetAt }
  user(login: $login) {
    login
    name
    company
    websiteUrl
    email
    bio
    organizations(first: 10) {
      nodes { login websiteUrl }
    }
  }
}
"""

USER_QUERY_PUBLIC = """
query($login: String!) {
  rateLimit { remaining resetAt }
  user(login: $login) {
    login
    name
    company
    websiteUrl
    bio
    organizations(first: 10) {
      nodes { login websiteUrl }
    }
  }
}
"""

ORG_QUERY = """
query($login: String!) {
  rateLimit { remaining resetAt }
  organization(login: $login) {
    login
    websiteUrl
  }
}
"""

_DOMAIN_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")


def is_commercial_domain(domain: str | None) -> bool:
    if not domain:
        return False
    host = domain.strip().lower().rstrip(".").removeprefix("www.")
    if not _DOMAIN_RE.match(host):
        return False
    if host in FREE_EMAIL_DOMAINS or host in BLOCKED_DOMAINS:
        return False
    if host.endswith(".github.io") or host.endswith(".noreply.github.com"):
        return False
    if ".edu." in host or any(host.endswith(suffix) for suffix in EDU_SUFFIXES):
        return False
    return True


def email_domain(email: str | None) -> str | None:
    if not email or "@" not in email:
        return None
    lowered = email.strip().lower()
    if "noreply.github.com" in lowered:
        return None
    domain = lowered.split("@", 1)[1]
    if not is_commercial_domain(domain):
        return None
    return domain.removeprefix("www.")


def host_from_url(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    if "://" not in text:
        text = "https://" + text
    host = urlparse(text).hostname
    if not host:
        return None
    host = host.lower().removeprefix("www.")
    if not is_commercial_domain(host):
        return None
    return host


def company_field_hint(company: str | None) -> tuple[str, str] | None:
    """Return ('domain', host) or ('org', login). Never invent a domain from a display name."""
    if not company:
        return None
    text = company.strip()
    if text.startswith("@"):
        login = text[1:].strip().strip("/")
        return ("org", login) if login else None
    if "://" in text or text.startswith("www."):
        host = host_from_url(text)
        return ("domain", host) if host else None
    candidate = text.lower().removeprefix("www.")
    if is_commercial_domain(candidate):
        return ("domain", candidate)
    return None


def passes_icp(domain: str | None, targets: set[str] | None) -> bool:
    if not is_commercial_domain(domain):
        return False
    assert domain is not None
    if targets is None:
        return True
    return domain.lower() in targets


def choose_resolution(
    profile: AuthorProfile,
    *,
    mega_orgs: set[str],
) -> Resolution:
    """Prefer recent commit email, then an active org site, then a bio-only domain.

    Bio-only matches stay at confidence `medium` (stale-bio guard). Commit email and
    org website matches are `high`.
    """
    mega = {name.lower() for name in mega_orgs}
    medium: list[tuple[str, str]] = []
    org_hits: list[tuple[str, str]] = []

    hint = company_field_hint(profile.company)
    if hint and hint[0] == "domain":
        medium.append(("profile_company", hint[1]))
    blog = host_from_url(profile.blog)
    if blog:
        medium.append(("profile_blog", blog))
    profile_email = email_domain(profile.email)
    if profile_email:
        medium.append(("profile_email", profile_email))

    hinted_org = hint[1].lower() if hint and hint[0] == "org" else None
    for org in profile.organizations:
        login = org.login.lower()
        if login in mega:
            continue
        website = host_from_url(org.website_url)
        if not website:
            continue
        if hinted_org and login == hinted_org:
            org_hits.insert(0, ("org", website))
        else:
            org_hits.append(("org", website))

    for raw_email in profile.commit_emails:
        domain = email_domain(raw_email)
        if domain:
            return Resolution(
                author_login=profile.login,
                domain=domain,
                resolution_source="commit_email",
                resolution_confidence="high",
                icp_pass=False,
            )

    if org_hits:
        source, domain = org_hits[0]
        return Resolution(
            author_login=profile.login,
            domain=domain,
            resolution_source=source,
            resolution_confidence="high",
            icp_pass=False,
        )
    if medium:
        source, domain = medium[0]
        return Resolution(
            author_login=profile.login,
            domain=domain,
            resolution_source=source,
            resolution_confidence="medium",
            icp_pass=False,
        )
    return Resolution(
        author_login=profile.login,
        drop_reason="unresolved",
    )


def _email_scope_blocked(payload: dict[str, Any]) -> bool:
    user = (payload.get("data") or {}).get("user")
    if user:
        return False
    for error in payload.get("errors") or []:
        message = (error.get("message") or "").lower()
        if "email" in message and "scope" in message:
            return True
    return False


def _profile_from_user(payload: dict[str, Any], login: str) -> AuthorProfile | None:
    user = ((payload.get("data") or {}).get("user")) or None
    if not user:
        return None
    orgs: list[OrgMembership] = []
    for node in ((user.get("organizations") or {}).get("nodes") or []):
        if not node or not node.get("login"):
            continue
        orgs.append(OrgMembership(login=node["login"], website_url=node.get("websiteUrl")))
    return AuthorProfile(
        login=user.get("login") or login,
        name=user.get("name"),
        company=user.get("company"),
        blog=user.get("websiteUrl") or user.get("blog"),
        email=user.get("email"),
        bio=user.get("bio"),
        organizations=orgs,
    )


def _commit_emails(payload: dict[str, Any]) -> list[str]:
    emails: list[str] = []
    for item in payload.get("items") or []:
        commit = (item or {}).get("commit") or {}
        for party in ("author", "committer"):
            email = ((commit.get(party) or {}).get("email")) or ""
            if email and email not in emails:
                emails.append(email)
    return emails


async def _load_profile(
    github: GitHubClient,
    db: Database,
    login: str,
    *,
    fetch_commits: bool,
    mega_orgs: set[str],
) -> AuthorProfile | None:
    cached = db.get_profile(login)
    if cached is not None:
        logger.debug("profile cache hit for %s", login)
        return cached

    payload = await github.graphql(USER_QUERY, {"login": login})
    if _email_scope_blocked(payload):
        payload = await github.graphql(USER_QUERY_PUBLIC, {"login": login})
    profile = _profile_from_user(payload, login)
    if profile is None:
        return None

    hint = company_field_hint(profile.company)
    if hint and hint[0] == "org":
        already = {org.login.lower() for org in profile.organizations}
        if hint[1].lower() not in already:
            org_payload = await github.graphql(ORG_QUERY, {"login": hint[1]})
            org = (org_payload.get("data") or {}).get("organization")
            if org and org.get("login"):
                profile.organizations.insert(
                    0,
                    OrgMembership(login=org["login"], website_url=org.get("websiteUrl")),
                )

    # Commit search is the expensive hop. Skip it when an active non-mega org site
    # already resolves the author. Bio-only and empty profiles still fetch commits
    # so a stale company string cannot outrank a recent work email.
    provisional = choose_resolution(profile, mega_orgs=mega_orgs)
    needs_commits = fetch_commits and provisional.resolution_confidence != "high"
    if needs_commits:
        try:
            commits = await github.get_json(
                "https://api.github.com/search/commits",
                {
                    "q": f"author:{login}",
                    "sort": "author-date",
                    "order": "desc",
                    "per_page": 5,
                },
            )
            profile.commit_emails = _commit_emails(commits)
        except Exception as exc:
            # 422 means GitHub will never search this author, so an empty result is final.
            # Anything else is temporary. Caching it would hide a work email for days.
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            if status != 422:
                logger.warning("commit search failed for %s; not caching the profile", login)
                return profile
            logger.info("commit search not supported for %s", login)
    db.save_profile(profile)
    return profile


async def resolve_authors(
    github: GitHubClient,
    db: Database,
    config: EngineConfig,
    run_id: str,
    targets: set[str] | None,
) -> dict[str, int]:
    events = db.scanned_events(run_id)
    logins: list[str] = []
    seen: set[str] = set()
    for event in events:
        # HN usernames are not GitHub logins, and job posts already name the employer.
        if event.source in {"hn", "job_post"} or not event.author_login:
            continue
        if event.author_login not in seen:
            seen.add(event.author_login)
            logins.append(event.author_login)

    commercial = 0
    icp = 0
    for login in logins[: config.max_authors]:
        profile = await _load_profile(
            github,
            db,
            login,
            fetch_commits=True,
            mega_orgs=set(config.mega_orgs),
        )
        if profile is None:
            resolution = Resolution(author_login=login, drop_reason="profile_missing")
        else:
            resolution = choose_resolution(profile, mega_orgs=set(config.mega_orgs))
        if resolution.domain and is_commercial_domain(resolution.domain):
            commercial += 1
            if passes_icp(resolution.domain, targets):
                resolution.icp_pass = True
                icp += 1
            else:
                resolution.icp_pass = False
                resolution.drop_reason = "outside_icp"
        elif resolution.drop_reason is None:
            resolution.drop_reason = "unresolved"
        db.save_resolution(run_id, resolution)
        if not resolution.icp_pass:
            logger.debug(
                "dropped %s reason=%s domain=%s",
                login,
                resolution.drop_reason,
                resolution.domain,
            )
    # Authors past the cap are not failed ICP rows; they are deferred.
    logger.info(
        "resolve commercial_authors=%s icp_authors=%s considered=%s",
        commercial,
        icp,
        min(len(logins), config.max_authors),
    )
    return {"resolved_commercial": commercial, "passed_icp_gate": icp}
