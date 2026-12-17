from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PainCategory = Literal[
    "scaling",
    "pricing",
    "missing_enterprise_feature",
    "reliability",
    "basic_bug",
    "noise",
]
Confidence = Literal["high", "medium"]


class Economics(BaseModel):
    free_tier: bool = True
    apollo_projected_usd: float = 0.20
    hunter_projected_usd: float = 0.10


class Competitor(BaseModel):
    owner: str
    repo: str


class JobBoard(BaseModel):
    """The domain is explicit because a board slug can belong to a different company."""

    provider: Literal["ashby", "greenhouse"]
    slug: str
    domain: str


class BackupLLM(BaseModel):
    base_url: str
    model: str


class EngineConfig(BaseModel):
    lookback_days: int = 14
    max_pages: int = 2
    page_size: int = 20
    max_authors: int = 50
    max_triage: int = 25
    max_triage_per_author: int = Field(default=2, ge=1)
    max_hn_hits: int = 10
    gemini_model: str = "gemini-4-hydrogen"
    gemini_rpm: int = 5
    backup_llm: BackupLLM | None = None
    target_accounts_csv: str | None = None
    economics: Economics = Field(default_factory=Economics)
    competitors: list[Competitor]
    hn_queries: list[str] = Field(default_factory=list)
    mega_orgs: list[str] = Field(default_factory=list)
    job_boards: list[JobBoard] = Field(default_factory=list)
    job_min_score: int = Field(default=3, ge=1)
    max_job_posts: int = Field(default=12, ge=1)


class Event(BaseModel):
    event_id: str
    source: Literal["github_issue", "github_discussion", "hn", "job_post"]
    source_url: str
    repo: str | None = None
    title: str = ""
    body: str = ""
    author_login: str | None = None
    created_at: str | None = None

    def thread_text(self) -> str:
        title = self.title.strip()
        body = self.body.strip()
        if title and body:
            return f"{title}\n\n{body}"
        return title or body


class OrgMembership(BaseModel):
    login: str
    website_url: str | None = None


class AuthorProfile(BaseModel):
    login: str
    name: str | None = None
    company: str | None = None
    blog: str | None = None
    email: str | None = None
    bio: str | None = None
    organizations: list[OrgMembership] = Field(default_factory=list)
    commit_emails: list[str] = Field(default_factory=list)


class Resolution(BaseModel):
    author_login: str
    domain: str | None = None
    resolution_source: str | None = None
    resolution_confidence: Confidence | None = None
    icp_pass: bool = False
    drop_reason: str | None = None


class TriageResult(BaseModel):
    pain_category: PainCategory
    severity: int = Field(ge=1, le=5)
    verbatim_quote: str
    public_help_draft: str
    account_brief: str


class TriageRecord(BaseModel):
    event_id: str
    author_login: str
    domain: str
    source_url: str
    pain_category: PainCategory
    severity: int
    verbatim_quote: str
    public_help_draft: str
    account_brief: str
    model: str
    resolution_confidence: str | None = None


class EnrichmentHit(BaseModel):
    provider_used: str
    email: str | None = None
    contact_name: str | None = None
    contact_title: str | None = None
    verified: bool = False
    actual_spend_usd: float = 0.0
    projected_scale_cost_usd: float = 0.0
    requests: list[dict] = Field(default_factory=list)
