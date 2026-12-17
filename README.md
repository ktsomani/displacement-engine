# Displacement

Finds companies with a problem a product can solve, checks the evidence, and prepares CRM and Slack updates. The example configuration looks for teams with an observability cost or scaling problem, as prospects for [SigNoz](https://signoz.io). This is an independent project and is not affiliated with SigNoz.

## What a live run found

A dry run on 17 December 2026 gave these counts:

| Step | Count |
| --- | --- |
| Job posts read, from 45 company job boards | 5,892 |
| Companies with an observability signal | 20 |
| Shortlisted | 12 |
| Scored by the model before its quota ran out | 7 |
| Rated 4 out of 5 | 5 |

GitHub issues and Hacker News were the first sources tried. Complaints there were rare, and most authors could not be matched to an employer. A job post names the employer and describes the work, so job posts became the main source.

**What this does not show.** The 45 boards were chosen by hand. Scoring accuracy has not been measured. A job post shows a priority, not an intent to buy.

## Pipeline

1. **Ingest** open GitHub issues and discussions, Hacker News stories, and public Ashby and Greenhouse job boards.
2. **Match** GitHub authors to a company domain using their profile, organizations and recent commit email. Job posts skip this step because the employer is known. Hacker News authors cannot be matched yet, so those stories are stored but never become leads.
3. **Shortlist** job posts with plain rules before any model call: cost or migration wording close to an observability term, paid and open source tools in one post, or a dedicated observability role. Only the best post per company is kept.
4. **Score** with Gemini against a fixed JSON schema. The quote must be an exact substring of the source, or the result is dropped. An optional `backup_llm` takes over when Gemini fails.
5. **Enrich** leads rated 4 or higher through Apollo, then Hunter, stopping at the first verified engineering leader.
6. **Route** to HubSpot and Slack. Company records are keyed by domain. `lifecyclestage`, `notes` and `hubspot_owner_id` are never sent, so rep-owned fields stay untouched.

## Status

| Part | State |
| --- | --- |
| GitHub, Hacker News, job boards, Gemini | Run against live services |
| Backup model | Tested with recorded responses only |
| Apollo, Hunter, HubSpot, Slack | Tested with recorded responses only |

Known limits:

- Author matching accepts some personal and hosting domains, such as `*.vercel.app`, as companies.
- The receipt's Actual Spend covers enrichment only. It is reported as `$0.00` while `economics.free_tier` is on, and it leaves out model costs.
- CRM Duplicates Prevented also counts accounts seen in earlier dry runs.

## Run

```bash
uv sync --group dev
cp .env.example .env   # add GITHUB_TOKEN and GEMINI_API_KEY
uv run displacement run --config competitors.yaml --dry-run
```

`--dry-run` reads live public data and writes what it would send to `out/dry_run_payloads.json`. Nothing reaches HubSpot or Slack. To target another product, change the sources in `competitors.yaml`, the prompt in `triage_and_enrich.py` and the rules in `jobs.py`.

Tests run offline:

```bash
uv run ruff check .
uv run pytest
```

Built with AI coding agents.
