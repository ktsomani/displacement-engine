from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path

import httpx
import typer
from rich.console import Console
from rich.markdown import Markdown

from displacement.config import load_config, load_target_accounts
from displacement.db import Database
from displacement.ingest import ingest_github, ingest_hn
from displacement.jobs import ingest_jobs
from displacement.net import GitHubClient
from displacement.resolve import resolve_authors
from displacement.route import route_qualified
from displacement.triage_and_enrich import BackupModel, GeminiTriage, triage_and_enrich

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()
logger = logging.getLogger("displacement")


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _cell(value: object) -> str:
    text = str(value).replace("\n", " ").replace("|", "/")
    return text


def render_receipt(db: Database, run_id: str) -> str:
    metrics = db.receipt_metrics(run_id)
    threads = int(metrics["threads_scanned"])
    resolved = int(metrics["resolved_commercial"])
    qualified = int(metrics["icp_severity_ge_4"])
    verified = int(metrics["enrichment_verified"])
    actual = float(metrics["actual_spend_usd"])
    projected = float(metrics["projected_spend_usd"])
    unit = (projected / qualified) if qualified else 0.0
    resolved_pct = (100.0 * resolved / threads) if threads else 0.0
    coverage = f"{verified}/{qualified}" if qualified else "0/0"

    lines = [
        "# Performance Receipt",
        "",
        f"Run `{run_id}`",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Threads Scanned | {threads} |",
        f"| Resolved Commercial % | {resolved_pct:.1f}% |",
        f"| ICP + Severity ≥ 4 Count | {qualified} |",
        f"| Enrichment Coverage Denominator | {qualified} |",
        f"| Enrichment Coverage | {coverage} |",
        f"| Actual Spend | ${actual:.2f} |",
        f"| Projected Unit Cost at Scale | ${unit:.2f} |",
        f"| Projected Spend This Run | ${projected:.2f} |",
        f"| CRM Duplicates Prevented | {int(metrics['crm_duplicates_prevented'])} |",
        f"| Rep Fields Protected | {int(metrics['rep_fields_protected'])} |",
        "",
        "Counts are SQL aggregates over this run's `scans`, joined to `resolutions`,",
        "`triages`, `enrichments`, and `crm_syncs`. Actual spend is $0.00 while the",
        "free-tier flag is on. Projected unit cost is the paid-equivalent of enrichment",
        "calls actually armed, divided by ICP leads at severity ≥ 4.",
        "",
        "## Qualified leads",
        "",
        "| Event | Author | Domain | Category | Severity | Model | Provider | Quote | Source |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = db.qualified_for_run(run_id)
    if not rows:
        lines.append("| — | — | — | — | — | — | — | — | — |")
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _cell(row["event_id"]),
                    _cell(row["author_login"]),
                    _cell(row["domain"]),
                    _cell(row["pain_category"]),
                    _cell(row["severity"]),
                    _cell(row["model"]),
                    _cell(row["provider_used"] or "—"),
                    _cell(row["verbatim_quote"]),
                    _cell(row["source_url"]),
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def write_receipt(db: Database, run_id: str, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = render_receipt(db, run_id)
    path.write_text(text, encoding="utf-8")
    return text


async def _run(
    config_path: Path,
    *,
    dry_run: bool,
    db_path: Path,
    receipt_path: Path,
) -> None:
    _load_env_file(Path(".env"))
    config = load_config(config_path)
    targets = load_target_accounts(config, config_path)
    db = Database(db_path)
    db.init()
    run_id = uuid.uuid4().hex[:12]
    db.start_run(run_id, dry_run=dry_run, config_path=str(config_path))

    backup_key = os.environ.get("BACKUP_LLM_API_KEY")
    backup = None
    if config.backup_llm and backup_key:
        backup = BackupModel(
            api_key=backup_key,
            base_url=config.backup_llm.base_url,
            model=config.backup_llm.model,
        )
    gemini = GeminiTriage(
        api_key=os.environ.get("GEMINI_API_KEY"),
        model=config.gemini_model,
        rpm=config.gemini_rpm,
        allow_fallback=dry_run,
        backup=backup,
    )
    payloads_path = Path("out/dry_run_payloads.json")

    async with httpx.AsyncClient(timeout=30.0) as http:
        github = GitHubClient(http, os.environ.get("GITHUB_TOKEN"), db)
        await ingest_github(github, db, config, run_id)
        await ingest_hn(http, db, config, run_id)
        await ingest_jobs(http, db, config, run_id, targets)
        await resolve_authors(github, db, config, run_id, targets)
        await triage_and_enrich(
            db,
            config,
            run_id,
            gemini=gemini,
            http=http,
            apollo_key=os.environ.get("APOLLO_API_KEY"),
            hunter_key=os.environ.get("HUNTER_API_KEY"),
            dry_run=dry_run,
        )
        routed = await route_qualified(
            db,
            run_id,
            http=http,
            dry_run=dry_run,
            hubspot_token=os.environ.get("HUBSPOT_ACCESS_TOKEN"),
            slack_webhook=os.environ.get("SLACK_WEBHOOK_URL"),
            discord_webhook=os.environ.get("DISCORD_WEBHOOK_URL"),
        )
    if dry_run:
        payloads_path.parent.mkdir(parents=True, exist_ok=True)
        payloads_path.write_text(
            json.dumps(routed["payloads"], indent=2, sort_keys=True),
            encoding="utf-8",
        )
        logger.info("wrote %s", payloads_path)

    db.finish_run(run_id)
    text = write_receipt(db, run_id, receipt_path)
    db.close()
    console.print(Markdown(text))
    console.print(f"\nSaved [bold]{receipt_path}[/bold]")


@app.command()
def run(
    config: Path = typer.Option(Path("competitors.yaml"), "--config", exists=True, dir_okay=False),
    dry_run: bool = typer.Option(False, "--dry-run"),
    db: Path = typer.Option(Path("data/engine.db"), "--db"),
    receipt: Path = typer.Option(Path("out/RECEIPT.md"), "--receipt"),
) -> None:
    """Run ingest, resolve, triage, enrich, and route."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(_run(config, dry_run=dry_run, db_path=db, receipt_path=receipt))


@app.command()
def receipt(
    db: Path = typer.Option(Path("data/engine.db"), "--db"),
    out: Path = typer.Option(Path("out/RECEIPT.md"), "--out"),
) -> None:
    """Rebuild the Performance Receipt from SQLite."""
    database = Database(db)
    database.init()
    run_id = database.latest_run_id()
    if run_id is None:
        raise typer.BadParameter(f"No runs stored in {db}")
    text = write_receipt(database, run_id, out)
    database.close()
    console.print(Markdown(text))
    console.print(f"\nSaved [bold]{out}[/bold]")


if __name__ == "__main__":
    app()
