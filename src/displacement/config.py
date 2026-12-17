from __future__ import annotations

from pathlib import Path

import yaml

from displacement.models import EngineConfig

DEFAULT_MEGA_ORGS = [
    "github",
    "kubernetes",
    "cncf",
    "apache",
    "nodejs",
    "python",
    "rust-lang",
    "golang",
    "tensorflow",
    "docker",
    "linuxfoundation",
    "w3c",
    "mozilla",
    "opensource",
    "hacktoberfest",
    "firstcontributions",
    "all-contributors",
    "github-community",
]


def load_config(path: Path) -> EngineConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not raw.get("mega_orgs"):
        raw["mega_orgs"] = list(DEFAULT_MEGA_ORGS)
    return EngineConfig.model_validate(raw)


def load_target_accounts(config: EngineConfig, config_path: Path) -> set[str] | None:
    """Return None when no account list is configured (commercial-domain filter only)."""
    if not config.target_accounts_csv:
        return None
    csv_path = Path(config.target_accounts_csv)
    if not csv_path.is_absolute():
        csv_path = config_path.parent / csv_path
    if not csv_path.exists():
        raise FileNotFoundError(f"target_accounts_csv not found: {csv_path}")
    domains: set[str] = set()
    for index, line in enumerate(csv_path.read_text(encoding="utf-8").splitlines()):
        cell = line.split(",")[0].strip().lower()
        if not cell or cell.startswith("#"):
            continue
        if index == 0 and cell in {"domain", "domains"}:
            continue
        domains.add(cell.removeprefix("www."))
    return domains
