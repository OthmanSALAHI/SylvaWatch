"""Shared helpers: project paths, configuration, credentials, disk-space checks."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

#: Project root = parent of the ``agents`` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def get_logger(name: str) -> logging.Logger:
    """Return a logger with a simple console format (configured once)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    return logging.getLogger(name)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` and return it as a dict."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(rel: str | Path) -> Path:
    """Resolve a path from the config (relative to the project root)."""
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_env() -> None:
    """Load variables from ``.env`` at the project root (if the file exists)."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)


def require_env(*names: str) -> dict[str, str]:
    """Return the requested environment variables or raise a clear error."""
    load_env()
    values = {n: os.environ.get(n, "").strip() for n in names}
    missing = [n for n, v in values.items() if not v or v.startswith("your-")]
    if missing:
        raise RuntimeError(
            f"Missing credentials in .env: {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in (see README)."
        )
    return values


def free_space_gb(path: str | Path) -> float:
    """Free disk space (GB) on the drive that holds ``path``."""
    return shutil.disk_usage(Path(path).anchor or path).free / 1e9


def folder_size_gb(path: str | Path) -> float:
    """Total size (GB) of all files under ``path``."""
    p = Path(path)
    if not p.exists():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9
