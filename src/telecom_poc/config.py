"""Configuration loader and utilities for the Retentra PoC."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "project.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load project.yaml and return as a dict.

    Parameters
    ----------
    path:
        Override the default config path (used in tests).

    Returns
    -------
    dict
        Parsed YAML content.
    """
    resolved = Path(path) if path is not None else _CONFIG_PATH
    with resolved.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Return a SHA-256 hex digest of the canonicalised config dict.

    Parameters
    ----------
    cfg:
        Config dictionary as returned by :func:`load_config`.

    Returns
    -------
    str
        64-character hex string.
    """
    canonical = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()
