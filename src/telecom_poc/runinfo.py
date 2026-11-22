"""Run header: timestamp, versions, hashes."""
from __future__ import annotations

import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from telecom_poc.config import load_config, config_hash

_PACKAGES = [
    "pandas",
    "numpy",
    "pyarrow",
    "sklearn",
    "xgboost",
    "statsmodels",
    "scipy",
    "shap",
    "matplotlib",
    "yaml",
    "joblib",
]


def _pkg_version(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return "not installed"


def _holdout_hash(cfg: dict[str, Any] | None = None) -> str | None:
    """Return the SHA-256 of the holdout ID list, or None if not yet frozen."""
    if cfg is None:
        cfg = load_config()
    hf = Path(cfg["split"]["holdout_file"])
    if not hf.exists():
        return None
    with hf.open() as fh:
        data = json.load(fh)
    return data.get("id_list_sha256")


def _policy_hash(cfg: dict[str, Any] | None = None) -> str | None:
    """Return the SHA-256 of models/policy.json, or None if not present."""
    if cfg is None:
        cfg = load_config()
    pf = Path(cfg["policy"]["file"])
    if not pf.exists():
        return None
    raw = pf.read_bytes()
    return hashlib.sha256(raw).hexdigest()


def run_header(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Print and return a run-header dict.

    Parameters
    ----------
    cfg:
        Project config dict (loaded if *None*).

    Returns
    -------
    dict
        Keys: timestamp_utc, config_hash, holdout_hash, policy_hash, versions.
    """
    if cfg is None:
        cfg = load_config()

    header: dict[str, Any] = {
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "config_hash": config_hash(cfg),
        "holdout_hash": _holdout_hash(cfg),
        "policy_hash": _policy_hash(cfg),
        "versions": {pkg: _pkg_version(pkg) for pkg in _PACKAGES},
    }
    print("=" * 60)
    print("RUN HEADER")
    print(f"  Timestamp (UTC) : {header['timestamp_utc']}")
    print(f"  Config SHA-256  : {header['config_hash']}")
    print(f"  Holdout SHA-256 : {header['holdout_hash']}")
    print(f"  Policy SHA-256  : {header['policy_hash']}")
    print("  Package versions:")
    for pkg, ver in header["versions"].items():
        print(f"    {pkg:<15} {ver}")
    print("=" * 60)
    return header
