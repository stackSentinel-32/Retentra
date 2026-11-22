"""Holdout freeze and partition loader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from telecom_poc.config import load_config



def _id_list_sha256(ids: list[int]) -> str:
    """SHA-256 of a sorted, newline-separated list of integer IDs."""
    blob = "\n".join(str(i) for i in sorted(ids))
    return hashlib.sha256(blob.encode()).hexdigest()


def freeze_holdout(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stratified 20% holdout freeze.

    If the holdout file already exists the hash is verified and the
    existing split is reused (never re-split).

    Parameters
    ----------
    df:
        Full merged DataFrame (all rows).
    cfg:
        Project config dict (loaded if *None*).

    Returns
    -------
    dict
        Holdout metadata including counts, shares, and SHA-256.

    Raises
    ------
    RuntimeError
        If an existing holdout file has a mismatched hash.
    """
    if cfg is None:
        cfg = load_config()

    holdout_path = Path(cfg["split"]["holdout_file"])
    id_col = cfg["data"]["id_col"]
    target_col = cfg["target"]["column"]
    holdout_size = cfg["split"]["holdout_size"]
    seed = cfg["project"]["seed"]

    # ── If already frozen, verify and reuse ───────────────────────────────
    if holdout_path.exists():
        with holdout_path.open() as fh:
            existing = json.load(fh)
        stored_hash = existing["id_list_sha256"]
        recomputed = _id_list_sha256(existing["holdout_ids"])
        if recomputed != stored_hash:
            raise RuntimeError(
                f"Holdout hash mismatch: stored={stored_hash}, "
                f"recomputed={recomputed}. File may be corrupt."
            )
        print(f"[split] Holdout already frozen at {holdout_path}. Reusing.")
        return existing

    # ── First run: stratified split ───────────────────────────────────────
    dev_idx, test_idx = train_test_split(
        df.index,
        test_size=holdout_size,
        stratify=df[target_col],
        random_state=seed,
    )

    dev_df = df.loc[dev_idx]
    test_df = df.loc[test_idx]

    holdout_ids = sorted(test_df[id_col].tolist())
    dev_ids = sorted(dev_df[id_col].tolist())

    sha = _id_list_sha256(holdout_ids)

    dev_churn_share = round(float(dev_df[target_col].mean()), 6)
    test_churn_share = round(float(test_df[target_col].mean()), 6)

    metadata: dict[str, Any] = {
        "holdout_ids": holdout_ids,
        "dev_count": len(dev_ids),
        "test_count": len(holdout_ids),
        "dev_churn_share": dev_churn_share,
        "test_churn_share": test_churn_share,
        "id_list_sha256": sha,
    }

    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    with holdout_path.open("w") as fh:
        json.dump(metadata, fh, indent=2)

    print(
        f"[split] Holdout frozen: {len(holdout_ids)} test rows "
        f"({len(holdout_ids)/(len(holdout_ids)+len(dev_ids)):.4%}), "
        f"SHA-256={sha}"
    )
    return metadata


def load_partition(
    name: str,
    cfg: dict[str, Any] | None = None,
    allow_test: bool = False,
) -> pd.DataFrame:
    """Load the dev or test partition of merged.parquet.

    Parameters
    ----------
    name:
        ``"dev"`` or ``"test"``.
    cfg:
        Project config dict (loaded if *None*).
    allow_test:
        Must be *True* to load the test partition. When *True*, the
        function also checks that models/policy.json exists and its
        SHA-256 matches the APPROVED_POLICY_SHA256 line in
        reports/decisions.md.

    Returns
    -------
    pd.DataFrame
        Rows for the requested partition.

    Raises
    ------
    ValueError
        If *name* is not ``"dev"`` or ``"test"``.
    PermissionError
        If ``name == "test"`` and the policy approval gate is not met.
    """
    if name not in ("dev", "test"):
        raise ValueError(f"Partition name must be 'dev' or 'test', got '{name}'.")

    if cfg is None:
        cfg = load_config()

    if name == "test":
        if not allow_test:
            raise PermissionError(
                "Test partition is locked. Pass allow_test=True and ensure "
                "models/policy.json is approved in reports/decisions.md."
            )
        _verify_policy_approval(cfg)

    holdout_path = Path(cfg["split"]["holdout_file"])
    if not holdout_path.exists():
        raise FileNotFoundError(
            f"Holdout file not found: {holdout_path}. Run freeze_holdout() first."
        )
    with holdout_path.open() as fh:
        metadata = json.load(fh)

    # Verify holdout file integrity
    recomputed = _id_list_sha256(metadata["holdout_ids"])
    if recomputed != metadata["id_list_sha256"]:
        raise RuntimeError("Holdout file hash mismatch — file may be corrupt.")

    processed_dir = Path(cfg["paths"]["processed_dir"])
    merged_path = processed_dir / "merged.parquet"
    id_col = cfg["data"]["id_col"]
    ids = metadata["holdout_ids"]
    operator = "not in" if name == "dev" else "in"
    frame = pd.read_parquet(
        merged_path, engine="pyarrow", filters=[(id_col, operator, ids)]
    )
    expected = metadata[f"{name}_count"]
    if len(frame) != expected or not frame[id_col].is_unique or frame[id_col].isna().any():
        raise RuntimeError("Partition membership or cardinality disagrees with the frozen split.")
    if not frame[id_col].isin(ids).eq(name == "test").all():
        raise RuntimeError("Partition contains an ID outside the requested membership.")
    return frame.reset_index(drop=True)


def _verify_policy_approval(cfg: dict[str, Any]) -> None:
    """Verify that models/policy.json is approved in reports/decisions.md.

    Raises
    ------
    PermissionError
        If policy.json is missing, or no APPROVED_POLICY_SHA256 line is
        found, or the hashes do not match.
    """
    import hashlib

    policy_path = Path(cfg["policy"]["file"])
    if not policy_path.exists():
        raise PermissionError(
            "Test partition locked: models/policy.json does not exist."
        )

    policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()

    decisions_path = Path("reports") / "decisions.md"
    if not decisions_path.exists():
        raise PermissionError(
            "Test partition locked: reports/decisions.md not found."
        )

    approved_hash: str | None = None
    for line in decisions_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("APPROVED_POLICY_SHA256:"):
            approved_hash = line.split(":", 1)[1].strip()
            break

    if approved_hash is None:
        raise PermissionError(
            "Test partition locked: no APPROVED_POLICY_SHA256 line in "
            "reports/decisions.md."
        )

    if policy_sha != approved_hash:
        raise PermissionError(
            f"Test partition locked: policy hash mismatch. "
            f"policy.json SHA-256={policy_sha}, approved={approved_hash}."
        )
