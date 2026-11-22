"""Tests for split.py."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from telecom_poc.split import freeze_holdout, load_partition, _id_list_sha256


def _toy_df(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    import numpy as np
    rng = numpy_rng(seed)
    ids = list(range(n))
    churn = rng.integers(0, 2, size=n).tolist()
    return pd.DataFrame({"Customer_ID": ids, "churn": churn, "feature": rng.random(n)})


def numpy_rng(seed: int):
    import numpy as np
    return np.random.default_rng(seed)


def _toy_cfg(tmp_path: Path) -> dict:
    return {
        "project": {"seed": 42},
        "paths": {"processed_dir": str(tmp_path)},
        "data": {"id_col": "Customer_ID"},
        "target": {"column": "churn"},
        "split": {
            "holdout_size": 0.20,
            "holdout_file": str(tmp_path / "holdout_ids.json"),
        },
        "policy": {"file": str(tmp_path / "policy.json")},
    }


def test_holdout_is_20_pct(tmp_path):
    df = _toy_df(1000)
    cfg = _toy_cfg(tmp_path)
    meta = freeze_holdout(df, cfg)
    pct = meta["test_count"] / (meta["dev_count"] + meta["test_count"])
    assert abs(pct - 0.20) < 0.001, f"Holdout fraction {pct:.4f} not within 0.1pp of 20%"


def test_churn_share_per_partition_within_half_pp(tmp_path):
    df = _toy_df(1000)
    cfg = _toy_cfg(tmp_path)
    meta = freeze_holdout(df, cfg)
    overall = df["churn"].mean()
    assert abs(meta["dev_churn_share"] - overall) < 0.005, (
        f"Dev churn share {meta['dev_churn_share']:.4f} deviates >0.5pp from {overall:.4f}"
    )
    assert abs(meta["test_churn_share"] - overall) < 0.005, (
        f"Test churn share {meta['test_churn_share']:.4f} deviates >0.5pp from {overall:.4f}"
    )


def test_rerun_reproduces_identical_hash(tmp_path):
    df = _toy_df(1000)
    cfg = _toy_cfg(tmp_path)
    meta1 = freeze_holdout(df, cfg)
    meta2 = freeze_holdout(df, cfg)  # second call should reuse
    assert meta1["id_list_sha256"] == meta2["id_list_sha256"]


def test_load_partition_test_raises_without_approved_policy(tmp_path, monkeypatch):
    """load_partition('test') must raise PermissionError without an approved policy."""
    df = _toy_df(1000)
    cfg = _toy_cfg(tmp_path)
    # Freeze holdout
    freeze_holdout(df, cfg)
    # Save merged.parquet
    df.to_parquet(tmp_path / "merged.parquet", index=False)

    # Patch load_config to return our cfg
    import telecom_poc.split as split_mod
    monkeypatch.setattr(split_mod, "load_config", lambda: cfg)
    import telecom_poc.io as io_mod
    monkeypatch.setattr(io_mod, "load_config", lambda: cfg)

    with pytest.raises(PermissionError):
        load_partition("test", cfg=cfg, allow_test=False)


def test_load_partition_test_raises_even_with_allow_test_no_policy(tmp_path, monkeypatch):
    df = _toy_df(1000)
    cfg = _toy_cfg(tmp_path)
    freeze_holdout(df, cfg)
    df.to_parquet(tmp_path / "merged.parquet", index=False)

    import telecom_poc.split as split_mod
    monkeypatch.setattr(split_mod, "load_config", lambda: cfg)

    # allow_test=True but no policy.json and no decisions.md
    with pytest.raises(PermissionError):
        load_partition("test", cfg=cfg, allow_test=True)


def test_load_partition_dev_returns_80pct(tmp_path, monkeypatch):
    df = _toy_df(1000)
    cfg = _toy_cfg(tmp_path)
    freeze_holdout(df, cfg)
    df.to_parquet(tmp_path / "merged.parquet", index=False)

    import telecom_poc.split as split_mod
    import telecom_poc.io as io_mod
    monkeypatch.setattr(split_mod, "load_config", lambda: cfg)
    monkeypatch.setattr(io_mod, "load_config", lambda: cfg)

    dev = load_partition("dev", cfg=cfg)
    assert abs(len(dev) / 1000 - 0.80) < 0.001
