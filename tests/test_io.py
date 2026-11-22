"""Tests for io.py."""
from __future__ import annotations

import pandas as pd
import pytest

from telecom_poc.io import merge_tables, load_raw


def _make_client(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer_ID": range(n),
            "col_a": range(n),
            "col_b": ["x"] * n,
        }
    )


def _make_record(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer_ID": range(n),
            "col_c": [1.0] * n,
            "col_d": [2] * n,
        }
    )


def test_merge_1to1_keeps_rows():
    client = _make_client(5)
    record = _make_record(5)
    cfg = {"data": {"id_col": "Customer_ID"}}
    merged = merge_tables(client, record, cfg=cfg)
    assert len(merged) == 5
    assert set(merged.columns) == {"Customer_ID", "col_a", "col_b", "col_c", "col_d"}


def test_merge_raises_on_overlapping_non_key_columns():
    client = pd.DataFrame({"Customer_ID": [1, 2], "shared_col": [1, 2]})
    record = pd.DataFrame({"Customer_ID": [1, 2], "shared_col": [3, 4]})
    cfg = {"data": {"id_col": "Customer_ID"}}
    with pytest.raises(ValueError, match="Overlapping"):
        merge_tables(client, record, cfg=cfg)


def test_load_raw_raises_on_duplicate_ids(tmp_path, monkeypatch):
    # Create dummy CSVs with duplicate IDs
    client_csv = tmp_path / "Client.csv"
    record_csv = tmp_path / "Record.csv"
    pd.DataFrame({"Customer_ID": [1, 1, 2], "col_a": [0, 0, 0]}).to_csv(
        client_csv, index=False
    )
    pd.DataFrame({"Customer_ID": [1, 2], "col_c": [0, 0]}).to_csv(
        record_csv, index=False
    )
    cfg = {
        "paths": {
            "raw_dir": str(tmp_path),
            "client_file": "Client.csv",
            "record_file": "Record.csv",
        },
        "data": {"id_col": "Customer_ID"},
    }
    with pytest.raises(ValueError, match="duplicate"):
        load_raw(cfg=cfg)


def test_merge_validates_one_to_one():
    """Non-unique keys on record side should raise MergeError."""
    client = pd.DataFrame({"Customer_ID": [1, 2], "a": [1, 2]})
    record = pd.DataFrame({"Customer_ID": [1, 1], "b": [3, 4]})  # dup in record
    cfg = {"data": {"id_col": "Customer_ID"}}
    with pytest.raises(Exception):
        merge_tables(client, record, cfg=cfg)
