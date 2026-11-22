"""Raw data loading, merging, and parquet helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from telecom_poc.config import load_config


def load_raw(
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Client.csv and Record.csv as DataFrames.

    Parameters
    ----------
    cfg:
        Project config dict (loaded if *None*).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (client_df, record_df) — raw, unmodified.

    Raises
    ------
    FileNotFoundError
        If either CSV is missing.
    ValueError
        If Customer_ID has duplicates in either file.
    """
    if cfg is None:
        cfg = load_config()

    raw_dir = Path(cfg["paths"]["raw_dir"])
    id_col = cfg["data"]["id_col"]

    client_path = raw_dir / cfg["paths"]["client_file"]
    record_path = raw_dir / cfg["paths"]["record_file"]

    for p in (client_path, record_path):
        if not p.exists():
            raise FileNotFoundError(f"Raw data file not found: {p}")

    client = pd.read_csv(client_path, low_memory=False)
    record = pd.read_csv(record_path, low_memory=False)

    for name, df in (("Client", client), ("Record", record)):
        dups = df[id_col].duplicated()
        if dups.any():
            raise ValueError(
                f"{name}.csv has {dups.sum()} duplicate {id_col} values."
            )

    return client, record


def merge_tables(
    client: pd.DataFrame,
    record: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Merge client and record on Customer_ID with 1:1 validation.

    Parameters
    ----------
    client:
        Client DataFrame.
    record:
        Record DataFrame.
    cfg:
        Project config dict (loaded if *None*).

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with all columns from both tables.

    Raises
    ------
    ValueError
        If the two tables share non-key column names, or if the merge
        is not 1:1.
    """
    if cfg is None:
        cfg = load_config()

    id_col = cfg["data"]["id_col"]

    client_cols = set(client.columns) - {id_col}
    record_cols = set(record.columns) - {id_col}
    overlap = client_cols & record_cols
    if overlap:
        raise ValueError(
            f"Overlapping non-key columns between Client and Record: {sorted(overlap)}"
        )

    merged = pd.merge(
        client,
        record,
        on=id_col,
        how="inner",
        validate="one_to_one",
    )
    return merged


def save_parquet(
    df: pd.DataFrame,
    path: Path | str,
    overwrite: bool = False,
) -> Path:
    """Save a DataFrame to parquet.

    Parameters
    ----------
    df:
        DataFrame to save.
    path:
        Output path.
    overwrite:
        If *False* raises if the file already exists.

    Returns
    -------
    Path
        Resolved absolute path.
    """
    out = Path(path)
    if out.exists() and not overwrite:
        raise FileExistsError(
            f"Parquet file already exists: {out}. Pass overwrite=True to replace."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False, engine="pyarrow")
    return out.resolve()


def load_parquet(path: Path | str) -> pd.DataFrame:
    """Load a parquet file.

    Parameters
    ----------
    path:
        Path to the parquet file.

    Returns
    -------
    pd.DataFrame
    """
    return pd.read_parquet(Path(path), engine="pyarrow")
