"""Data integrity checks and provenance facts."""
from __future__ import annotations

from typing import Any

import pandas as pd


def check_keys(
    client: pd.DataFrame,
    record: pd.DataFrame,
    id_col: str = "Customer_ID",
) -> dict[str, Any]:
    """Check key integrity: duplicates and coverage.

    Parameters
    ----------
    client, record:
        Raw DataFrames.
    id_col:
        Join key column name.

    Returns
    -------
    dict
        Keys: client_rows, record_rows, client_dups, record_dups,
        client_only_ids, record_only_ids, common_ids.
    """
    client_ids = set(client[id_col])
    record_ids = set(record[id_col])

    result: dict[str, Any] = {
        "client_rows": int(len(client)),
        "record_rows": int(len(record)),
        "client_dups": int(client[id_col].duplicated().sum()),
        "record_dups": int(record[id_col].duplicated().sum()),
        "client_only_ids": len(client_ids - record_ids),
        "record_only_ids": len(record_ids - client_ids),
        "common_ids": len(client_ids & record_ids),
    }
    return result


def compare_coverage(
    client: pd.DataFrame,
    record: pd.DataFrame,
    id_col: str = "Customer_ID",
) -> dict[str, int]:
    """Compare ID coverage between the two files.

    Parameters
    ----------
    client, record:
        Raw DataFrames.
    id_col:
        Join key column name.

    Returns
    -------
    dict
        Keys: client_only, record_only, common.
    """
    cids = set(client[id_col])
    rids = set(record[id_col])
    return {
        "client_only": len(cids - rids),
        "record_only": len(rids - cids),
        "common": len(cids & rids),
    }


def dtype_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with dtype, null count, and null share for each column.

    Parameters
    ----------
    df:
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: column, dtype, null_count, null_share.
    """
    rows = []
    n = len(df)
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "null_count": null_count,
                "null_share": round(null_count / n, 6) if n > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def provenance_facts(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute provenance facts on the merged DataFrame.

    Facts computed (never touches holdout split):
      - Total rows and columns
      - Churn counts and share (whole dataset)
      - months min, median, max
      - Share of customers with months < 6
      - Customer_ID min and max
      - Unique area values

    Parameters
    ----------
    df:
        Merged DataFrame (all rows, pre-split).
    cfg:
        Project config (unused — kept for signature consistency).

    Returns
    -------
    dict
        Provenance fact dictionary.
    """
    facts: dict[str, Any] = {}

    facts["total_rows"] = int(len(df))
    facts["total_cols"] = int(df.shape[1])

    # Churn facts
    churn_counts = df["churn"].value_counts().to_dict()
    n_churn = int(df["churn"].sum())
    facts["churn_count_1"] = n_churn
    facts["churn_count_0"] = int(len(df) - n_churn)
    facts["churn_share"] = round(float(n_churn / len(df)), 6)

    # months facts
    facts["months_min"] = int(df["months"].min())
    facts["months_median"] = float(df["months"].median())
    facts["months_max"] = int(df["months"].max())
    facts["share_months_lt_6"] = round(float((df["months"] < 6).mean()), 6)

    # ID range
    facts["customer_id_min"] = int(df["Customer_ID"].min())
    facts["customer_id_max"] = int(df["Customer_ID"].max())

    # Area values
    facts["area_unique_values"] = sorted(df["area"].dropna().unique().tolist())

    return facts
