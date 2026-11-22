"""Target-free development and all-row audit primitives."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse.csgraph import connected_components
from telecom_poc.config import load_config
from telecom_poc.m2_outputs import table, publish, markdown


def missing_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Observed missingness for every non-outcome column."""
    x = df.drop(columns="churn", errors="ignore")
    return pd.DataFrame({"column": x.columns, "missing_n": x.isna().sum().values,
                         "sample_missing_share": x.isna().mean().values})


def co_missing_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Pairs of nonempty missing masks with Jaccard agreement >= 0.95."""
    masks = df.drop(columns="churn", errors="ignore").isna()
    masks = masks.loc[:, masks.any()]
    counts = masks.sum()
    rows = []
    for i, a in enumerate(masks):
        for b in masks.columns[i + 1:]:
            common = (masks[a] & masks[b]).sum()
            similarity = common / (counts[a] + counts[b] - common)
            if similarity >= .95:
                rows.append((a, b, similarity))
    return pd.DataFrame(rows, columns=["a", "b", "jaccard"])


def category_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Observed level counts; possible sentinel literals retain their raw meanings."""
    rows = []
    for col, values in df.select_dtypes(exclude="number").items():
        for value, count in values.value_counts(dropna=False).items():
            rows.append((col, value, count, str(value).strip().upper() in {"U", "", "UNK", "UNKNOWN", "?"}))
    return pd.DataFrame(rows, columns=["column", "value", "n", "possible_sentinel"])


def invalid_value_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Count review candidates; a signed change or account credit can be valid."""
    rows = []
    for c in ["rev_Mean", "totmrc_Mean", "ovrrev_Mean", "mou_Mean", "eqpdays",
              "attempt_Mean", "drop_blk_Mean", "change_rev", "change_mou"]:
        if c in df:
            x = df[c]
            rows.append((c, x.min(), x.max(), x.lt(0).sum(), x.eq(0).sum(),
                         "signed change" if c.startswith("change") else "review negatives"))
    return pd.DataFrame(rows, columns=["column", "min", "max", "negative_n", "zero_n", "interpretation"])


def outlier_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Observed Tukey outer-fence counts for nonconstant numeric features."""
    rows = []
    for c, x in df.drop(columns=["churn", "Customer_ID"], errors="ignore").select_dtypes("number").items():
        lo, hi = x.quantile([.25, .75])
        width = hi - lo
        extreme = ((x < lo - 3 * width) | (x > hi + 3 * width)).sum() if width > 0 else np.nan
        rows.append((c, x.min(), lo, hi, x.max(), extreme))
    return pd.DataFrame(rows, columns=["column", "min", "q25", "q75", "max", "outside_3iqr_n"])


def redundancy_clusters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise-complete Spearman matrix and connected components at |r| >= .95."""
    corr = df.drop(columns=["Customer_ID", "churn", "ethnic"], errors="ignore").select_dtypes("number").corr(method="spearman")
    _, labels = connected_components(corr.abs().ge(.95).to_numpy(), directed=False)
    return corr, pd.DataFrame({"column": corr.columns, "component": labels})


def exact_identities(df: pd.DataFrame) -> pd.DataFrame:
    """Compare complete additive components at storage precision and a 1e-6 tolerance."""
    groups = {"drop_blk_Mean": ["drop_vce", "drop_dat", "blck_vce", "blck_dat"],
              "attempt_Mean": ["plcd_vce", "plcd_dat"], "complete_Mean": ["comp_vce", "comp_dat"]}
    rows = []
    for total, parts in groups.items():
        cols = [p + "_Mean" for p in parts]
        x = df[[total, *cols]].dropna()
        diff = (x[total] - x[cols].sum(axis=1)).abs()
        rows.append((total, " + ".join(cols), len(x), diff.eq(0).sum(), diff.gt(1e-6).sum(), diff.max()))
    return pd.DataFrame(rows, columns=["total", "parts", "complete_n", "exact_n", "beyond_tolerance_n", "max_abs_difference"])


def build_dictionary(schema: list[str]) -> pd.DataFrame:
    """Inventory source headers; absent overview descriptions are explicitly unknown."""
    raw = Path(load_config()["paths"]["raw_dir"])
    client = pd.read_csv(raw / "Client.csv", nrows=0).columns
    record = pd.read_csv(raw / "Record.csv", nrows=0).columns
    return pd.DataFrame({"column": schema, "source": [" + ".join(f for f, cols in
                        [("Client.csv", client), ("Record.csv", record)] if c in cols) for c in schema],
                         "description": "unknown"})


def time_semantics_table(schema: list[str]) -> pd.DataFrame:
    """Distinguish recorded assumptions from verified time windows."""
    return pd.DataFrame({"column": schema, "timing": [
        "Assumed post-snapshot (31-60 days, A5)" if c == "churn" else
        "Assumed pre-snapshot (A5); window unknown" if c.endswith("_Mean") else "unknown"
        for c in schema], "verified": False})


RULES = {"C1": "Keep missingness indicators for review; validate shared collection blocks before imputation.",
         "C2": "Keep U and blank codes distinct until their definitions are available.",
         "C3": "Review negative levels against billing and device records; preserve signed changes.",
         "C4": "Mark derived ratios undefined for zero or missing denominators.",
         "C5": "Review extreme values and correlated totals on development data before pruning.",
         "C6": "Require source timing confirmation before operational use of change or aggregate fields."}


def run_audit() -> str:
    """Read only non-target parquet columns; publish the all-row audit."""
    path = Path(load_config()["paths"]["processed_dir"]) / "merged.parquet"
    schema = pq.read_schema(path).names
    df = pd.read_parquet(path, columns=[c for c in schema if c != "churn"])
    inventory = build_dictionary(schema)
    identities = exact_identities(df)
    missing = missing_profile(df)
    blocks = co_missing_blocks(df)
    corr, clusters = redundancy_clusters(df)
    frames = [("dictionary", inventory), ("missing", missing), ("comissing", blocks),
              ("categories", category_profile(df)), ("ranges", invalid_value_rules(df)),
              ("outliers", outlier_profile(df)), ("clusters", clusters), ("identities", identities),
              ("time_semantics", time_semantics_table(schema)), ("correlations", corr.rename_axis("column").reset_index())]
    for i, (name, data) in enumerate(frames, 2):
        table(f"tbl_{i:02}_{name}", data)  # M2 snapshot; the live dictionary now uses the overview.
    report = (f"# Data audit\n\nObserved sample, all {len(df):,} rows. Outcome values excluded at read. "
              f"{missing.missing_n.gt(0).sum()} fields have missing entries and {len(blocks)} pairs meet the assumed Jaccard threshold of 0.95. "
              "All counts and distributions below and in tables 02–11 are Observed sample quantities.\n\n"
              + markdown(identities) + "\n\n## Proposed cleaning rules\n\n"
              + "\n".join(f"- {k}. {v}" for k,v in RULES.items())
              + "\n\n## Open questions\n\nThe dataset overview is missing. Descriptions for every field listed in "
              "[the full inventory](data_dictionary.csv) are unknown. Confirm source windows, currency, sentinel meanings, "
              "and whether churn is the sole post-snapshot outcome. No records were changed.\n")
    publish(Path("reports/audit/audit_report.md"), report.encode())
    return report
