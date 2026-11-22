"""Descriptive case-control statistics for development evidence."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint
from telecom_poc.config import load_config
from telecom_poc.sampling import implied_rate, odds_ratio


def weighted_mean(x: pd.Series, weights: np.ndarray) -> float:
    """Weighted mean on observed finite pairs."""
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x) & np.isfinite(weights)
    return np.average(x[valid], weights=np.asarray(weights)[valid]) if valid.any() else np.nan


def weighted_share(mask: pd.Series, weights: np.ndarray) -> float:
    """Weighted fraction meeting a condition."""
    return weighted_mean(mask, weights)


def weighted_lorenz(x: pd.Series, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative customer and net revenue shares, retaining signed revenue."""
    valid = x.notna().to_numpy()
    values = x.to_numpy()[valid]
    order = np.argsort(values, kind="stable")
    w = np.asarray(weights)[valid][order]
    rev = (values[order] * w).cumsum()
    return np.r_[0, w.cumsum() / w.sum()], np.r_[0, rev / rev[-1]]


def weighted_bands(x: pd.Series, weights: np.ndarray, n: int) -> pd.Series:
    """Population-weighted quantile bands with tied cut points collapsed."""
    valid = x.notna()
    ordered = np.argsort(x[valid].values, kind="stable")
    values = x[valid].values[ordered]
    w = weights[valid][ordered].cumsum()
    cuts = values[np.searchsorted(w, w[-1] * np.arange(1, n) / n)]
    return pd.cut(x, np.r_[-np.inf, np.unique(cuts[cuts < values[-1]]), np.inf])


def implied_rate_table(df: pd.DataFrame, col: str, bins: object = None,
                       pi: float | None = None, reference: str | None = None) -> pd.DataFrame:
    """Wilson sample intervals and monotone prior transforms; OR vs first observed band."""
    if pi is None:
        pi = load_config()["sampling"]["population_base_rate"]["base"]
    x = df[col] if bins is None else pd.cut(df[col], bins, include_lowest=True)
    groups = df.churn.groupby(x, observed=True, sort=True).agg(["sum", "count"])
    groups.index = groups.index.astype(str)
    if x.isna().any():
        missing = df.churn[x.isna()]
        groups.loc["(missing)"] = [missing.sum(), len(missing)]
    ref = groups.index[0] if reference is None else reference
    c, total = groups.loc[ref]
    rows = []
    for band, (a, n) in groups.iterrows():
        rate = a / n
        low, high = proportion_confint(a, n, method="wilson")
        pop, lo, hi = implied_rate([rate, low, high], pi, df.churn.mean())
        ratio = (1., np.nan, np.nan) if band == ref else odds_ratio([[a, n-a], [c, total-c]])
        rows.append((col, band, int(n), rate, low, high, pi, pop, lo, hi, pop/pi, ref, *ratio))
    return pd.DataFrame(rows, columns=["column", "band", "n", "sample_rate", "sample_lo", "sample_hi",
        "pi", "implied_rate", "implied_lo", "implied_hi", "index", "reference", "or", "or_lo", "or_hi"])


def single_signal_auc(y: pd.Series, x: pd.Series) -> tuple[float, str]:
    """Direction-free descriptive AUC; nominal fields use the strongest level indicator."""
    valid = x.notna()
    y, x = y[valid], x[valid]
    if y.nunique() < 2 or x.nunique() < 2:
        return np.nan, "constant or unavailable"
    signals = [(str(k), x.eq(k)) for k in sorted(x.unique())] if not pd.api.types.is_numeric_dtype(x) else [("value", x)]
    results = []
    for name, signal in signals:
        auc = roc_auc_score(y, signal)
        results.append((max(auc, 1 - auc), name + (" higher" if auc >= .5 else " lower")))
    return max(results)


def cliffs_delta(y: pd.Series, x: pd.Series, seed: int, n: int = 20000) -> float:
    """Signed rank-biserial effect for a seeded sample of at most n observed rows."""
    idx = np.flatnonzero(x.notna())
    if len(idx) > n:
        idx = np.random.default_rng(seed).choice(idx, n, replace=False)
    if y.iloc[idx].nunique() != 2:
        return np.nan
    return 2 * roc_auc_score(y.iloc[idx], x.iloc[idx]) - 1
