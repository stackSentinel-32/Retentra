"""Case-control estimators conditional on the supplied population prior."""
from collections.abc import Callable
import numpy as np
from scipy.stats import norm

Array = np.ndarray


def _priors(pi: float, rho: float) -> None:
    if not (0 < pi < 1 and 0 < rho < 1):
        raise ValueError("Both class priors must lie strictly between zero and one.")


def population_weights(y: Array, pi: float, rho: float) -> Array:
    """Return inverse sampling weights normalized to the development sample size."""
    _priors(pi, rho)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels.")
    return np.where(np.asarray(y) == 1, pi / rho, (1 - pi) / (1 - rho))


def adjust_to_prior(p: Array, pi: float, rho: float) -> Array:
    """Transform calibrated sample probabilities, including exact zero and one."""
    _priors(pi, rho)
    p = np.asarray(p, dtype=float)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Expected probabilities.")
    numerator = p * pi * (1 - rho)
    return numerator / (numerator + (1 - p) * (1 - pi) * rho)


def implied_rate(r_sample: Array, pi: float, rho: float) -> Array:
    """Prior-correct a sample segment rate."""
    return adjust_to_prior(r_sample, pi, rho)


def odds_ratio(table: Array) -> tuple[float, float, float]:
    """Woolf interval, rows exposed/reference, columns events/non-events.

    Add 0.5 to all four cells for a sampling zero. Empty margins are unidentified.
    """
    cells = np.asarray(table, dtype=float).reshape(2, 2)
    if (cells < 0).any() or not np.isfinite(cells).all():
        raise ValueError("Invalid contingency table.")
    if 0 in cells.sum(axis=0) or 0 in cells.sum(axis=1):
        return (np.nan,) * 3
    if (cells == 0).any():
        cells = cells + 0.5
    a, b, c, d = cells.ravel()
    estimate = a * d / (b * c)
    width = norm.ppf(.975) * np.sqrt((1 / cells).sum())
    return estimate, estimate * np.exp(-width), estimate * np.exp(width)


def population_precision(tpr: float, fpr: float, pi: float) -> float:
    """Positive predictive value at the specified population prevalence."""
    denominator = tpr * pi + fpr * (1 - pi)
    return tpr * pi / denominator if denominator else np.nan


def within_class_bootstrap(y: Array, stat_fn: Callable, n: int = 1000,
                           seed: int | None = None) -> Array:
    """Evaluate stat_fn(row_positions) after resampling within each class."""
    from telecom_poc.config import load_config
    rng = np.random.default_rng(load_config()["project"]["seed"] if seed is None else seed)
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary classes are required.")
    groups = [np.flatnonzero(y == value) for value in (0, 1)]
    return np.asarray([stat_fn(np.concatenate([rng.choice(g, len(g)) for g in groups]))
                       for _ in range(n)])
