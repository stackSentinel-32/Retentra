"""Visualisation helpers: style, save_fig, save_table."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from telecom_poc.config import load_config

matplotlib.use("Agg")

_FIG_RE = re.compile(r"^fig_s?\d{2}_[a-z0-9_]+$")
_TBL_RE = re.compile(r"^tbl_\d{2}_[a-z0-9_]+$")


def set_style() -> None:
    """Apply a consistent, publication-ready matplotlib style."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "figure.figsize": (8, 5),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
        }
    )


def _figures_dir(cfg: dict[str, Any] | None = None) -> Path:
    if cfg is None:
        cfg = load_config()
    return Path(cfg["paths"]["figures_dir"])


def _tables_dir(cfg: dict[str, Any] | None = None) -> Path:
    if cfg is None:
        cfg = load_config()
    return Path(cfg["paths"]["tables_dir"])


def save_fig(
    name: str,
    fig: "plt.Figure | None" = None,
    cfg: dict[str, Any] | None = None,
    overwrite: bool = False,
    **savefig_kwargs: Any,
) -> Path:
    """Save a matplotlib figure to the figures directory.

    Parameters
    ----------
    name:
        Must match ``^fig_s?\\d{2}_[a-z0-9_]+$``.
    fig:
        Figure to save; uses ``plt.gcf()`` if *None*.
    cfg:
        Project config dict (loaded if *None*).
    overwrite:
        If *False* (default) raises if the file already exists.
    **savefig_kwargs:
        Forwarded to ``fig.savefig()``.

    Returns
    -------
    Path
        Absolute path of the saved file.

    Raises
    ------
    ValueError
        If *name* does not match the naming convention.
    FileExistsError
        If the output file already exists and *overwrite* is *False*.
    """
    if not _FIG_RE.match(name):
        raise ValueError(
            f"Figure name '{name}' must match ^fig_s?\\d{{2}}_[a-z0-9_]+$"
        )
    out_dir = _figures_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.png"
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Figure already exists: {out_path}. Pass overwrite=True to replace."
        )
    if fig is None:
        fig = plt.gcf()
    kwargs = {"bbox_inches": "tight", "dpi": 150}
    kwargs.update(savefig_kwargs)
    fig.savefig(out_path, **kwargs)
    plt.close(fig)
    return out_path.resolve()


def save_table(
    name: str,
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    overwrite: bool = False,
    **to_csv_kwargs: Any,
) -> Path:
    """Save a DataFrame as CSV to the tables directory.

    Parameters
    ----------
    name:
        Must match ``^tbl_\\d{2}_[a-z0-9_]+$``.
    df:
        DataFrame to save.
    cfg:
        Project config dict (loaded if *None*).
    overwrite:
        If *False* (default) raises if the file already exists.
    **to_csv_kwargs:
        Forwarded to ``df.to_csv()``.

    Returns
    -------
    Path
        Absolute path of the saved file.

    Raises
    ------
    ValueError
        If *name* does not match the naming convention.
    FileExistsError
        If the output file already exists and *overwrite* is *False*.
    """
    if not _TBL_RE.match(name):
        raise ValueError(
            f"Table name '{name}' must match ^tbl_\\d{{2}}_[a-z0-9_]+$"
        )
    out_dir = _tables_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.csv"
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Table already exists: {out_path}. Pass overwrite=True to replace."
        )
    kwargs = {"index": False}
    kwargs.update(to_csv_kwargs)
    df.to_csv(out_path, **kwargs)
    return out_path.resolve()
