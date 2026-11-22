"""Publish reproducible outputs once and verify subsequent executions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from matplotlib.figure import Figure
from telecom_poc.config import load_config
from telecom_poc import viz


def publish(path: Path, content: bytes) -> Path:
    """Reuse identical evidence and refuse to overwrite different evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = path.open("xb")
    except FileExistsError:
        if path.read_bytes() != content:
            raise FileExistsError(f"Existing evidence differs: {path}")
    else:
        with stream:
            stream.write(content)
    return path


def table(name: str, frame: pd.DataFrame, alias: str | None = None) -> Path:
    """Write through viz.save_table, optionally publishing a required audit alias."""
    cfg = load_config()
    dest = Path(cfg["paths"]["tables_dir"])
    with TemporaryDirectory() as tmp:
        cfg["paths"]["tables_dir"] = tmp
        data = viz.save_table(name, frame, cfg, float_format="%.10g").read_bytes()
    if alias:
        publish(Path(alias), data)
    return publish(dest / f"{name}.csv", data)


def figure(name: str, fig: Figure) -> Path:
    """Render through viz.save_fig and verify any existing figure."""
    cfg = load_config()
    dest = Path(cfg["paths"]["figures_dir"])
    with TemporaryDirectory() as tmp:
        cfg["paths"]["figures_dir"] = tmp
        data = viz.save_fig(name, fig, cfg).read_bytes()
    return publish(dest / f"{name}.png", data)


def markdown(frame: pd.DataFrame) -> str:
    """Render a Markdown table using only project dependencies."""
    def render(row: list) -> str:
        return "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
    return "\n".join([render(frame.columns), render(["---"] * len(frame.columns)),
                      *(render(row) for row in frame.itertuples(index=False, name=None))])
