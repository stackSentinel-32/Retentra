"""Execute the final notebook with the Python environment that launched this script."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("executed.ipynb"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source, = (root / "notebooks/final").glob("*.ipynb")
    notebook = nbformat.read(source, as_version=4)
    start = perf_counter()
    with TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "kernels/retentra_release"
        kernel.mkdir(parents=True)
        spec = dict(argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    display_name="Retentra release", language="python")
        (kernel / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        os.environ["JUPYTER_PATH"] = tmp
        os.environ["IPYTHONDIR"] = str(Path(tmp) / "ipython")
        os.environ["MPLCONFIGDIR"] = str(Path(tmp) / "matplotlib")
        os.environ["JUPYTER_CONFIG_DIR"] = str(Path(tmp) / "jupyter")
        NotebookClient(notebook, timeout=900, kernel_name="retentra_release",
                       resources={"metadata": {"path": str(root)}}).execute()
    nbformat.write(notebook, args.output)
    codes = [c for c in notebook.cells if c.cell_type == "code"]
    warnings = [o.text for c in codes for o in c.outputs if o.output_type == "stream" and o.name == "stderr"]
    images = sum("image/png" in o.get("data", {}) for c in codes for o in c.outputs)
    print(json.dumps(dict(python=sys.version.split()[0], seconds=round(perf_counter()-start,2),
                          cells=len(notebook.cells), code_cells=len(codes), figures=images,
                          stderr=warnings, output=args.output.name), indent=2))


if __name__ == "__main__":
    main()
