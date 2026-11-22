"""Build the read-only M1 handoff notebook."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
SETUP = """from pathlib import Path
import os
import sys
if Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, str(Path("src").resolve()))"""
cells = [
    nb.v4.new_markdown_cell("# 01 · Frozen split and data audit\nM1 established the one-to-one merge and stratified holdout. The original key, coverage and dtype results are archived in the verified artifacts below."),
    nb.v4.new_code_cell(SETUP),
    nb.v4.new_code_cell("from telecom_poc.m1_verify import verify_frozen\nverify_frozen()"),
    nb.v4.new_code_cell('from telecom_poc.split import load_partition\nload_partition("dev").shape'),
]
cells.extend([
    nb.v4.new_markdown_cell("## Part 2 ? Target-free audit of all rows"),
    nb.v4.new_code_cell("from IPython.display import Markdown, display\nfrom telecom_poc.audit import run_audit\ndisplay(Markdown(run_audit()))"),
])
KERNEL = {"kernelspec": {"name": "retentra311", "display_name": "Retentra (Python 3.11)", "language": "python"}}
if __name__ == "__main__":
    nb.write(nb.v4.new_notebook(cells=cells, metadata=KERNEL), ROOT / "notebooks/01_audit_split.ipynb")
