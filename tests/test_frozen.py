"""Regression tests for the real, read-only handoff."""
import json
from pathlib import Path
import nbformat
import pytest
from nbconvert.preprocessors import ExecutePreprocessor
from telecom_poc.m1_verify import FROZEN, verify_frozen
from telecom_poc.split import load_partition, _id_list_sha256


def test_membership():
    frozen = json.loads(Path("data/processed/holdout_ids.json").read_text())
    ids = set(frozen["holdout_ids"])
    assert _id_list_sha256(list(ids)) == frozen["id_list_sha256"] == "6035442d6c7ab2bc2bae6cdc2fa1b63a2a7542832fe72b413243fe26fb1a87db"
    dev = load_partition("dev")
    assert dev.Customer_ID.is_unique and len(dev) == 80000
    assert ids.isdisjoint(dev.Customer_ID)
    for allow in (True, False):
        with pytest.raises(PermissionError):
            load_partition("test", allow_test=allow)


def test_notebook_preserves_artifacts():
    verify_frozen()
    paths = [Path(p) for p in [*FROZEN, "config/project.yaml"]]
    before = [p.stat().st_mtime_ns for p in paths]
    notebook = nbformat.read("notebooks/01_audit_split.ipynb", as_version=4)
    ExecutePreprocessor(timeout=240, kernel_name=notebook.metadata.kernelspec.name).preprocess(notebook)
    verify_frozen()
    assert before == [p.stat().st_mtime_ns for p in paths]
