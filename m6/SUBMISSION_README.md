# Retentra | GCI World 2026
## Reproduce the final notebook

Extract the ZIP and open a terminal in the directory containing this README. Install CPython 3.11 (tested with 3.11.9) and create a fresh virtual environment. On Windows use the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r m6/requirements.txt
.\.venv\Scripts\python m6/run_notebook.py
```

On Linux or macOS use the equivalent commands.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r m6/requirements.txt
.venv/bin/python m6/run_notebook.py
```

The script uses that interpreter for the kernel and writes `executed.ipynb` in the working directory. Open either the delivered notebook in `notebooks/final/` or the new output in Jupyter. Internet access is needed for package installation only. Windows x64 is the tested platform.

### Packaged evidence

No customer records are distributed. Running without the original CSVs regenerates charts and tables from stored development and held-out aggregates. The notebook checks the completed M5 manifest and hashes for frozen report artifacts. Section 9 records the execution mode. The independent release audit and references are in `reports/`.

### Rebuild the development fits

If authorized to use the two original assignment CSVs, put exactly `Client.csv` and `Record.csv` in `data/raw/` under the extracted root. Run the same command. Both inputs must match the recorded SHA-256 values. The original seeded, stratified 80/20 split is recovered from a compact membership mask indexed by the sorted unique keys. Both membership digests must match the frozen M5 identity. The loader reads the two key columns first, skips held-out rows in each file, rebuilds the development join in temporary storage, and reads that partition through the original M1 loader. No membership is resampled. Sections 8–9 reconstruct the M3 features, deterministic fold assignments, fold-local pipelines and five-fold OOF scores for all three original estimators. The three AUCs and five early-stopping counts are compared with the frozen values. Reference estimates may vary at the last digits across hardware. AUC comparisons allow an absolute difference of 0.000001.

The single-use holdout evaluation remains completed. The standard entry point verifies and displays its saved aggregate tables and images, without fitting a new policy, scoring held-out rows, or replaying test labels. Original M2/M4 analyses, interpretation and challenger tables are displayed from their historical artifacts. All financial outcomes are conditional projections for one campaign per 100,000 under the indicated prevalence and intervention assumptions.
