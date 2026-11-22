# Retentra — Company A Telecom Churn PoC

GCI World 2026 final assignment, University of Tokyo.
Deadline: 2026-11-28 11:30 UTC.

## Setup
```bash
pip install -e .
```

## Run tests
```bash
pytest tests/ -v
```

## Milestones
| # | Notebook | Description |
|---|----------|-------------|
| 1 | 01_audit_split | Load, merge, integrity, holdout freeze |
| 2 | 02_eda_dev | EDA on dev partition |
| 3 | 03_models_dev | Feature engineering & modelling |
| 4 | 04_policy_dev | Policy selection |
| 5 | 05_test_once | Final test evaluation |

## Reproduce the M2 evidence

Use Python 3.11 from the repository root. Register the notebook kernel once with
`python -m ipykernel install --user --name retentra311 --display-name "Retentra (Python 3.11)"`.
Execute notebook 01 before notebook 02. Notebook 01 verifies the M1 artifact hashes
and runs the target-free audit. Notebook 02 loads the development partition and
recomputes the EDA and opportunity evidence. Each notebook checks existing evidence
before reuse and raises an error if the new content differs.

```bash
python -m nbconvert --execute --to notebook --ExecutePreprocessor.timeout=900 --stdout notebooks/01_audit_split.ipynb > executed_01.ipynb
python -m nbconvert --execute --to notebook --ExecutePreprocessor.timeout=900 --stdout notebooks/02_eda_dev.ipynb > executed_02.ipynb
python -m pytest -q
```

The verified Windows environment used numpy 1.26.4, pandas 2.3.3, pyarrow 19.0.1,
scikit-learn 1.7.2, statsmodels 0.15.0, scipy 1.17.1 and matplotlib 3.11.2.
Rendering with other fonts or package versions can change figure bytes.
