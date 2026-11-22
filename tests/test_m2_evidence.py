"""Audit published aggregate outputs and reconstruct a labeled table from dev IDs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from telecom_poc.split import load_partition
from telecom_poc.opportunity import WEIGHTS, weight_sensitivity


def test_target_tables_exclude_holdout_ids():
    ids=set(json.loads(Path("data/processed/holdout_ids.json").read_text())["holdout_ids"])
    dev=load_partition("dev")
    assert ids.isdisjoint(dev.Customer_ID)
    paths=sorted(p for p in Path("reports/tables").glob("tbl_*.csv") if int(p.name[4:6])>=12)
    assert len(paths)>=22
    for path in paths:
        data=pd.read_csv(path)
        assert "Customer_ID" not in data.columns
        for _,column in data.items():
            assert ids.isdisjoint(pd.to_numeric(column,errors="coerce").dropna())
    care=pd.read_csv("reports/tables/tbl_21_care.csv")
    subset=care[(care.pi==.018)&(care.column=="custcare_Mean")]
    group=dev.custcare_Mean.gt(0).astype(float).mask(dev.custcare_Mean.isna())
    for row in subset.itertuples():
        y=dev.churn[group.isna() if row.band=="(missing)" else group==float(row.band)]
        assert len(y)==row.n and np.isclose(y.mean(),row.sample_rate)


def test_sensitivity_preserves_weight_sum_and_blanks():
    matrix=pd.DataFrame([[3]*6,[np.nan]*6],columns=WEIGHTS.index)
    result=weight_sensitivity(matrix)
    assert result.shape==(2,13)
    assert np.allclose(result.iloc[0],3)
    assert result.iloc[1].isna().all()
