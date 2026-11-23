"""Development-only integrity and feature unit checks."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from study import OUT, RAW, UNKNOWN, expanded, draws


def test_row_local_features_and_exclusions():
    dev=pd.DataFrame({c:[1.,2.,np.nan] for c in RAW})
    dev["avg3qty"]=[0,2,np.nan]
    dev["avg3mou"]=[8,4,np.nan]
    dev["avg6mou"]=[4,3,np.nan]
    x,groups=expanded(dev)
    np.testing.assert_allclose(x.minutes_per_call_3m,[np.nan,2,np.nan],equal_nan=True)
    np.testing.assert_allclose(x.delta_mou_3v6,[4,1,np.nan],equal_nan=True)
    pd.testing.assert_frame_equal(x,expanded(dev.assign(churn=1,ethnic="U",area="X",drop_vce_Mean=7))[0])
    assert len(groups["ABC"])==23 and not set(UNKNOWN)&set(x)


def test_candidate_limits():
    for fam in ("X","L"):
        grid=draws(fam)
        assert grid==draws(fam) and len(grid)<=20
        for p in grid:
            assert p["n_jobs"]==4
            if fam=="L":
                assert p["subsample_freq"]==1 and p["num_leaves"]<=2**p["max_depth"]


def test_published_study():
    o=pd.read_parquet(OUT/"development_oof.parquet")
    prior=pd.read_parquet("data/processed/oof_predictions.parquet")
    assert o.Customer_ID.is_unique and len(o)==80000
    np.testing.assert_array_equal(o[["Customer_ID","fold","churn"]],prior[["Customer_ID","fold","churn"]])
    np.testing.assert_array_equal(o.M3,prior.score_xgb)
    for r in pd.read_csv(OUT/"benchmark_results.csv").itertuples():
        assert np.isclose(roc_auc_score(o.churn,o[r.model]),r.pooled_auc)
    trials=pd.read_csv(OUT/"tuning_trials.csv")
    details=pd.read_csv(OUT/"fold_runs.csv")
    for (family,fold),rows in trials.groupby(["family","fold"]):
        row=rows.loc[rows.inner_auc.idxmax()]
        outer=details[(details.model==family+"_nested_ABC")&(details.fold==fold)].iloc[0]
        assert json.loads(outer.params)==json.loads(row.params)|{"n_estimators":int(row.trees)}

