"""Development-only regression checks for the benchmark's published evidence."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from benchmark import OUT, BASE, MODELS, bootstrap_auc, metrics


def test_metrics_preserve_boundary_ties_and_class_prior():
    y=np.array([0,1,1,0,0,1])
    for pi in [.009,.018,.027]:
        result=metrics(y,np.zeros(len(y)),pi)
        np.testing.assert_allclose([result["capture06"],result["capture10"]],[.06,.10])
        assert np.isclose(result["average_precision"],pi)
        assert np.isclose(result["brier"],pi*(1-pi))


def test_paired_intervals_match_for_equal_rankings():
    y=np.array([0,1,0,1,1,0])
    rank=np.array([0,1,2,3,3,5])
    a,b=bootstrap_auc(y,np.column_stack([rank,rank+8]),42,n=25)
    assert np.array_equal(a[:,0],a[:,1]) and np.all(b==0)


def test_results_match_development_reference():
    oof=pd.read_parquet(OUT/"oof.parquet")
    ref=pd.read_parquet("data/processed/oof_predictions.parquet")
    pd.testing.assert_frame_equal(oof[["Customer_ID","fold","churn"]],ref[["Customer_ID","fold","churn"]],check_dtype=False)
    np.testing.assert_array_equal(oof[BASE],ref.score_xgb)
    assert oof.Customer_ID.is_unique and (oof.groupby("fold").size()==16000).all()
    assert len(set(json.loads((OUT/"protocol.json").read_text())["features"]))==14
    summary=pd.read_csv(OUT/"comparison.csv").set_index("model")
    folds=pd.read_csv(OUT/"folds.csv")
    for name in MODELS:
        assert np.isclose(summary.loc[name,"pooled_oof_auc"],roc_auc_score(oof.churn,oof[name]))
        if name in ("xgb_300","lgbm_300"):
            assert folds.loc[folds.model==name,"trees"].tolist()==[300]*5
