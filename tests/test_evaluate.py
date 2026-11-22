"""Verify M3 fold membership, tie handling and population adjustment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from telecom_poc.evaluate import gains, validate_oof
from telecom_poc.models import fold_assignments
from telecom_poc.sampling import adjust_to_prior
from telecom_poc.split import load_partition


def test_gains_ties_and_prior_invariance():
    y=np.array([0,1,0,1,1,0])
    score=np.array([.12,.81,.53,.53,.94,.25])
    pi=.02
    assert roc_auc_score(y,score)==roc_auc_score(y,adjust_to_prior(score,pi,.5))
    np.testing.assert_allclose(gains(y,np.ones(6),pi,[.05,.1,.2]),[.05,.1,.2])
    np.testing.assert_allclose(gains(y,y,pi,[.01,.02,.10]),[.5,1.,1.])


def test_oof_assignments_and_development_coverage():
    dev=load_partition("dev")
    folds=fold_assignments(dev.Customer_ID,dev.churn,42)
    shuffled=dev.sample(frac=1,random_state=42)
    np.testing.assert_array_equal(fold_assignments(shuffled.Customer_ID,shuffled.churn,42),folds[shuffled.index])
    out=pd.read_parquet("data/processed/oof_predictions.parquet")
    validate_oof(out,dev,folds)
    assert len(out)==80000 and out.Customer_ID.is_unique
    frozen=json.loads(Path("data/processed/holdout_ids.json").read_text())
    assert set(out.Customer_ID).isdisjoint(frozen["holdout_ids"])
    saved=pd.DataFrame(json.loads(Path("data/processed/cv_folds.json").read_text())["assignments"])
    assert saved.columns.tolist() == ["Customer_ID", "fold"]
    # JSON integers have no declared bit width. Compare the integer values.
    for c in saved:
        assert pd.api.types.is_integer_dtype(out[c])
        np.testing.assert_array_equal(saved[c],out[c])
    assert out.groupby("fold").size().tolist()==[16000]*5
    assert out.score_dummy.nunique()==1
