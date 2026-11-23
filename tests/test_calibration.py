"""Disjoint calibration folds, synthetic correction and deterministic mappings."""
import numpy as np
from scipy.special import expit
from telecom_poc import calibration as cal
from telecom_poc.sampling import adjust_to_prior


def test_synthetic_calibration_and_prior():
    rng = np.random.default_rng(42)
    x = rng.normal(size=15000)
    y = rng.binomial(1,expit(.4+1.8*x))
    folds = np.arange(len(x))%5
    pred = cal.cross_fit("platt",x,y,folds)
    assert ((0<=pred)&(pred<=1)).all()
    assert np.mean((pred-y)**2) < np.mean((expit(x)-y)**2)
    np.testing.assert_array_equal(pred,cal.cross_fit("platt",x,y,folds))
    np.testing.assert_allclose(adjust_to_prior([0,.5,1],.018,.5),[0,.018,1])
    for method in ("isotonic","none","decile_binning"):
        p = cal.cross_fit(method,x,y,folds)
        assert ((0<=p)&(p<=1)).all()


def test_calibration_validation_scores_are_disjoint(monkeypatch):
    original = cal.fit_map
    fits = []
    def audited(method,x,y):
        mapping = original(method,x,y)
        class Check:
            def predict(self,valid):
                assert set(x).isdisjoint(valid)
                fits.extend(valid)
                return mapping.predict(valid)
        return Check()
    monkeypatch.setattr(cal,"fit_map",audited)
    x = np.arange(100)
    cal.cross_fit("platt",x,x%2,x%5)
    assert sorted(fits)==list(x)
