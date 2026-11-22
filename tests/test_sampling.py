"""Verify design-based corrections against a seeded population and sample."""
import numpy as np
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score
from telecom_poc.config import load_config
from telecom_poc.sampling import (odds_ratio, population_weights, population_precision,
                                  implied_rate, within_class_bootstrap)


def test_case_control_recovery():
    rng = np.random.default_rng(load_config()["project"]["seed"])
    pi = .02
    p0 = brentq(lambda p: .6*p + .4*2*p/(1+p) - pi, 0, pi)
    feature = rng.random(2_000_000) < .4
    y = rng.random(len(feature)) < np.where(feature, 2*p0/(1+p0), p0)
    continuous = rng.normal(.65*y, 1)
    sample = np.concatenate([rng.choice(np.flatnonzero(y == k), 30000, replace=False) for k in [0,1]])
    ys, xs = y[sample], feature[sample]
    cells = [[ys[xs==k].sum(), (~ys[xs==k]).sum()] for k in [True,False]]
    assert abs(odds_ratio(cells)[0]/2-1) < .1
    for k in [True,False]:
        assert abs(implied_rate(ys[xs==k].mean(), pi,.5)/y[feature==k].mean()-1) < .15
    assert abs(roc_auc_score(y,continuous)-roc_auc_score(ys,continuous[sample])) < .01
    assert np.isclose(np.average(ys,weights=population_weights(ys,pi,.5)),pi)
    assert abs(population_precision(.6,.3,pi)-.0392) < .0001
    assert np.array_equal(implied_rate([0,1],pi,.5),[0,1])
    assert (within_class_bootstrap(ys,lambda idx: ys[idx].sum(),n=5,seed=42)==30000).all()
