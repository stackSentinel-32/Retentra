"""Cross-fitted score mappings and reliability diagnostics for case-control sampling."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from telecom_poc.sampling import adjust_to_prior, population_weights


@dataclass
class ScoreMap:
    """Map raw margins to sample-scale probabilities; apply a population prior separately."""
    method: str
    estimator: object = None

    def predict(self, margin: np.ndarray) -> np.ndarray:
        x = np.asarray(margin,dtype=float)
        if self.method == "none":
            return expit(x)
        if self.method == "platt":
            return self.estimator.predict_proba(x[:,None])[:,1]
        if self.method == "isotonic":
            return self.estimator.predict(x)
        cuts, rates = self.estimator
        return rates[np.searchsorted(cuts,x)]


def fit_map(method: str, margin: np.ndarray, y: np.ndarray) -> ScoreMap:
    """Fit a mapping on calibration-training rows only."""
    x = np.asarray(margin,dtype=float)
    if method == "none":
        return ScoreMap(method)
    if method == "platt":
        model = LogisticRegression(penalty=None,tol=1e-10).fit(x[:,None],y)
    elif method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip").fit(x,y)
    elif method == "decile_binning":
        cuts = np.unique(np.quantile(x,np.arange(1,10)/10))
        groups = np.searchsorted(cuts,x)
        n = np.bincount(groups,minlength=len(cuts)+1)
        cases = np.bincount(groups,weights=y,minlength=len(n))
        model = (cuts,(cases+.5)/(n+1))
    else:
        raise ValueError(method)
    return ScoreMap(method,model)


def cross_fit(method: str, margin: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Predict each saved M3 fold using mappings fitted to its complement."""
    out = np.empty(len(y))
    for fold in np.unique(folds):
        valid = folds == fold
        out[valid] = fit_map(method,margin[~valid],y[~valid]).predict(margin[valid])
    return out


def diagnostics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict:
    """Weighted Brier and joint logistic recalibration intercept/slope on held-out predictions."""
    logits = logit(np.clip(p,1e-8,1-1e-8))
    model = LogisticRegression(penalty=None,tol=1e-10).fit(logits[:,None],y,sample_weight=w)
    return dict(brier=float(np.average((y-p)**2,weights=w)),slope=float(model.coef_[0,0]),
                intercept=float(model.intercept_[0]),predicted=float(np.average(p,weights=w)),
                observed=float(np.average(y,weights=w)))


def assess_calibration(oof: pd.DataFrame, model: str, cfg: dict) -> tuple:
    """Prefer a passing mapping by mean population Brier; fallback to held-out bin rates."""
    y = oof.churn.to_numpy()
    rho = y.mean()
    x = oof["score_"+model].to_numpy(dtype=float)
    priors = cfg["sampling"]["population_base_rate"]
    limits = cfg["calibration"]
    rows, reliability, predictions, candidates = [], [], {}, []
    for method in [*limits["methods"],limits["fallback"]]:
        sample = cross_fit(method,x,y,oof.fold.to_numpy())
        predictions[method] = sample
        records = []
        for scale,pi in {"sample":rho,**priors}.items():
            p = sample if scale=="sample" else adjust_to_prior(sample,pi,rho)
            w = population_weights(y,pi,rho)
            stats = diagnostics(y,p,w)
            passed = (limits["slope_band"][0]<=stats["slope"]<=limits["slope_band"][1]
                      and abs(stats["intercept"])<=limits["max_abs_intercept"])
            records.append(dict(method=method,scale=scale,pi=pi,passed=passed,**stats))
            # Common ordered raw-score bins; ties stay together.
            bins = pd.qcut(x,10,labels=False,duplicates="drop")
            for band in np.unique(bins):
                mask = bins==band
                reliability.append((method,scale,pi,int(band)+1,int(mask.sum()),
                                    np.average(p[mask],weights=w[mask]),np.average(y[mask],weights=w[mask])))
        if method!=limits["fallback"] and all(r["passed"] for r in records):
            candidates.append((np.mean([r["brier"] for r in records[1:]]),method))
        rows.extend(records)
    chosen = min(candidates)[1] if candidates else limits["fallback"]
    return (fit_map(chosen,x,y),predictions[chosen],pd.DataFrame(rows),
            pd.DataFrame(reliability,columns=["method","scale","pi","band","sample_n","predicted","observed"]))
