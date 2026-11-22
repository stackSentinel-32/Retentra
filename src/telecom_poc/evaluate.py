"""OOF evaluation at population-weighted depths, with paired class-fixed bootstrap."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from telecom_poc.config import config_hash, load_config
from telecom_poc.eda import single_signal_auc
from telecom_poc.features import RAW, OVERVIEW, engineer, feature_registry, verified_dictionary
from telecom_poc.models import LOGREG, XGB, fit_oof, fold_assignments
from telecom_poc.m2_outputs import publish, table, figure
from telecom_poc.sampling import population_weights, within_class_bootstrap
from telecom_poc.split import load_partition

SCORES = ["dummy","logreg","xgb"]


def gains(y: np.ndarray, scores: np.ndarray, pi: float, depths: np.ndarray) -> np.ndarray:
    """Interpolate weighted mass uniformly across tied scores at each requested depth."""
    y = np.asarray(y)
    w = population_weights(y,pi,y.mean())
    groups = pd.DataFrame({"s":scores,"mass":w,"cases":w*y}).groupby("s").sum().sort_index(ascending=False)
    cum = groups.cumsum() / groups.sum()
    return np.interp(depths,np.r_[0,cum.mass],np.r_[0,cum.cases])


def auc_intervals(oof: pd.DataFrame, seed: int) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Paired percentile intervals conditional on fitted OOF scores; class counts fixed."""
    y = oof.churn.to_numpy()
    ranks = [np.unique(oof["score_"+s],return_inverse=True)[1] for s in SCORES]
    def statistic(idx: np.ndarray) -> np.ndarray:
        case = idx[y[idx]==1]
        control = idx[y[idx]==0]
        auc = []
        for ranks_i in ranks:
            size = int(ranks_i.max())+1
            pos = np.bincount(ranks_i[case],minlength=size)
            neg = np.bincount(ranks_i[control],minlength=size)
            auc.append(np.sum(pos*(neg.cumsum()-.5*neg))/(len(case)*len(control)))
        return np.array([*auc,auc[2]-auc[1]])
    draws = within_class_bootstrap(y,statistic,n=1000,seed=seed)
    return statistic(np.arange(len(y))), *np.quantile(draws,[.025,.975],axis=0)


def validate_oof(out: pd.DataFrame, dev: pd.DataFrame, folds: np.ndarray) -> None:
    """Require complete scores and exact ID, label and fold alignment to the loader."""
    if (not dev.Customer_ID.is_unique or not out.Customer_ID.equals(dev.Customer_ID)
        or not out.churn.equals(dev.churn) or not np.array_equal(out.fold,folds)
        or not np.isfinite(out[["score_"+s for s in SCORES]]).all().all()):
        raise ValueError("Incomplete or misaligned OOF predictions")


def run_m3() -> dict:
    """Recompute M3 from development only and byte-verify any published outputs."""
    cfg = load_config()
    seed = cfg["project"]["seed"]
    dev = load_partition("dev",cfg)
    dictionary = verified_dictionary()
    pd.testing.assert_frame_equal(dictionary,pd.read_csv("reports/audit/data_dictionary.csv"))
    registry = feature_registry(dictionary)
    x = engineer(dev)
    excluded = set().union(*cfg["features"].values())
    if excluded.intersection(x) or set(x)!=set(registry.loc[registry.decision=="included","feature"]):
        raise ValueError("Eligibility registry disagrees with model inputs")
    for c in x:
        auc, direction = single_signal_auc(dev.churn,x[c])
        mask = registry.feature == c
        registry.loc[mask,"development_screen_auc"] = auc
        registry.loc[mask,"direction"] = direction
        if np.isfinite(auc) and auc >= .8:
            raise ValueError(f"Investigate potential leakage before fitting: {c}")
    table("tbl_37_feature_registry",registry)
    proc = Path(cfg["paths"]["processed_dir"])
    publish(proc/"features.parquet",pd.concat([dev[["Customer_ID"]],x],axis=1).to_parquet(index=False))
    folds = fold_assignments(dev.Customer_ID,dev.churn,seed)
    records = pd.DataFrame({"Customer_ID":dev.Customer_ID,"fold":folds}).to_dict("records")
    fold_bytes = json.dumps({"seed":seed,"n_splits":5,"assignments":records},separators=(",",":")).encode()
    publish(Path(cfg["split"]["folds_file"]),fold_bytes)
    oof,coef,iterations = fit_oof(x,dev.churn,dev.Customer_ID,folds,seed)
    validate_oof(oof,dev,folds)
    publish(proc/"oof_predictions.parquet",oof.to_parquet(index=False))
    estimates,low,high = auc_intervals(oof,seed)
    fold_auc = []
    for fold,g in oof.groupby("fold"):
        for s in SCORES:
            fold_auc.append((fold,s,roc_auc_score(g.churn,g["score_"+s])))
    table("tbl_38_fold_auc",pd.DataFrame(fold_auc,columns=["fold","model","auc"]))
    table("tbl_39_xgb_iterations",iterations)
    coeff = coef.groupby("feature").coefficient.agg(["mean","min","max","count"]).reset_index()
    coeff["odds_ratio_per_sd"] = np.exp(coeff["mean"])
    coeff = coeff.iloc[coeff["mean"].abs().argsort()[::-1]]
    table("tbl_40_logistic_coefficients",coeff)
    config_id = config_hash(cfg)
    metrics = []
    fig,ax = plt.subplots()
    base = cfg["sampling"]["population_base_rate"]["base"]
    for j,model in enumerate(SCORES):
        score = oof["score_"+model].to_numpy()
        for p in cfg["sampling"]["population_base_rate"].values():
            depths = np.array([.05,.1,.2])
            captures = gains(dev.churn,score,p,depths)
            for depth,capture in zip(depths,captures):
                metrics.append((model,p,depth,capture,capture/depth,p*capture/depth,
                                estimates[j],low[j],high[j],config_id,seed,len(x)))
        grid = np.linspace(0,1,101)
        ax.plot(grid,gains(dev.churn,score,base,grid),label=model)
    ax.set(xlabel="Population share contacted",ylabel="Share of churners captured",
           title=f"OOF cumulative gains at assumed monthly prevalence {base:.1%}")
    ax.legend(); fig.tight_layout()
    chart = figure("fig_16_oof_gains",fig)
    results = pd.DataFrame(metrics,columns=["model","pi","depth","capture","lift","precision","roc_auc",
                                            "auc_lo","auc_hi","config_sha256","seed","n_dev"])
    table("tbl_41_cv_comparison",results,"reports/metrics/cv_results.csv")
    delta = {"xgb_minus_logreg":estimates[-1],"lo":low[-1],"hi":high[-1]}
    metadata = dict(config_sha256=config_id,seed=seed,python=platform.python_version(),
        packages={n:version(n) for n in ["numpy","pandas","pyarrow","scikit-learn","xgboost","scipy"]},
        overview_sha256=hashlib.sha256(OVERVIEW.read_bytes()).hexdigest(),
        fold_sha256=hashlib.sha256(fold_bytes).hexdigest(),features=list(x),logistic=LOGREG,xgb=XGB,
        inner_stop_fraction=.15,early_stopping_rounds=50,bootstrap_replicates=1000,paired_auc=delta,
        score_definition="dummy constant, logistic and XGB raw margins; fractional inclusion of score ties")
    publish(Path("reports/metrics/m3_metadata.json"),json.dumps(metadata,indent=2,sort_keys=True).encode())
    recommended = "XGBoost" if delta["lo"]>0 else "Logistic Regression"
    note = (f"{recommended} is the leading discrimination candidate. XGBoost minus Logistic Regression "
            f"OOF AUC difference {delta['xgb_minus_logreg']:.4f} (paired 95% interval {delta['lo']:.4f} to {delta['hi']:.4f}). "
            "Keep Logistic Regression as the interpretable benchmark. Compare capture across the reported depths. "
            "The bootstrap conditions on the fitted OOF scores and excludes training-set variability. "
            "The coefficient ranges describe fold stability; correlated histories and derived ratios limit individual interpretation.")
    return dict(registry=registry,metrics=results,iterations=iterations,coefficients=coeff,chart=str(chart),interpretation=note)
