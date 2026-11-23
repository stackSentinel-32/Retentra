"""Prespecified development-only tree benchmark. Run from Retentra's root."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from telecom_poc.config import config_hash, load_config
from telecom_poc.evaluate import gains, validate_oof
from telecom_poc.features import engineer
from telecom_poc.models import XGB
from telecom_poc.preprocess import preprocessor
from telecom_poc.sampling import adjust_to_prior, population_weights, within_class_bootstrap
from telecom_poc.split import load_partition

OUT = Path(__file__).resolve().parent
BASE = "xgb_m3"
MODELS = (BASE, "xgb_300", "lgbm_300", "xgb_fixed157")
LGB = dict(objective="binary", boosting_type="gbdt", learning_rate=.04, n_estimators=300,
           max_depth=5, num_leaves=31, min_child_samples=20, min_child_weight=5.,
           subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
           n_jobs=4, deterministic=True, force_col_wise=True, verbosity=-1)


def bootstrap_auc(y: np.ndarray, margins: np.ndarray, seed: int, n: int = 1000) -> tuple:
    """Resample customers within class, jointly across models; half credit for ties."""
    ranks = [np.unique(col, return_inverse=True)[1] for col in margins.T]
    def statistic(idx: np.ndarray) -> list:
        case, control = idx[y[idx]==1], idx[y[idx]==0]
        auc = []
        for r in ranks:
            size = r.max()+1
            a = np.bincount(r[case], minlength=size)
            b = np.bincount(r[control], minlength=size)
            auc.append(np.dot(a, b.cumsum()-.5*b)/(len(case)*len(control)))
        return auc
    draws = within_class_bootstrap(y, statistic, n, seed)
    return (np.quantile(draws, [.025,.975], axis=0),
            np.quantile(draws-draws[:,[0]], [.025,.975], axis=0))


def metrics(y: np.ndarray, margin: np.ndarray, pi: float) -> dict:
    """Population-weighted average precision and native probability score diagnostics."""
    rho = y.mean()
    weights = population_weights(y, pi, rho)
    pop_p = adjust_to_prior(expit(margin), pi, rho)
    capture = gains(y, margin, pi, np.array([.06,.10]))
    return dict(pi=pi, average_precision=average_precision_score(y,margin,sample_weight=weights),
                log_loss=log_loss(y,pop_p,sample_weight=weights),
                brier=brier_score_loss(y,pop_p,sample_weight=weights),
                capture06=capture[0], capture10=capture[1])


def train_fold(name: str, x: pd.DataFrame, y: pd.Series, train: np.ndarray,
               val: np.ndarray, seed: int, fold: int, meta: dict) -> tuple:
    """All preprocessing and baseline early stopping use outer-training rows only."""
    start = perf_counter()
    trees = 300
    if name == BASE:
        inner, stop = train_test_split(train,test_size=meta["inner_stop_fraction"],
                                       stratify=y.iloc[train],random_state=seed+fold)
        transform = preprocessor(x.iloc[inner],False)
        search = XGBClassifier(**XGB,random_state=seed+fold,
                               early_stopping_rounds=meta["early_stopping_rounds"])
        search.fit(transform.fit_transform(x.iloc[inner]),y.iloc[inner],
                   eval_set=[(transform.transform(x.iloc[stop]),y.iloc[stop])],verbose=False)
        trees = search.best_iteration+1
    elif name == "xgb_fixed157":
        trees = 157
    transform = preprocessor(x.iloc[train],False)
    a = transform.fit_transform(x.iloc[train])
    if name == "lgbm_300":
        model = LGBMClassifier(**LGB, random_state=seed+fold)
    else:
        params = XGB | {"n_estimators":trees}
        if name == "xgb_300":
            params["learning_rate"] = .04
        model = XGBClassifier(**params, random_state=seed+fold)
    model.fit(a,y.iloc[train])
    seconds = perf_counter()-start
    v = transform.transform(x.iloc[val])
    if name == "lgbm_300":
        count = model.booster_.num_trees()
        val_margin = model.booster_.predict(v,raw_score=True,num_threads=4)
        train_margin = model.booster_.predict(a,raw_score=True,num_threads=4)
    else:
        count = model.get_booster().num_boosted_rounds()
        val_margin = model.predict(v,output_margin=True)
        train_margin = model.predict(a,output_margin=True)
    row = dict(model=name,fold=fold,trees=count,seed=seed+fold,training_seconds=seconds,
               training_auc=roc_auc_score(y.iloc[train],train_margin),
               validation_auc=roc_auc_score(y.iloc[val],val_margin))
    return val_margin,row


def run() -> None:
    """Compare only preregistered settings against the hash-verified M3 inputs."""
    cfg = load_config()
    seed = cfg["project"]["seed"]
    meta = json.loads(Path("reports/metrics/m3_metadata.json").read_bytes())
    fold_bytes = Path(cfg["split"]["folds_file"]).read_bytes()
    if hashlib.sha256(fold_bytes).hexdigest()!=meta["fold_sha256"] or config_hash(cfg)!=meta["config_sha256"]:
        raise ValueError("Development config or fold hash mismatch")
    dev = load_partition("dev",cfg)
    x = engineer(dev)
    y = dev.churn
    saved = pd.read_parquet("data/processed/oof_predictions.parquet")
    assigned = pd.DataFrame(json.loads(fold_bytes)["assignments"])
    if (not assigned.Customer_ID.equals(dev.Customer_ID) or list(x)!=meta["features"]
        or XGB!=meta["xgb"] or len(x)!=80000):
        raise ValueError("M3 input mismatch")
    folds = assigned.fold.to_numpy()
    validate_oof(saved,dev,folds)
    margins = np.full((len(x),len(MODELS)),np.nan)
    records = []
    counts = pd.read_csv("reports/tables/tbl_39_xgb_iterations.csv").set_index("fold")
    for j,name in enumerate(MODELS):
        for fold in sorted(np.unique(folds)):
            train,val = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            pred,row = train_fold(name,x,y,train,val,seed,int(fold),meta)
            if name == BASE:
                np.testing.assert_array_equal(pred,saved.score_xgb.iloc[val].values)
                assert row["trees"]==counts.loc[fold,"best_iteration_zero_based"]+1
            margins[val,j] = pred
            records.append(row)
        print(name,roc_auc_score(y,margins[:,j]),flush=True)
    assert np.isfinite(margins).all()
    details = pd.DataFrame(records)
    intervals,deltas = bootstrap_auc(y.to_numpy(),margins,seed)
    aucs = np.array([roc_auc_score(y,m) for m in margins.T])
    summary,performance = [],[]
    for j,name in enumerate(MODELS):
        rows = details[details.model==name]
        summary.append(dict(model=name,mean_fold_auc=rows.validation_auc.mean(),pooled_oof_auc=aucs[j],
            auc_lo=intervals[0,j],auc_hi=intervals[1,j],delta_vs_m3=aucs[j]-aucs[0],
            delta_lo=deltas[0,j],delta_hi=deltas[1,j],training_seconds=rows.training_seconds.sum(),
            mean_training_auc=rows.training_auc.mean(),train_validation_gap=(rows.training_auc-rows.validation_auc).mean()))
        for scale,pi in {"sample":y.mean(),**cfg["sampling"]["population_base_rate"]}.items():
            performance.append(dict(model=name,scale=scale,**metrics(y.to_numpy(),margins[:,j],pi)))
    details.to_csv(OUT/"folds.csv",index=False)
    pd.DataFrame(summary).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(performance).to_csv(OUT/"metrics.csv",index=False)
    pd.concat([assigned,y,pd.DataFrame(margins,columns=MODELS)],axis=1).to_parquet(OUT/"oof.parquet",index=False)
    spec=dict(seed=seed,features=list(x),development_customers=len(dev),fold_sha256=meta["fold_sha256"],
              config_sha256=meta["config_sha256"],python=platform.python_version(),processor=platform.processor(),
              packages={n:version(n) for n in ("lightgbm","xgboost","scikit-learn","numpy","pandas","pyarrow")},
              xgb_m3=XGB,early_stopping_rounds=meta["early_stopping_rounds"],
              inner_fraction=meta["inner_stop_fraction"],xgb_300=XGB|dict(n_estimators=300,learning_rate=.04),
              lgbm_300=LGB,xgb_fixed157=XGB|dict(n_estimators=157),reference_margins_exact_match=True)
    (OUT/"protocol.json").write_text(json.dumps(spec,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
