"""Isolated development-only feature ablation and inner-holdout tuning study."""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import lightgbm as lg
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from telecom_poc.features import engineer, verified_dictionary, RAW
from telecom_poc.models import XGB
from telecom_poc.preprocess import preprocessor
from telecom_poc.calibration import diagnostics
from telecom_poc.split import load_partition
from telecom_poc.config import load_config
from telecom_poc.evaluate import validate_oof

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/"dev_tree_benchmark"
sys.path.insert(0,str(PREVIOUS))
from benchmark import BASE,LGB,bootstrap_auc,metrics

UNKNOWN="rev_Mean mou_Mean drop_vce_Mean custcare_Mean ovrrev_Mean change_mou change_rev area".split()
FIX={"X":XGB|dict(n_estimators=300,learning_rate=.04),"L":dict(LGB)}
REG={"X":FIX["X"]|dict(max_depth=4,min_child_weight=10,reg_alpha=.5,reg_lambda=6,gamma=.15),
     "L":FIX["L"]|dict(num_leaves=15,max_depth=4,min_child_samples=150,reg_alpha=.5,reg_lambda=6)}


def audit(dev: pd.DataFrame) -> None:
    """Re-read the overview's Word table; retain uncertainty about cutoffs and invalid codes."""
    doc=verified_dictionary().set_index("column")
    registry=pd.read_csv("reports/tables/tbl_37_feature_registry.csv").set_index("feature")
    rows=[]
    for c in [*RAW,*UNKNOWN,"Customer_ID","churn","ethnic","crclscod"]:
        s=dev[c]
        numeric=pd.api.types.is_numeric_dtype(s)
        neg=int((s<0).sum()) if numeric else None
        safe=c in RAW
        status="VERIFIED_SAFE" if safe else "UNRESOLVED" if c in UNKNOWN else "EXCLUDE"
        reason=("Explicit previous-period average" if c.startswith(("avg3","avg6")) else
                "Current handset attribute" if c in ("eqpdays","hnd_price") else
                "Accrued tenure interpreted at observation" if c=="months" else
                "Reference period given; endpoint of focal month unspecified" if c.startswith("change_") else
                "Geographic assignment has no as-of date" if c=="area" else
                "Mean has no stated observation cutoff" if c in UNKNOWN else "Identifier, future outcome or fairness exclusion")
        rows.append(dict(source_column=c,meaning=doc.loc[c,"description"],window=doc.loc[c,"measurement_window"],
            source=doc.loc[c,"documentation"],evidence=reason,m3_decision=registry.loc[c,"decision"],
            missing_n=s.isna().sum(),negative_n=neg,nonfinite_nonmissing_n=int(np.isinf(s.dropna()).sum()) if numeric else None,
            invalid_value_review="Negative equipment age invalid, flagged and masked" if c=="eqpdays" else
                "Signed change retained for audit" if c.startswith("change_") else "No additional documented invalid-code rule",
            leakage_risk="Low under observation-date interpretation" if safe else reason,eligibility=status))
    pd.DataFrame(rows).to_csv(OUT/"feature_timing_audit.csv",index=False)


def expanded(dev: pd.DataFrame) -> tuple:
    """All transforms are row-local; zero or negative denominators return missing."""
    x=engineer(dev)
    groups={}
    blocks={
        "A":dict(tenure_minus_equipment_months=x.months-x.eqpdays/30.4375,
                 price_times_equipment_years=x.hnd_price*x.eqpdays/365.25),
        "B":{f"delta_{m}_3v6":x[f"avg3{m}"]-x[f"avg6{m}"] for m in ["mou","rev","qty"]},
        "C":{f"{label}_{n}m":x[f"avg{n}{a}"].div(x[f"avg{n}{b}"].where(x[f"avg{n}{b}"]>0))
             for n in (3,6) for label,a,b in [("revenue_per_minute","rev","mou"),("minutes_per_call","mou","qty")]}}
    base=list(x)
    for key,block in blocks.items():
        x=x.assign(**block)
        groups[key]=base+list(block)
    return x,{"base":base,**groups,"ABC":list(x)}


def draws(fam: str) -> list:
    """Four shared seeded random settings plus a regularized anchor for each outer fold."""
    r=np.random.default_rng(42)
    trials=[REG[fam]]
    for _ in range(4):
        params=FIX[fam]|dict(learning_rate=r.uniform(.025,.08),subsample=r.uniform(.75,1),
            colsample_bytree=r.uniform(.75,1),reg_alpha=r.uniform(0,2),reg_lambda=r.uniform(1,10))
        if fam=="X":
            params.update(max_depth=int(r.integers(2,7)),min_child_weight=int(r.integers(1,13)),gamma=r.uniform(0,.5))
        else:
            depth=int(r.integers(3,8))
            params.update(max_depth=depth,num_leaves=int(r.integers(7,min(31,2**depth)+1)),
                          min_child_samples=int(r.integers(50,401)))
        trials.append(params)
    return trials


def fit(fam, params, seed, a, y, stop=None):
    """Train on provided fold matrices; optional stopping uses inner AUC only."""
    if fam=="X":
        args=dict(eval_metric="auc",early_stopping_rounds=30) if stop else {}
        m=XGBClassifier(**(params|args),random_state=seed)
        m.fit(a,y,eval_set=[stop] if stop else None,verbose=False)
        count=m.best_iteration+1 if stop else m.get_booster().num_boosted_rounds()
    else:
        m=lg.LGBMClassifier(**params,random_state=seed,metric="auc")
        kwargs=dict(eval_set=[stop],eval_metric="auc",callbacks=[lg.early_stopping(30,verbose=False)]) if stop else {}
        m.fit(a,y,**kwargs)
        count=m.best_iteration_ if stop else m.booster_.num_trees()
    return m,count


def margin(fam,m,x):
    return m.predict(x,output_margin=True) if fam=="X" else m.booster_.predict(x,raw_score=True,num_threads=4)


def main():
    cfg=load_config()
    dev=load_partition("dev",cfg)
    audit(dev)
    x,sets=expanded(dev)
    meta=json.loads(Path("reports/metrics/m3_metadata.json").read_bytes())
    foldfile=Path(cfg["split"]["folds_file"])
    assert hashlib.sha256(foldfile.read_bytes()).hexdigest()==meta["fold_sha256"]
    stored=pd.DataFrame(json.loads(foldfile.read_bytes())["assignments"])
    pd.testing.assert_series_equal(dev.Customer_ID,stored.Customer_ID)
    folds=stored.fold.to_numpy()
    y=dev.churn.to_numpy()
    prev=pd.read_parquet(PREVIOUS/"oof.parquet")
    pd.testing.assert_frame_equal(prev[["Customer_ID","churn","fold"]],stored.assign(churn=y)[["Customer_ID","churn","fold"]])
    m3=pd.read_parquet("data/processed/oof_predictions.parquet")
    validate_oof(m3,dev,folds)
    np.testing.assert_array_equal(prev[BASE],m3.score_xgb)
    assert sets["base"]==meta["features"] and len(dev)==80000
    names={BASE:"M3","xgb_300":"X_base","lgbm_300":"L_base"}
    scores={v:prev[k].to_numpy() for k,v in names.items()}
    hist=pd.read_csv(PREVIOUS/"folds.csv")
    hist=hist[hist.model.isin(names)].copy()
    hist.model=hist.model.map(names)
    records=hist.to_dict("records")
    trials=[]
    for fam in ("X","L"):
        for tag,subset,params,tune in [
            ("reg_base","base",REG[fam],False), *[(g,g,FIX[fam],False) for g in ("A","B","C","ABC")],
            ("reg_ABC","ABC",REG[fam],False),("nested_ABC","ABC",REG[fam],True)]:
            model=f"{fam}_{tag}"
            scores[model]=np.full(len(y),np.nan)
            cols=sets[subset]
            xx=x[cols]
            for fold in range(5):
                tick=perf_counter()
                tr,va=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
                seed=42+fold
                par=params.copy()
                if tune:
                    inn,sv=train_test_split(tr,test_size=.15,stratify=y[tr],random_state=seed)
                    pre=preprocessor(xx.iloc[inn],False)
                    inner=pre.fit_transform(xx.iloc[inn]); stop=pre.transform(xx.iloc[sv])
                    best=-np.inf
                    stale=0
                    for tid,opt in enumerate(draws(fam)):
                        candidate=opt|dict(n_estimators=600)
                        m,rounds=fit(fam,candidate,seed,inner,y[inn],(stop,y[sv]))
                        auc=roc_auc_score(y[sv],margin(fam,m,stop))
                        stale=0 if auc>best+.0005 else stale+1
                        trials.append(dict(family=fam,fold=fold,trial=tid,inner_auc=auc,trees=rounds,params=json.dumps(candidate)))
                        if auc>best:
                            best=auc
                            par=candidate|dict(n_estimators=rounds)
                        if stale>=2: break
                pre=preprocessor(xx.iloc[tr],False)
                a=pre.fit_transform(xx.iloc[tr])
                m,count=fit(fam,par,seed,a,y[tr])
                elapsed=perf_counter()-tick
                valid=margin(fam,m,pre.transform(xx.iloc[va]))
                scores[model][va]=valid
                records.append(dict(model=model,fold=fold,seed=seed,trees=count,training_seconds=elapsed,
                    training_auc=roc_auc_score(y[tr],margin(fam,m,a)),validation_auc=roc_auc_score(y[va],valid),
                    params=json.dumps(par)))
            print(model,roc_auc_score(y,scores[model]),flush=True)
    details=pd.DataFrame(records)
    details.to_csv(OUT/"fold_runs.csv",index=False)
    pd.DataFrame(trials).to_csv(OUT/"tuning_trials.csv",index=False)
    results=[]; targeting=[]; ablation=[]
    # Use identical bootstrap draws for each comparison; report paired uncertainty for each named contrast.
    def contrast(left,right):
        _,ci=bootstrap_auc(y,np.column_stack((scores[left],scores[right])),42)
        return ci[:,1]
    for name,z in scores.items():
        assert np.isfinite(z).all()
        d=details[details.model==name]
        auc=roc_auc_score(y,z)
        low,high=contrast("M3",name)
        sample=diagnostics(y,expit(z),np.ones(len(y)))
        met=metrics(y,z,y.mean())
        results.append(dict(model=name,n_features=14 if name=="M3" or name.endswith("base") else len(sets[name.split("_")[-1]]),
            pooled_auc=auc,mean_fold_auc=d.validation_auc.mean(),delta=auc-roc_auc_score(y,scores["M3"]),
            delta_lo=low,delta_hi=high,sample_ap=met["average_precision"],sample_log_loss=met["log_loss"],
            sample_brier=sample["brier"],sample_slope=sample["slope"],sample_intercept=sample["intercept"],
            seconds=d.training_seconds.sum(),mean_train_auc=d.training_auc.mean(),mean_trees=d.trees.mean()))
        for pi in cfg["sampling"]["population_base_rate"].values():
            row=metrics(y,z,pi)
            for label,depth in [("06",.06),("10",.1)]:
                row["lift"+label]=row["capture"+label]/depth
                row["precision"+label]=row["lift"+label]*pi
            targeting.append(dict(model=name,**row))
    for fam in ("X","L"):
        for tag,ref in [(g,"base") for g in ["A","B","C","ABC"]]+[("reg_ABC","reg_base"),("nested_ABC","ABC")]:
            a,b=fam+"_"+ref,fam+"_"+tag
            low,high=contrast(a,b)
            ablation.append(dict(reference=a,candidate=b,delta=roc_auc_score(y,scores[b])-roc_auc_score(y,scores[a]),lo=low,hi=high))
    ablation.append(dict(reference="base",candidate="D: excluded, timing unresolved",delta=np.nan,lo=np.nan,hi=np.nan))
    pd.DataFrame(ablation).to_csv(OUT/"feature_ablation.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"benchmark_results.csv",index=False)
    pd.DataFrame(targeting).to_csv(OUT/"oof_candidate_metrics.csv",index=False)
    pd.concat([stored.assign(churn=y),pd.DataFrame(scores)],axis=1).to_parquet(OUT/"development_oof.parquet",index=False)
    fig,ax=plt.subplots(figsize=(6,5))
    for name in ["M3","X_nested_ABC","L_nested_ABC"]:
        f,t,_=roc_curve(y,scores[name]); ax.plot(f,t,label=f"{name} ({roc_auc_score(y,scores[name]):.4f})")
    ax.plot([0,1],[0,1],"k:",lw=1); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Development out-of-fold ROC")
    ax.legend();fig.tight_layout();fig.savefig(OUT/"roc_comparison.png",dpi=160);plt.close(fig)
    (OUT/"protocol.json").write_text(json.dumps(dict(features=sets,priors=cfg["sampling"]["population_base_rate"],
        fold_sha256=meta["fold_sha256"],reference_protocol=json.loads((PREVIOUS/"protocol.json").read_bytes()),
        fixed=FIX,regularized=REG,sample_prior=y.mean(),seed=42),indent=2))


if __name__=="__main__":
    main()
