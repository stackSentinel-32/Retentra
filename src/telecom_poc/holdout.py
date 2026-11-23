"""Single-use M5 final training, independent evaluation and read-only reporting."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version
import json
import hashlib
import platform
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from telecom_poc import viz
from telecom_poc.config import load_config
from telecom_poc.evaluate import SCORES,auc_intervals
from telecom_poc.features import engineer,OVERVIEW
from telecom_poc.holdout_metrics import check_membership,replay
from telecom_poc.m1_verify import verify_frozen
from telecom_poc.policy import load_evidence
from telecom_poc.preprocess import preprocessor
from telecom_poc.split import load_partition,_id_list_sha256
from telecom_poc.test_once import (POLICY_SHA,atomic,encoded,exclusive,read_window,record_verified_freeze,
                                  sha,timestamp,verify_record)

MANIFEST=Path("data/processed/TEST_USED")
MODEL=Path("models/final_model.joblib")
MODEL_META=Path("models/final_model_metadata.json")
REPORT=Path("reports/metrics/test_report.json")
REGISTER=Path("reports/decisions.md")
POLICY=Path("models/policy.json")
CALIBRATOR=Path("models/calibrator.joblib")
TABLES={"model_comparison":"tbl_48_test_model_comparison","targeting":"tbl_49_test_targeting",
        "profit":"tbl_50_test_profit","calibration":"tbl_51_test_calibration",
        "reliability":"tbl_52_test_reliability","segments":"tbl_53_test_segments"}
FIGS=["fig_20_test_roc","fig_21_test_gains","fig_22_test_profit"]


def json_file(path: Path) -> dict:
    return json.loads(path.read_bytes())


def preflight() -> tuple:
    """Validate authoritative configuration, input lineage, memberships and M4 decisions."""
    verify_record(POLICY,REGISTER)
    verify_frozen()
    p=json_file(POLICY)
    cfg,dev,oof,meta,_,model,split_hash=load_evidence()
    paths={"calibrator":CALIBRATOR,"oof":Path("data/processed/oof_predictions.parquet"),
           "m3_metadata":Path("reports/metrics/m3_metadata.json"),"overview":OVERVIEW,
           "folds":Path(cfg["split"]["folds_file"])}
    actual={k:sha(v) for k,v in paths.items()}
    actual.update(config=meta["config_sha256"],holdout_membership=split_hash)
    if actual!=p["hashes"]:
        raise ValueError("Frozen policy input hashes differ")
    x=engineer(dev)
    rounds=pd.read_csv("reports/tables/tbl_39_xgb_iterations.csv")
    count=int(rounds.best_iteration_zero_based.median())+1
    if (p["model"]!=model or list(x)!=p["features"] or p["exclusions"]!=cfg["features"]
        or set(x)&set().union(*p["exclusions"].values()) or len(dev)!=80000
        or p["parameters"]!=(meta["xgb"]|{"n_estimators":count}) or p["seed"]!=meta["seed"]
        or set(p["assumptions"])!={"base","conservative","optimistic"}
        or p["strategy"]!="risk_value" or p["depth"]!=.06 or p["offer"]!="conditional"):
        raise ValueError("M4 model or deployment specification differs")
    calibrator=joblib.load(CALIBRATOR)
    if (calibrator.method!=p["calibration"] or calibrator.method!=json_file(Path("reports/metrics/calibration.json"))["method"]
        or p["sample_prior"]!=dev.churn.mean()):
        raise ValueError("Calibration specification differs")
    np.testing.assert_allclose(calibrator.predict(np.zeros(1)),[.5])
    grid=pd.read_csv("reports/metrics/policy_oof.csv").query("strategy=='risk_value' and depth==0.06")
    conditional=grid.query("offer=='conditional'").reset_index(drop=True)
    pd.testing.assert_frame_equal(conditional,pd.read_csv("reports/metrics/roi_scenarios.csv"))
    if len(grid)!=18:
        raise ValueError("Missing development replay comparator")
    dev_ids=set(dev.Customer_ID)
    held=set(json_file(Path(cfg["split"]["holdout_file"]))["holdout_ids"])
    if len(held)!=20000 or not held.isdisjoint(dev_ids) or _id_list_sha256(list(held))!=split_hash:
        raise ValueError("Invalid partition membership")
    return p,dev,x,oof,meta,calibrator,grid,held


def input_identity(p: dict,dev: pd.DataFrame) -> dict:
    """Fingerprint executable sources, notebook inputs, environment and reference data."""
    hashes={str(f.name):sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    notebook=json_file(Path("notebooks/05_test_once.ipynb"))
    hashes["notebook_source"]=hashlib.sha256(encoded({"cells":[c["source"] for c in notebook["cells"]]})).hexdigest()
    reference=["reports/metrics/cv_results.csv","reports/metrics/roi_scenarios.csv","reports/metrics/policy_oof.csv",
               "reports/metrics/calibration.json","reports/tables/tbl_39_xgb_iterations.csv","data/processed/merged.parquet",
               "data/processed/holdout_ids.json","config/project.yaml"]
    return dict(policy=POLICY_SHA,holdout=p["hashes"]["holdout_membership"],dev_ids=_id_list_sha256(dev.Customer_ID.tolist()),
                config=p["hashes"]["config"],calibrator=p["hashes"]["calibrator"],m4_inputs=p["hashes"],
                code=hashlib.sha256(encoded(hashes)).hexdigest(),source_hashes=hashes,
                reference_hashes={f:sha(Path(f)) for f in reference},python=platform.python_version(),
                packages={k:version(k) for k in ("scikit-learn","xgboost","numpy","pandas","pyarrow","scipy","matplotlib","joblib")})


def final_models(dev: pd.DataFrame,x: pd.DataFrame,p: dict,meta: dict,identity: dict) -> tuple:
    """Train once before reservation; recovery uses the persisted, byte-verified estimators."""
    if MODEL_META.exists():
        saved=json_file(MODEL_META)
        if saved["inputs"]!=identity or not MODEL.exists() or sha(MODEL)!=saved["sha256"]:
            raise PermissionError("Final model or training inputs differ from training record")
    else:
        if MANIFEST.exists():
            raise PermissionError("Recovery cannot retrain a model")
        seed=p["seed"]
        models={"dummy":DummyClassifier(strategy="uniform",random_state=seed),
                "logreg":Pipeline([("preprocess",preprocessor(x,True)),("model",LogisticRegression(**meta["logistic"],random_state=seed))]),
                "xgb":Pipeline([("preprocess",preprocessor(x,False)),("model",XGBClassifier(**p["parameters"],random_state=seed))])}
        for estimator in models.values():
            estimator.fit(x,dev.churn)
        buf=BytesIO()
        joblib.dump(models,buf,compress=3)
        atomic(MODEL,buf.getvalue())
        saved=dict(inputs=identity,sha256=sha(MODEL),feature_order=list(x),training_rows=len(dev),seed=seed,
                   xgb=p["parameters"],logreg=meta["logistic"],dummy="uniform",round_rule="median of fold best iterations plus one")
        atomic(MODEL_META,encoded(saved))
    models=joblib.load(MODEL)
    tree=models["xgb"].named_steps["model"]
    if tree.get_booster().num_boosted_rounds()!=p["parameters"]["n_estimators"] or list(models["xgb"].feature_names_in_)!=p["features"]:
        raise ValueError("Saved final model disagrees with policy")
    return models,saved


def figures(scores: pd.DataFrame, result: dict, p: dict) -> list:
    """ROC, descriptive gains and frozen-depth conditional profit charts."""
    roc,ax=plt.subplots()
    for name in SCORES:
        fpr,tpr,_=roc_curve(scores.churn,scores["score_"+name])
        ax.plot(fpr,tpr,label=name)
    ax.set(title="Held-out churn discrimination",xlabel="False positive rate",ylabel="True positive rate")
    ax.legend()
    gains,ax=plt.subplots()
    for label,g in result["targeting"].groupby("prevalence"):
        ax.plot(g.depth*100,g.capture*100,marker="o",label=f"Assumed prevalence {g.pi.iloc[0]:.1%}")
    ax.plot([0,20],[0,20],"--",color="gray",label="Random contact")
    ax.axvline(p["depth"]*100,color="black",lw=1,ls=":")
    ax.set(title="Frozen risk × revenue ranking",xlabel="Subscriber population contacted (%)",ylabel="Estimated churners captured (%)")
    ax.legend()
    profit,ax=plt.subplots()
    g=result["profit"].query("offer=='conditional'")
    for name,rows in g.groupby("scenario"):
        s=rows.sort_values("pi")
        ax.plot(s.pi*100,s.profit_usd/1000,marker="o",label=name)
    ax.axhline(0,color="black",lw=1)
    ax.set(title="Conditional profit at the frozen 6% depth",xlabel="Assumed churn prevalence (%)",
           ylabel="USD thousands per campaign per 100,000 subscribers")
    ax.legend(title="Assumed economics")
    for fig in (roc,gains,profit):
        fig.tight_layout()
    return [roc,gains,profit]


def evaluate_once(frame: pd.DataFrame, models: dict, p: dict, calibrator: object,
                  oof: pd.DataFrame,dev: pd.DataFrame,grid: pd.DataFrame) -> tuple:
    """Score fitted models once and produce aggregates; all comparators are development-derived."""
    x=engineer(frame)
    if list(x)!=p["features"]:
        raise ValueError("Holdout feature schema mismatch")
    tree=models["xgb"]
    margin=tree.named_steps["model"].predict(tree.named_steps["preprocess"].transform(x),output_margin=True)
    scores=pd.DataFrame({"churn":frame.churn,"score_xgb":margin,"score_dummy":models["dummy"].predict_proba(x)[:,1],
                         "score_logreg":models["logreg"].decision_function(x)})
    estimates,lo,hi=auc_intervals(scores,p["seed"])
    comp=pd.DataFrame(p["model_selection"]).set_index("model")
    rows=[dict(model=m,dev_auc=comp.loc[m,"roc_auc"],dev_lo=comp.loc[m,"auc_lo"],dev_hi=comp.loc[m,"auc_hi"],
               test_auc=estimates[i],test_lo=lo[i],test_hi=hi[i],test_minus_dev=estimates[i]-comp.loc[m,"roc_auc"])
          for i,m in enumerate(SCORES)]
    cuts=np.quantile(oof.score_xgb,np.arange(1,10)/10).tolist()
    value_cuts=np.unique(dev.avg3rev.dropna().quantile([.25,.5,.75])).tolist()
    result=replay(frame,calibrator.predict(margin),margin,p,cuts,value_cuts)
    result["model_comparison"]=pd.DataFrame(rows)
    result["profit"]=result["profit"].merge(grid[["pi","scenario","offer","profit_usd","roi"]].rename(
        columns={"profit_usd":"dev_profit_usd","roi":"dev_roi"}),on=["pi","scenario","offer"],validate="one_to_one")
    result["profit"]["test_minus_dev_usd"]=result["profit"].profit_usd-result["profit"].dev_profit_usd
    details=dict(rows=len(frame),class_counts={str(k):int(v) for k,v in frame.churn.value_counts().items()},
                 observed_sample_rate=float(frame.churn.mean()),risk_cuts=cuts,value_cuts=value_cuts,
                 threshold="No binary classification threshold was frozen; accuracy and confusion matrices omitted.",
                 weighting="Frozen development rho for both score correction and class weights; normalize to holdout weighted mass. Capture and lift use the resulting weighted overall incidence.",
                 intervals="AUC percentile intervals use 1,000 paired within-class resamples, seed 42. Segment AUC intervals are pointwise DeLong, minimum 30 in each class.",
                 financial_interpretation="Conditional model projections for one campaign. Outcome check substitutes observed class-weighted churn and value. Intervention effects, claim rates, contribution horizon and costs remain assumptions.")
    return result,figures(scores,result,p),details


def saved_report() -> dict:
    """Return immutable completed evidence without loading any customer data."""
    state=json_file(MANIFEST)
    if state["status"]!="completed":
        raise PermissionError("Evaluation incomplete")
    for path,digest in state["outputs"].items():
        if sha(Path(path))!=digest:
            raise PermissionError(f"Completed output changed: {path}")
    return json_file(REPORT)


def run_m5() -> dict:
    """Reserve exactly once under OS lock, or display completed evidence without scoring."""
    with exclusive(MANIFEST.with_suffix(".lock")):
        if MANIFEST.exists() and json_file(MANIFEST)["status"]=="completed":
            return saved_report()
        cfg=load_config()
        outputs=[REPORT,*[Path(cfg["paths"]["tables_dir"])/(name+".csv") for name in TABLES.values()],
                 *[Path(cfg["paths"]["figures_dir"])/(name+".png") for name in FIGS]]
        if not MANIFEST.exists() and any(f.exists() for f in outputs):
            raise PermissionError("Unmanifested M5 outputs exist; refusing test access")
        p,dev,x,oof,meta,calibrator,grid,held=preflight()
        identity=input_identity(p,dev)
        models,training=final_models(dev,x,p,meta,identity)
        identity=identity|{"final_model":training["sha256"],"training_metadata":sha(MODEL_META)}
        record_verified_freeze(POLICY,REGISTER)
        with read_window(MANIFEST,identity) as state:
            frame=load_partition("test",allow_test=True)
        check_membership(frame.Customer_ID,set(dev.Customer_ID),held)
        result,charts,details=evaluate_once(frame,models,p,calibrator,oof,dev,grid)
        with TemporaryDirectory() as tmp:
            staging=cfg|{"paths":cfg["paths"]|{"tables_dir":tmp,"figures_dir":tmp}}
            for key,name in TABLES.items():
                local=viz.save_table(name,result[key],staging,float_format="%.12g")
                atomic(Path(cfg["paths"]["tables_dir"])/local.name,local.read_bytes())
            for name,chart in zip(FIGS,charts):
                local=viz.save_fig(name,chart,staging)
                atomic(Path(cfg["paths"]["figures_dir"])/local.name,local.read_bytes())
        report=dict(**details,policy_sha256=POLICY_SHA,training=training,
                    tables={k:json.loads(v.to_json(orient="records",double_precision=12)) for k,v in result.items()},
                    figures=[str(f.as_posix()) for f in outputs[-3:]],started_utc=state["started_utc"])
        atomic(REPORT,encoded(report))
        state.update(status="completed",completed_utc=timestamp(),
                     outputs={f.as_posix():sha(f) for f in [*outputs,MODEL,MODEL_META]})
        atomic(MANIFEST,encoded(state),replace=True)
        return saved_report()
