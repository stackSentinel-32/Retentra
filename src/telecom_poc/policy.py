"""M4 development policy, evidence and deployment contract."""
from dataclasses import asdict, replace
from io import BytesIO
import json
import hashlib
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from telecom_poc.business import SCENARIOS, N, economics, pilot_design, policy_grid, select_policy
from telecom_poc.calibration import assess_calibration
from telecom_poc.config import load_config, config_hash
from telecom_poc.evaluate import validate_oof
from telecom_poc.interpret import explain
from telecom_poc.m2_outputs import table, figure, publish
from telecom_poc.split import load_partition


def digest(path: str) -> str:
    """SHA-256 of the stored file bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(data: dict) -> bytes:
    return json.dumps(data,sort_keys=True,indent=2,allow_nan=False).encode()


def load_evidence() -> tuple:
    """Validate M3 folds, metrics, raw margins, feature context and development membership."""
    cfg = load_config()
    dev = load_partition("dev",cfg)
    oof = pd.read_parquet("data/processed/oof_predictions.parquet")
    folds_path = cfg["split"]["folds_file"]
    meta = json.loads(Path("reports/metrics/m3_metadata.json").read_bytes())
    folds = pd.DataFrame(json.loads(Path(folds_path).read_bytes())["assignments"])
    frozen = json.loads(Path(cfg["split"]["holdout_file"]).read_bytes())
    if (config_hash(cfg)!=meta["config_sha256"] or digest(folds_path)!=meta["fold_sha256"]
            or not folds.Customer_ID.equals(dev.Customer_ID)
            or not set(oof.Customer_ID).isdisjoint(frozen["holdout_ids"])):
        raise ValueError("M3 lineage mismatch")
    validate_oof(oof,dev,folds.fold.values)
    cv = pd.read_csv("reports/metrics/cv_results.csv")
    base = cfg["sampling"]["population_base_rate"]["base"]
    comparison = cv[(cv.pi==base)&(cv.depth==.1)].set_index("model")
    for m in comparison.index:
        np.testing.assert_allclose(roc_auc_score(dev.churn,oof["score_"+m]),comparison.loc[m,"roc_auc"],atol=1e-8)
    # Simpler benchmark has priority unless XGB improves both paired AUC and capture.
    delta = meta["paired_auc"]
    winner = ("xgb" if delta["lo"]>0 and comparison.loc["xgb","capture"]>comparison.loc["logreg","capture"]
              else "logreg")
    if comparison.loc[winner,"roc_auc"]<=comparison.loc["dummy","roc_auc"]:
        raise ValueError("No valid candidate beats the dummy baseline")
    return cfg,dev,oof,meta,comparison,winner,frozen["id_list_sha256"]


def sensitivity(winner: pd.Series, scenarios: pd.DataFrame) -> pd.DataFrame:
    """One-at-a-time changes at fixed policy and the corresponding population depth."""
    base = SCENARIOS["base"]
    rows = []
    for name,field,values in [
        ("incentive USD","incentive",(5,15,30)),("fixed campaign USD","fixed",(0,2500,10000)),
        ("contribution margin fraction","margin",(.2,.4,.6)),("incremental save fraction","gamma",(.15,.30,.45)),
        ("loyal claim fraction","loyal_claim",(0,.10,.30,1))]:
        for value in values:
            s = replace(base,**{field:value})
            out = economics(winner.contacted,winner.beta,winner.revenue_per_case*s.months*s.margin,s,winner.offer)
            rows.append((name,value,out["profit_usd"]))
    for r in scenarios.query("scenario=='base'").itertuples():
        rows.append(("population prevalence",r.pi,r.profit_usd))
    return pd.DataFrame(rows,columns=["changed_input","value","profit_usd"])


def freeze_record(sha: str, model: str, method: str, chosen: pd.Series) -> None:
    """Record only a proposed hash. Preserve the separate human approval/test gate."""
    p = Path("reports/decisions.md")
    original = p.read_bytes()
    line = "PROPOSED_POLICY_SHA256: "+sha
    if line in original.decode("utf8").splitlines():
        return
    if any(s.startswith(("PROPOSED_POLICY_SHA256:","APPROVED_POLICY_SHA256:")) for s in original.decode("utf8").splitlines()):
        raise ValueError("Existing policy register entry differs")
    note = (f"\n## M4 development policy freeze (2026-11-23)\n\n{model} selected from paired OOF discrimination and top-decile capture. "
            f"Cross-fitted calibration selected {method}. Base scenario selects {chosen.strategy}, {chosen.depth:.0%} "
            f"population depth, {chosen.offer} offer. Model-estimated one-campaign net contribution is "
            f"USD {chosen.profit_usd:,.2f} per 100,000 subscribers at assumed pi={chosen.pi}. "
            "Policy and calibrator hashes, financial assumptions and deployment instructions are in models/policy.json. "
            "The freeze records a technical selection for experimental validation.\n\n"+line+"\n")
    with p.open("ab") as f:
        f.write(note.encode())


def run_m4() -> dict:
    """Execute development-only calibration, interpretation, strategy evaluation and freeze."""
    cfg,dev,oof,meta,comparison,model,split_sha = load_evidence()
    priors = cfg["sampling"]["population_base_rate"]
    base = priors["base"]
    fitted,p_sample,diag,reliability = assess_calibration(oof,model,cfg)
    blob = BytesIO()
    joblib.dump(fitted,blob,compress=3)
    publish(Path("models/calibrator.joblib"),blob.getvalue())
    cal = dict(method=fitted.method,rho=float(dev.churn.mean()),folds=5,selection="Require configured joint slope and intercept bounds on sample and all population scenarios; minimize mean scenario Brier among passing methods; otherwise use cross-fitted score-decile rates.",
               limitations="Weighted population diagnostics simulate assumed class priors using sample outcomes. They do not validate contemporary prevalence. Base-model OOF fits overlap across folds.",
               criteria=cfg["calibration"],diagnostics=diag.to_dict("records"))
    publish(Path("reports/metrics/calibration.json"),encode(cal))
    table("tbl_42_calibration_reliability",reliability)
    fig,axes = plt.subplots(1,2,figsize=(9,4))
    for ax,scale in zip(axes,["sample","base"]):
        sub = reliability[reliability.scale==scale]
        for name,g in sub.groupby("method"):
            ax.plot(g.predicted,g.observed,marker=".",label=name)
        hi = sub[["predicted","observed"]].to_numpy().max()
        ax.plot([0,hi],[0,hi],"k--",lw=1)
        ax.set(title=f"{scale} | prior {sub.pi.iloc[0]:.3%}",xlabel="Mean estimated probability",ylabel="Weighted observed fraction")
    axes[0].legend(fontsize=8); fig.tight_layout()
    figure("fig_17_reliability",fig)
    if model=="xgb":
        importance,themes = explain(dev,oof,cfg["project"]["seed"],base)
    else:
        importance = pd.read_csv("reports/tables/tbl_40_logistic_coefficients.csv")
        themes = pd.DataFrame()
    grid_cfg = cfg["policy"]["depth_grid"]
    depths = np.round(np.arange(grid_cfg["min"],grid_cfg["max"]+grid_cfg["step"]/2,grid_cfg["step"]),4)
    grid = policy_grid(dev,p_sample,oof["score_"+model].to_numpy(),priors,depths)
    table("tbl_45_policy_grid",grid,"reports/metrics/policy_oof.csv")
    chosen = select_policy(grid)
    fixed = grid[(grid.strategy==chosen.strategy)&(grid.offer==chosen.offer)&(grid.depth==chosen.depth)]
    table("tbl_46_frozen_scenarios",fixed,"reports/metrics/roi_scenarios.csv")
    sens = sensitivity(chosen,fixed)
    table("tbl_47_sensitivity",sens)
    fig,axes = plt.subplots(1,2,figsize=(11,4.2))
    for (strategy,offer),g in grid.query("prevalence=='base' and scenario=='base'").groupby(["strategy","offer"]):
        axes[0].plot(100*g.depth,g.profit_usd/1000,label=strategy+" "+offer,ls="-" if offer=="conditional" else "--")
    axes[0].axhline(0,color="black",lw=.8)
    axes[0].set(xlabel="Population contacted (%)",ylabel="One-campaign profit (USD thousands)",title="Base assumptions per 100,000 subscribers")
    axes[0].legend(fontsize=7)
    for scenario,g in fixed.groupby("scenario"):
        axes[1].plot(g.pi*100,g.profit_usd/1000,marker="o",label=scenario)
    axes[1].axhline(0,color="black",lw=.8)
    axes[1].set(title=f"Frozen strategy at {chosen.depth:.0%} depth",xlabel="Assumed churn prevalence (%)",ylabel="One-campaign profit (USD thousands)")
    axes[1].legend(); fig.tight_layout()
    figure("fig_19_campaign_profit",fig)
    pilot = pilot_design(chosen.observed_weighted_beta,SCENARIOS["base"].gamma,chosen.depth)
    if chosen.offer=="cash":
        pilot["controls"]="Business as usual versus outreach plus unconditional credit. Record all credit payments."
    ntrees = pd.read_csv("reports/tables/tbl_39_xgb_iterations.csv").best_iteration_zero_based.median()+1
    params = (meta["xgb"]|{"n_estimators":int(ntrees)}) if model=="xgb" else meta["logistic"]
    policy = dict(stage="M4 development freeze",model=model,parameters=params,seed=meta["seed"],features=meta["features"],
        exclusions=cfg["features"],model_selection=comparison.reset_index().to_dict("records"),paired_auc=meta["paired_auc"],
        population_priors_assumed=priors,sample_prior=cal["rho"],calibration=fitted.method,
        strategy=chosen.strategy,depth=float(chosen.depth),offer=chosen.offer,
        campaign_status="pilot only" if chosen.profit_usd>0 else "no rollout; least-loss depth for pilot feasibility",
        capacity="Assumed maximum 30,000 contacts per campaign per 100,000; verify with operations.",
        operational_rule="On an unweighted live cohort contact the top frozen population fraction. For ties use seeded random order independent of labels. In case-control evaluation integrate fractional boundary ties with population weights.",
        rankings={"risk":"raw margin descending","risk_value":"base-prior adjusted risk times nonnegative avg3rev descending; missing revenue assigned zero","device_rule":"eqpdays > 365 first; uniform within ties, missing age outside priority group"},
        offers={"conditional":"General voluntary retention review; incentive paid to incremental saves and loyal claimants only. Simplified billing assumption requires pilot reconciliation.",
                "cash":"Pay every contacted customer including unsaved churners. Model the full face value per contact."},
        constraints="General outreach only. No ethnicity, credit class, individual SHAP routing or inferred contract expiry.",
        deployment="M5 fit M3 preprocessor and selected estimator to all dev rows using frozen parameters and seed. For XGB use output_margin=True; for logistic use decision_function. Pass margins to models/calibrator.joblib predict(), then sampling.adjust_to_prior with frozen rho and scenario pi. In decile fallback predict() returns smoothed sample bin rates. For risk_value priority always use the base prior. Do not refit calibration or select depth on test.",
        assumptions={k:asdict(v) for k,v in SCENARIOS.items()},population_size=N,
        units="One campaign per 100,000; assumed USD. Observed avg3rev is monthly revenue. Assumed constant monthly contribution = nonnegative revenue x margin. Value = contribution x incremental retained months, undiscounted and truncated at that horizon. No terminal value. Fixed/contact/incentive costs incurred once.",
        sources="All finance inputs explicitly assumed. A14 supplies gamma range; A15 supplies base conditional claim rate and cash benchmark. Revenue is observed. Save counts, portfolio value, profit and ROI are model estimates. No Company A ledger or measured treatment effects.",
        selection="Base scenario, maximize expected net contribution among 1-30% and A/B/C rankings with both offers. No-campaign alternative has zero profit and zero cost.",
        pilot=pilot,hashes={"config":config_hash(cfg),"holdout_membership":split_sha,"folds":meta["fold_sha256"],
        "oof":digest("data/processed/oof_predictions.parquet"),"calibrator":digest("models/calibrator.joblib"),
        "overview":meta["overview_sha256"],"m3_metadata":digest("reports/metrics/m3_metadata.json")})
    publish(Path(cfg["policy"]["file"]),encode(policy))
    sha = digest(cfg["policy"]["file"])
    freeze_record(sha,model,fitted.method,chosen)
    return dict(comparison=comparison,diagnostics=diag,calibrator=fitted.method,importance=importance,themes=themes,
                grid=grid,chosen=chosen,fixed=fixed,sensitivity=sens,pilot=pilot,policy=policy,sha=sha)
