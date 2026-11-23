"""Generate the research report from the saved development-only evidence."""
import json
from pathlib import Path
import pandas as pd
from telecom_poc.m2_outputs import markdown

out=Path(__file__).resolve().parent
def render():
    """Rebuild the report without fitting estimators."""
    scores=pd.read_csv(out/"benchmark_results.csv").set_index("model")
    target=pd.read_csv(out/"oof_candidate_metrics.csv").query("pi==.018").set_index("model")
    abl=pd.read_csv(out/"feature_ablation.csv")
    trials=pd.read_csv(out/"tuning_trials.csv")
    proto=json.loads((out/"protocol.json").read_text())
    selected=[scores.filter(regex="^"+fam+"_",axis=0).pooled_auc.idxmax() for fam in ["X","L"]]
    key=["M3","X_base","L_base","X_reg_base","L_reg_base",*selected,"X_nested_ABC","L_nested_ABC"]
    table=scores.join(target[["capture06","capture10"]]).loc[list(dict.fromkeys(key))]
    report=["# Can Retentra reproduce 0.6955 on development data?",
        f"The largest pooled OOF AUC was {scores.pooled_auc.max():.5f}. The verified M3 reference was {scores.loc['M3','pooled_auc']:.5f}. The friend's 0.6955 was not reproduced under the common-customer, timing-controlled protocol. Their exact split, feature construction and remaining learner settings were unavailable. This study cannot identify the reason for their result.",
        "## DEVELOPMENT-ONLY / EXPLORATORY",
        markdown(table[['mean_fold_auc','pooled_auc','delta','delta_lo','delta_hi','sample_ap','sample_log_loss','sample_brier','capture06','capture10','seconds']].round(6).reset_index()),
        "X denotes XGBoost and L denotes LightGBM. AP is average precision on the 49.5625% churn research sample; losses, slope and intercept assess native sample probabilities. Capture uses risk ranking at an assumed 1.8% prevalence. The long-form metrics file also reports population-adjusted precision, capture and lift for both depths under 0.9% and 2.7%. These estimates describe risk rankings and do not evaluate any offer or financial policy.",
        "## Where the gain came from",
        f"With 14 features and matched learning rate/tree budget, changing from XGBoost to LightGBM changed pooled AUC by {scores.loc['L_base','pooled_auc']-scores.loc['X_base','pooled_auc']:+.5f}. Regularization on those same features changed XGBoost by {scores.loc['X_reg_base','pooled_auc']-scores.loc['X_base','pooled_auc']:+.5f} and LightGBM by {scores.loc['L_reg_base','pooled_auc']-scores.loc['L_base','pooled_auc']:+.5f}. No additional raw column passed the audit. Expanded-model differences therefore measure new representations of the same nine raw inputs.",
        markdown(abl.round(6).fillna('').reset_index(drop=True)),
        "A, B and C are separate additions to the 14-column baseline. ABC adds all nine derived columns together. The contributions of overlapping transformations need not add. Nested versus fixed ABC estimates the extra effect of tuning with the feature set held constant.",
        "## Eligible features and timing evidence",
        "Base (14): "+", ".join(proto['features']['base'])+".",
        *[g+" adds "+", ".join(c for c in proto['features'][g] if c not in proto['features']['base'])+"." for g in "ABC"],
        "A subtracts equipment age in months from service tenure and multiplies price by equipment age in years. B subtracts the overlapping six-month average from the three-month average in each field's original units. C divides monthly revenue by monthly minutes, or monthly minutes by monthly call count, using matching windows. Nonpositive denominators give missing. No call-count-to-minute substitution or learned regional aggregate was used.",
        "The audit reads the official DOCX table and cross-checks the M3 registry. Current equipment and accrued tenure are interpreted relative to observation; the overview supplies no production ingestion timestamp. Previous-three/six-month averages are retrospective. The five proposed mean fields omit a window endpoint, the two change fields omit the focal month's cutoff, and area lacks an as-of date. D therefore has no eligible network or care inputs. Unknown cutoffs establish uncertainty, not confirmed leakage. Development includes 113 negative equipment ages (flagged and masked) and 2,270 missing six-month histories. Three negative six-month revenue averages are retained as recorded; their meaning is unresolved.",
        "## Training and uncertainty",
        "The saved five outer folds have 64,000 training and 16,000 validation customers each. M3 and the two 300-tree references reuse aligned development predictions and timing records from the preceding isolated benchmark. M3 margins match the original row by row. All new runs use fold-local preprocessing, numeric native missing values and no scaling. XGBoost uses histogram trees; LightGBM uses leaf-wise growth and subsample_freq=1. Only learning rate and the 300-tree count were explicitly provided for the friend's models; all other fixed settings are documented experiment choices.",
        f"For each expanded-model family, the nested procedure tested a regularized anchor and at most four seeded random configurations per outer fold. Actual trial-fits: {len(trials)} across both families and all folds. A stratified 15% inner split chooses the highest inner AUC and boosting round (cap 600, patience 30). Two successive trials without an improvement greater than 0.0005 stop exploration. The chosen setting is refitted on the complete outer-training fold. Seed 42 generates search candidates, seed 42 plus fold controls fitting and inner splits. Four CPU threads, sequential fits, no nested parallelism.",
        "The 1,000 paired within-class customer bootstraps use identical resamples for each contrast. Intervals condition on the fitted predictions, omit refitting variability and are unadjusted for multiple comparisons. Choosing the largest outer result among ablations adds selection optimism; only the nested tuning procedure selects hyperparameters entirely inside each training partition.",
        "## Best observed configurations"]
    details=pd.read_csv(out/"fold_runs.csv")
    for name in selected:
        r=scores.loc[name]
        t=target.loc[name]
        ds=details.query("model==@name")
        report.append(f"{name} used {int(r.n_features)} features and had mean training AUC {r.mean_train_auc:.5f} versus mean outer-fold AUC {r.mean_fold_auc:.5f}. Its pooled gain was {r.delta:+.5f} (paired 95% interval {r.delta_lo:+.5f} to {r.delta_hi:+.5f}). At assumed 1.8% prevalence its 6% and 10% captures were {t.capture06:.2%} and {t.capture10:.2%}.")
        if ds.params.nunique()==1:
            report.append('Parameters: '+str(ds.params.iloc[0]))
        else:
            report.append("Per-fold selected parameters and effective tree counts appear in fold_runs.csv; no single final model was fitted.")
    report+=["The gains warrant a limited follow-up on a new independent cohort if the targeting changes matter operationally. They do not justify replacing the submission baseline or using the completed holdout again.",
             "## Reproduction",
             "From the repository root, use the previous benchmark's Python 3.11 environment with LightGBM 4.6.0, src on PYTHONPATH and PYTHONDONTWRITEBYTECODE=1. Run experiments/roc_improvement/study.py then experiments/roc_improvement/report.py. protocol.json records versions, CPU, feature sets and settings. fold_runs.csv records effective trees, training time and parameters; tuning_trials.csv records all inner evaluations. Fit times include inner search where applicable. The OOF parquet contains experimental development scores only."]
    (out/"improvement_report.md").write_text("\n\n".join(report)+"\n",encoding="utf8")
if __name__=="__main__":
    render()
