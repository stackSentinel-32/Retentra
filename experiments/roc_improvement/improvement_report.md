# Can Retentra reproduce 0.6955 on development data?

The largest pooled OOF AUC was 0.64975. The verified M3 reference was 0.64642. The friend's 0.6955 was not reproduced under the common-customer, timing-controlled protocol. Their exact split, feature construction and remaining learner settings were unavailable. This study cannot identify the reason for their result.

## DEVELOPMENT-ONLY / EXPLORATORY

| model | mean_fold_auc | pooled_auc | delta | delta_lo | delta_hi | sample_ap | sample_log_loss | sample_brier | capture06 | capture10 | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | 0.646482 | 0.646425 | 0.0 | 0.0 | 0.0 | 0.624176 | 0.658024 | 0.233042 | 0.139672 | 0.210441 | 8.203179 |
| X_base | 0.647272 | 0.647225 | 0.0008 | 0.000118 | 0.001437 | 0.624675 | 0.657664 | 0.23287 | 0.138789 | 0.208499 | 4.760719 |
| L_base | 0.647087 | 0.647051 | 0.000626 | -0.00015 | 0.001377 | 0.624071 | 0.657823 | 0.232938 | 0.136444 | 0.208298 | 3.303025 |
| X_reg_base | 0.647341 | 0.647282 | 0.000857 | 0.000258 | 0.001425 | 0.624885 | 0.657675 | 0.232871 | 0.138386 | 0.210769 | 4.474165 |
| L_reg_base | 0.647322 | 0.647252 | 0.000827 | 0.000112 | 0.001547 | 0.62473 | 0.657812 | 0.232922 | 0.138638 | 0.207869 | 2.728769 |
| X_reg_ABC | 0.649552 | 0.649499 | 0.003075 | 0.001922 | 0.004215 | 0.627022 | 0.656743 | 0.232436 | 0.137755 | 0.212207 | 5.383254 |
| L_reg_ABC | 0.649796 | 0.649753 | 0.003329 | 0.002182 | 0.004553 | 0.626928 | 0.656692 | 0.232404 | 0.138184 | 0.211677 | 3.408666 |
| X_nested_ABC | 0.649318 | 0.649256 | 0.002832 | 0.001672 | 0.00407 | 0.626694 | 0.656894 | 0.2325 | 0.137352 | 0.211551 | 21.424454 |
| L_nested_ABC | 0.649018 | 0.648949 | 0.002524 | 0.001366 | 0.003708 | 0.625816 | 0.657018 | 0.232561 | 0.138033 | 0.209054 | 12.828316 |

X denotes XGBoost and L denotes LightGBM. AP is average precision on the 49.5625% churn research sample; losses, slope and intercept assess native sample probabilities. Capture uses risk ranking at an assumed 1.8% prevalence. The long-form metrics file also reports population-adjusted precision, capture and lift for both depths under 0.9% and 2.7%. These estimates describe risk rankings and do not evaluate any offer or financial policy.

## Where the gain came from

With 14 features and matched learning rate/tree budget, changing from XGBoost to LightGBM changed pooled AUC by -0.00017. Regularization on those same features changed XGBoost by +0.00006 and LightGBM by +0.00020. No additional raw column passed the audit. Expanded-model differences therefore measure new representations of the same nine raw inputs.

| reference | candidate | delta | lo | hi |
| --- | --- | --- | --- | --- |
| X_base | X_A | 6.6e-05 | -0.000704 | 0.000822 |
| X_base | X_B | 0.000291 | -0.000652 | 0.001182 |
| X_base | X_C | 0.000922 | -1e-06 | 0.001924 |
| X_base | X_ABC | 0.00188 | 0.000663 | 0.003099 |
| X_reg_base | X_reg_ABC | 0.002218 | 0.001191 | 0.003333 |
| X_ABC | X_nested_ABC | 0.000152 | -0.000661 | 0.000913 |
| L_base | L_A | 0.000291 | -0.000477 | 0.001087 |
| L_base | L_B | -3.5e-05 | -0.000962 | 0.000972 |
| L_base | L_C | 0.00126 | 0.000313 | 0.002223 |
| L_base | L_ABC | 0.001895 | 0.000739 | 0.003098 |
| L_reg_base | L_reg_ABC | 0.002501 | 0.001403 | 0.003659 |
| L_ABC | L_nested_ABC | 3e-06 | -0.000789 | 0.00077 |
| base | D: excluded, timing unresolved |  |  |  |

A, B and C are separate additions to the 14-column baseline. ABC adds all nine derived columns together. The contributions of overlapping transformations need not add. Nested versus fixed ABC estimates the extra effect of tuning with the feature set held constant.

## Eligible features and timing evidence

Base (14): eqpdays, months, hnd_price, avg3mou, avg3qty, avg3rev, avg6mou, avg6qty, avg6rev, equipment_age_invalid, dev_age_vs_tenure, usage_trend_3v6, contract_window, history6_missing.

A adds tenure_minus_equipment_months, price_times_equipment_years.

B adds delta_mou_3v6, delta_rev_3v6, delta_qty_3v6.

C adds revenue_per_minute_3m, minutes_per_call_3m, revenue_per_minute_6m, minutes_per_call_6m.

A subtracts equipment age in months from service tenure and multiplies price by equipment age in years. B subtracts the overlapping six-month average from the three-month average in each field's original units. C divides monthly revenue by monthly minutes, or monthly minutes by monthly call count, using matching windows. Nonpositive denominators give missing. No call-count-to-minute substitution or learned regional aggregate was used.

The audit reads the official DOCX table and cross-checks the M3 registry. Current equipment and accrued tenure are interpreted relative to observation; the overview supplies no production ingestion timestamp. Previous-three/six-month averages are retrospective. The five proposed mean fields omit a window endpoint, the two change fields omit the focal month's cutoff, and area lacks an as-of date. D therefore has no eligible network or care inputs. Unknown cutoffs establish uncertainty, not confirmed leakage. Development includes 113 negative equipment ages (flagged and masked) and 2,270 missing six-month histories. Three negative six-month revenue averages are retained as recorded; their meaning is unresolved.

## Training and uncertainty

The saved five outer folds have 64,000 training and 16,000 validation customers each. M3 and the two 300-tree references reuse aligned development predictions and timing records from the preceding isolated benchmark. M3 margins match the original row by row. All new runs use fold-local preprocessing, numeric native missing values and no scaling. XGBoost uses histogram trees; LightGBM uses leaf-wise growth and subsample_freq=1. Only learning rate and the 300-tree count were explicitly provided for the friend's models; all other fixed settings are documented experiment choices.

For each expanded-model family, the nested procedure tested a regularized anchor and at most four seeded random configurations per outer fold. Actual trial-fits: 36 across both families and all folds. A stratified 15% inner split chooses the highest inner AUC and boosting round (cap 600, patience 30). Two successive trials without an improvement greater than 0.0005 stop exploration. The chosen setting is refitted on the complete outer-training fold. Seed 42 generates search candidates, seed 42 plus fold controls fitting and inner splits. Four CPU threads, sequential fits, no nested parallelism.

The 1,000 paired within-class customer bootstraps use identical resamples for each contrast. Intervals condition on the fitted predictions, omit refitting variability and are unadjusted for multiple comparisons. Choosing the largest outer result among ablations adds selection optimism; only the nested tuning procedure selects hyperparameters entirely inside each training partition.

## Best observed configurations

X_reg_ABC used 23 features and had mean training AUC 0.67749 versus mean outer-fold AUC 0.64955. Its pooled gain was +0.00307 (paired 95% interval +0.00192 to +0.00421). At assumed 1.8% prevalence its 6% and 10% captures were 13.78% and 21.22%.

Parameters: {"n_estimators": 300, "learning_rate": 0.04, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10, "reg_lambda": 6, "tree_method": "hist", "n_jobs": 4, "eval_metric": "logloss", "reg_alpha": 0.5, "gamma": 0.15}

L_reg_ABC used 23 features and had mean training AUC 0.67423 versus mean outer-fold AUC 0.64980. Its pooled gain was +0.00333 (paired 95% interval +0.00218 to +0.00455). At assumed 1.8% prevalence its 6% and 10% captures were 13.82% and 21.17%.

Parameters: {"objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.04, "n_estimators": 300, "max_depth": 4, "num_leaves": 15, "min_child_samples": 150, "min_child_weight": 5.0, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 6, "n_jobs": 4, "deterministic": true, "force_col_wise": true, "verbosity": -1, "reg_alpha": 0.5}

The gains warrant a limited follow-up on a new independent cohort if the targeting changes matter operationally. They do not justify replacing the submission baseline or using the completed holdout again.

## Reproduction

From the repository root, use the previous benchmark's Python 3.11 environment with LightGBM 4.6.0, src on PYTHONPATH and PYTHONDONTWRITEBYTECODE=1. Run experiments/roc_improvement/study.py then experiments/roc_improvement/report.py. protocol.json records versions, CPU, feature sets and settings. fold_runs.csv records effective trees, training time and parameters; tuning_trials.csv records all inner evaluations. Fit times include inner search where applicable. The OOF parquet contains experimental development scores only.
