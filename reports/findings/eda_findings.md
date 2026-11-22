# Development findings

Observed sample counts, odds ratios, AUC and rank effects use development customers only (n=80,000, Observed rho=0.495625). All population estimates are Model-based conditional on Assumed pi. Tables 12–31 carry the numerical detail. Sample rate intervals use Wilson limits, transformed at fixed pi and rho; OR intervals use Woolf with a half-cell correction for sampling zeros. Empty comparisons are unidentified. Intervals are pointwise and exploratory. Missing values are separate bands. Quintiles and deciles use the base population weights, except revenue composition which recalculates deciles for each prior. E5 chooses direction and the strongest one-vs-rest nominal level on the same development data, so its rankings can be optimistic. Cliff’s delta uses up to 20,000 seeded observed rows and the selected indicator for nominal fields. H3 regression is an association estimate. No OOF predictions were generated.

**E1. Who are the customers?** NEW YORK CITY AREA is the largest recorded area, with Model-based customer share 11.0% at Assumed pi=0.018. Charts show the five largest levels per field. Decision: Segments to report.

**E2. How concentrated is revenue?** The highest-revenue fifth accounts for Model-based 41.8% of recorded net revenue at Assumed pi=0.018. Decision: Value weighting.

**E3. What is revenue made of?** Across revenue bands, totmrc_Mean represents Model-based 51%–109% of net revenue at Assumed pi=0.018. Residual is an arithmetic balance with unknown composition. Decision: Plan fit.

**E4. Is price aligned with usage?** Model-based weighted Spearman correlation is 0.72; mean customer revenue per positive minute is 0.45 assumed USD at Assumed pi=0.018. Decision: Plan right-sizing.

**E5. Which signals separate churners?** eqpdays has the largest Observed descriptive AUC (0.575); 0 signals reach the Assumed 0.80 screen. Decision: Driver review and leakage screening.

**E6. Does phone age matter?** For eqpdays >365 versus ≤365, the tenure-band-adjusted Model-based OR is 1.57 (95% CI 1.52–1.63). Decision: Upgrade hypothesis.

**E7. When in the lifecycle do customers leave?** At month 12 the Model-based rate is 2.92% at Assumed pi=0.018. Timing around an annual milestone is consistent with a contract end; contract dates are unavailable. Decision: Lifecycle timing.

**E8. Does falling usage precede churn?** falling_usage, 1.0 versus 0.0: Observed OR 1.18 (95% CI 1.15–1.22); Model-based rate 1.92% at Assumed pi=0.018. The change window is unverified. Decision: Early-warning hypothesis.

**E9. Does network quality relate to churn?** failure_ratio, (0.139, inf] versus (-inf, 0.0183]: Observed OR 1.22 (95% CI 1.14–1.30); Model-based rate 2.09% at Assumed pi=0.018. Decision: Network investigation.

**E10. Do care calls relate to churn?** custcare_Mean, 1.0 versus 0.0: Observed OR 0.82 (95% CI 0.80–0.85); Model-based rate 1.62% at Assumed pi=0.018. Decision: Care trigger.

**E11. Do overage payers churn more?** ovrrev_Mean, 1.0 versus 0.0: Observed OR 1.04 (95% CI 1.01–1.07); Model-based rate 1.82% at Assumed pi=0.018. Decision: Plan migration.

**E12. Do areas differ?** Model-based area rates span 1.56%–2.33% at Assumed pi=0.018; Observed chi-square 197.7 on 18 df. Decision: Regional focus.

**E13. How does credit class relate to churn?** crclscod, AA versus A: Observed OR 0.95 (95% CI 0.92–0.99); Model-based rate 1.87% at Assumed pi=0.018. Descriptive only; credit is excluded from targeting. Decision: Descriptive review only; no credit-based treatment.

**E14. Which features are redundant?** Observed pairwise Spearman correlations yield 15 multi-feature components at Assumed |r| ≥0.95; the largest has 5 features. Decision: Feature-pruning review.

**E15. What looks wrong?** Observed development records include 113 negative eqpdays values. Signed changes are retained separately from level-field review candidates. Decision: Proposed cleaning rules.

## Top ten observed single-signal AUCs

| column | auc | direction | cliffs_delta | observed_n | leakage_flag |
| --- | --- | --- | --- | --- | --- |
| eqpdays | 0.5747 | value higher | 0.1519 | 79999 | False |
| hnd_price | 0.5592 | value lower | -0.127 | 79304 | False |
| totmrc_Mean | 0.5421 | value lower | -0.0834 | 79707 | False |
| mou_opkv_Mean | 0.5415 | value lower | -0.0816 | 80000 | False |
| mou_cvce_Mean | 0.5406 | value lower | -0.0851 | 80000 | False |
| mou_Mean | 0.5395 | value lower | -0.0892 | 79707 | False |
| iwylis_vce_Mean | 0.5363 | value lower | -0.0717 | 80000 | False |
| mouiwylisv_Mean | 0.5358 | value lower | -0.069 | 80000 | False |
| complete_Mean | 0.5355 | value lower | -0.0768 | 80000 | False |
| comp_vce_Mean | 0.5354 | value lower | -0.0766 | 80000 | False |

## Proposed cleaning rules

- C1. Keep missingness indicators for review; validate shared collection blocks before imputation.
- C2. Keep U and blank codes distinct until their definitions are available.
- C3. Review negative levels against billing and device records; preserve signed changes.
- C4. Mark derived ratios undefined for zero or missing denominators.
- C5. Review extreme values and correlated totals on development data before pruning.
- C6. Require source timing confirmation before operational use of change or aggregate fields.
