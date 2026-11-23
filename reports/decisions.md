# reports/decisions.md — Retentra PoC Decision Register

## Facts

| ID | Statement | Type | Basis |
|----|-----------|------|-------|
| F1 | Client.csv has 50 columns, Record.csv 51; both contain Customer_ID | V | Header inspection |
| F2 | months is in Record.csv, not Client.csv | V | Header inspection |
| F3 | 1:1 merge gives 100,000 customers and 100 columns, no duplicate or orphan IDs | V | To re-verify in M1 |
| F4 | Sample churn about 49.56%; minimum tenure 6 months; area values are US regions | V | To re-verify in M1 |
| F5 | Deadline Nov 28, 11:30 UTC; README and tutorial PDF label the cohort "September" | V | Documents |
| E1 | Tournament calibration sample was balanced; population churn about 1.8% a month; churn measured 31 to 60 days after the snapshot; tenure at least 6 months | E | Lemmens and Croux |
| E2 | Big-three US monthly postpaid churn 0.92% to 1.09% in 3Q 2026 | E | Carrier releases and 10-Q |

## Decision log (approved only)

| ID | Decision | Date | Rationale | Approved by |
|----|----------|------|-----------|-------------|
| O1 | Approve churn-risk targeting and customer retention optimization for development modeling. Target churn in the 31-60-day outcome window specified by the project owner. | 2026-11-22 | Evaluate risk ranking and investigate intervention priorities. Effectiveness requires experimental testing. | Project owner |
| C1 | Adopt. Investigate missingness patterns and consider indicators where justified. | 2026-11-22 | Shared missingness warrants investigation before imputation. | Project owner |
| C2 | Adopt. Preserve unknown and blank categorical codes distinctly until meanings are established. | 2026-11-22 | Code definitions remain unresolved. | Project owner |
| C3 | Adopt. Investigate negative values, flag invalid equipment ages, preserve legitimate signed changes and avoid blanket clipping. | 2026-11-22 | Negative levels and signed changes require different treatment. | Project owner |
| C4 | Adopt. Return missing for derived ratios with zero or missing denominators. | 2026-11-22 | These ratios are undefined. | Project owner |
| C5 | Adopt for review only. Investigate outliers and correlated features without automatic removal. Winsorize only when development evidence justifies it and fit quantiles within training folds. | 2026-11-22 | Preserve observations and prevent validation leakage. | Project owner |
| C6 | Adopt. Verify input measurement windows and exclude features whose prediction-time availability cannot be established. | 2026-11-22 | Predictors must be available at scoring time. | Project owner |

## Proposed decisions

M2 development evidence, pending human review. Intervals below are pointwise 95% intervals.

| Hypothesis | Proposed status | Evidence |
|---|---|---|
| H3 | Supported as a conditional association | E6. Above 365 days, Model-based tenure-adjusted OR 1.57 (1.52 to 1.63). |
| H4 | Association supported; temporal precedence unresolved | E8. Negative change_mou has Observed OR 1.18 (1.15 to 1.22). Source window unknown. |
| H5 | Association supported, direction lower for callers | E10. Positive custcare_Mean has Observed OR 0.82 (0.80 to 0.85). |
| H6 | Weak positive association | E11. Positive ovrrev_Mean has Observed OR 1.04 (1.01 to 1.07). |
| H7 | Association supported for the specified proxy | E9. Highest versus lowest failure-ratio band has Observed OR 1.22 (1.14 to 1.30). |
| H8 | Unresolved | Timing table 10. A5 supplies assumed timing; the overview and dated field windows are unavailable. |

## M3 documentation update (2026-11-22)

The official Company A Dataset Overview confirms churn 31-60 days after observation. The historical M2 inventory and findings describe the evidence available at M2. The current dictionary supersedes that inventory. The overview defines roam_Mean as a count of roaming calls. E3's roaming share and arithmetic residual mix counts and currency and must be excluded from financial interpretation. change_mou and change_rev are described as percentage changes. Their endpoints and scaling in these files remain unresolved. The prior three- and six-month averages are explicitly retrospective. H8 (whether churn is the sole future outcome) remains unresolved.

## Assumption register

| ID | Assumption | Confidence | Verify in | If wrong |
|----|------------|------------|-----------|----------|
| A1 | No further client information | High | n/a | n/a |
| A2 | Company A is a US postpaid carrier | Medium | M2 | Market framing changes |
| A3 | Duke/NCR tournament calibration sample; population churn 1.8% (0.9% to 2.7%) | Medium-high | M1 | Scenarios cover it |
| A4 | One row per customer; files join 1:1 | High | M1 | n/a |
| A5 | _Mean fields precede the snapshot; churn measured 31 to 60 days after | Medium | M2 | Leakage risk |
| A6 | churn may include involuntary churn; no variable identifies it | High | n/a | Some targets unsaveable |
| A7 | Money in USD per month | Medium | M2 | Labels only |
| A8 | Financial inputs from literature or stated assumptions | High | M4 | Wider ranges |
| A9 | Market context is current; the data is likely early 2000s | Pending | Now | Limitation note |
| A10 | Selection into the sample depended only on churn | Medium | Cannot test | Composition and money biased |
| A11 | Within each class, sampling was simple random | Medium | Cannot test | Composition biased |
| A12 | pi refers to the same population, period and churn definition | Medium | n/a | Rates and money shift |
| A13 | Population churn stable over the sampling window | Medium | n/a | Rates shift |
| A14 | Save rate gamma = 0.30 base (0.15 to 0.45) | Low | Pilot | Break-even reported |
| A15 | Claim rate kappa = 0.10 low-leakage, 1.0 unconditional cash | Low | Pilot | Break-even reported |

## Hypotheses

| ID | Hypothesis | Test | Status |
|----|------------|------|--------|
| H1 | Churners were oversampled to about 50% | F4, E1 | Supported |
| H2 | Data comes from the Duke/NCR tournament | F3, F4, E1 | Very likely |
| H3 | Phone age raises churn odds beyond tenure | E6, odds ratio adjusted for tenure | Open |
| H4 | Falling usage precedes churn | E8 | Open |
| H5 | Care calls relate to churn | E10 | Open |
| H6 | Overage payers churn more | E11 | Open |
| H7 | Network failures relate to churn | E9 | Open |
| H8 | churn is the only post-snapshot outcome | M2 time semantics | Open |
| H9 | Driver-matched offers save more than generic offers | Pilot | Pilot only |
| H10 | Low-leakage offers keep the claim rate at or below kappa* | Pilot | Pilot only |

## Open questions

| ID | Question | Resolve in |
|----|----------|------------|
| Q6 | Meaning of recv_sms_Mean, iwylis_vce_Mean | M2 |
| Q7 | Snapshot date and windows of avg3*, avg6*, _Mean | M2 |
| Q8 | Is drop_blk_Mean the sum of its parts? | M2 |
| Q9 | Meaning of U and blank codes in household fields | M2 |
| Q10 | Omnicampus account name for file names | Before M6 |
| Q11 | Share link of the AI chat for the references field | Before submission |

## Policy approval

The M4 development freeze and its proposed hash are recorded below.
*(Human approves by adding: APPROVED_POLICY_SHA256: <hash>)*

## M4 development policy freeze (2026-11-23)

xgb selected from paired OOF discrimination and top-decile capture. Cross-fitted calibration selected none. Base scenario selects risk_value, 6% population depth, conditional offer. Model-estimated one-campaign net contribution is USD 10,393.57 per 100,000 subscribers at assumed pi=0.018. Policy and calibrator hashes, financial assumptions and deployment instructions are in models/policy.json. The freeze records a technical selection for experimental validation.

PROPOSED_POLICY_SHA256: f5228cb21877e6c26e36944bc553d70ef41472ce98bc44038c5dcc1bdf70ee75

## M5 automated freeze verification

FROZEN_POLICY_SHA256: f5228cb21877e6c26e36944bc553d70ef41472ce98bc44038c5dcc1bdf70ee75
