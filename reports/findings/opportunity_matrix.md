# Gate 2 opportunity evidence

Observed development odds ratios with Woolf 95% intervals. All customer shares, revenue shares, rates and dollars are Model-based under the Assumed pi in each row. Dollar units assume USD per month (A7). At-risk dollars per 100,000 equal 100,000 × pi × Observed mean revenue contribution among churners with recorded revenue, assigning zero contribution outside the identified scope. Missing scope stays unclassified; shares use the full population. ORs and rates compare known members and known nonmembers. Blank comparisons for whole-population scopes have no complement. These amounts measure exposure; pilot effects and costs are unknown. O4/O6 cutoffs use Assumed base pi 0.018 and are held fixed across scenarios. O2 uses an Assumed one-year cutoff. O6 scope uses the current proxy outcome, so it cannot serve as a prospective list. O1/O7 have the same addressable base.

| id | scope | pi | customer_share | unknown_scope_share | revenue_share | or | or_lo | or_hi | group_rate | rest_rate | monthly_usd_at_risk_per_100k | target_and_timing | limitation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O1 | all subscribers | 0.009 | 1.0 | 0.0 | 1.0 | — | — | — | 0.009 | — | 52483.45718 | churn; assumed post-snapshot A5 | OOF discrimination and offer response pending |
| O1 | all subscribers | 0.018 | 1.0 | 0.0 | 1.0 | — | — | — | 0.018 | — | 104966.91437 | churn; assumed post-snapshot A5 | OOF discrimination and offer response pending |
| O1 | all subscribers | 0.027 | 1.0 | 0.0 | 1.0 | — | — | — | 0.027 | — | 157450.37155 | churn; assumed post-snapshot A5 | OOF discrimination and offer response pending |
| O2 | eqpdays > 365 | 0.009 | 0.40528 | 2e-05 | 0.34342 | 1.47952 | 1.4387 | 1.5215 | 0.01113 | 0.00755 | 22545.55429 | churn; assumed post-snapshot A5 | E6 adjusted association; subsidy unknown |
| O2 | eqpdays > 365 | 0.018 | 0.40615 | 2e-05 | 0.34419 | 1.47952 | 1.4387 | 1.5215 | 0.02221 | 0.01512 | 45091.10857 | churn; assumed post-snapshot A5 | E6 adjusted association; subsidy unknown |
| O2 | eqpdays > 365 | 0.027 | 0.40702 | 2e-05 | 0.34496 | 1.47952 | 1.4387 | 1.5215 | 0.03324 | 0.02271 | 67636.66286 | churn; assumed post-snapshot A5 | E6 adjusted association; subsidy unknown |
| O3 | ovrrev_Mean > 0 | 0.009 | 0.56731 | 0.00228 | 0.68101 | 1.04028 | 1.01148 | 1.0699 | 0.00913 | 0.00878 | 36801.7392 | churn; assumed post-snapshot A5 | E11; foregone overage revenue |
| O3 | ovrrev_Mean > 0 | 0.018 | 0.56738 | 0.00231 | 0.68119 | 1.04028 | 1.01148 | 1.0699 | 0.01825 | 0.01755 | 73603.4784 | churn; assumed post-snapshot A5 | E11; foregone overage revenue |
| O3 | ovrrev_Mean > 0 | 0.027 | 0.56745 | 0.00233 | 0.68137 | 1.04028 | 1.01148 | 1.0699 | 0.02737 | 0.02634 | 110405.2176 | churn; assumed post-snapshot A5 | E11; foregone overage revenue |
| O4 | failure ratio > 0.13883 | 0.009 | 0.09285 | 0.06987 | 0.08799 | 1.22399 | 1.16841 | 1.28222 | 0.01046 | 0.00856 | 5288.28316 | churn by area; assumed post-snapshot A5 | E9/E12; intervention cost and ownership unknown |
| O4 | failure ratio > 0.13883 | 0.018 | 0.09299 | 0.07011 | 0.0881 | 1.22399 | 1.16841 | 1.28222 | 0.02089 | 0.01713 | 10576.56632 | churn by area; assumed post-snapshot A5 | E9/E12; intervention cost and ownership unknown |
| O4 | failure ratio > 0.13883 | 0.027 | 0.09312 | 0.07034 | 0.08821 | 1.22399 | 1.16841 | 1.28222 | 0.03129 | 0.02571 | 15864.84947 | churn by area; assumed post-snapshot A5 | E9/E12; intervention cost and ownership unknown |
| O5 | custcare_Mean > 0 | 0.009 | 0.46663 | 0.0 | 0.55737 | 0.82251 | 0.79985 | 0.84581 | 0.00808 | 0.00981 | 26872.51221 | churn; assumed post-snapshot A5 | E10; care demand may reflect other factors |
| O5 | custcare_Mean > 0 | 0.018 | 0.4662 | 0.0 | 0.55697 | 0.82251 | 0.79985 | 0.84581 | 0.01617 | 0.0196 | 53745.02441 | churn; assumed post-snapshot A5 | E10; care demand may reflect other factors |
| O5 | custcare_Mean > 0 | 0.027 | 0.46576 | 0.0 | 0.55656 | 0.82251 | 0.79985 | 0.84581 | 0.02428 | 0.02937 | 80617.53662 | churn; assumed post-snapshot A5 | E10; care demand may reflect other factors |
| O6 | change_rev <= -26.812 | 0.009 | 0.09946 | 0.00435 | 0.17866 | 1.13918 | 1.08873 | 1.19196 | 0.01001 | 0.00879 | 10188.08242 | future decline unavailable; existing change window unknown | E8; earlier-only measurement unavailable |
| O6 | change_rev <= -26.812 | 0.018 | 0.09956 | 0.00443 | 0.1788 | 1.13918 | 1.08873 | 1.19196 | 0.01999 | 0.01759 | 20376.16484 | future decline unavailable; existing change window unknown | E8; earlier-only measurement unavailable |
| O6 | change_rev <= -26.812 | 0.027 | 0.09966 | 0.00452 | 0.17894 | 1.13918 | 1.08873 | 1.19196 | 0.02996 | 0.02639 | 30564.24726 | future decline unavailable; existing change window unknown | E8; earlier-only measurement unavailable |
| O7 | all subscribers | 0.009 | 1.0 | 0.0 | 1.0 | — | — | — | 0.009 | — | 52483.45718 | clustering; no post-snapshot target | E2; segment stability untested |
| O7 | all subscribers | 0.018 | 1.0 | 0.0 | 1.0 | — | — | — | 0.018 | — | 104966.91437 | clustering; no post-snapshot target | E2; segment stability untested |
| O7 | all subscribers | 0.027 | 1.0 | 0.0 | 1.0 | — | — | — | 0.027 | — | 157450.37155 | clustering; no post-snapshot target | E2; segment stability untested |

## Unscored decision sheet

Assumed weights in percent: financial potential 25, evidence strength 20, actionability 20, R3 model fit 15, external support 10, delivery risk (inverse) 10. Score each criterion 1–5 and cite evidence for each cell. weight_sensitivity moves each weight up and down 10 percentage points and redistributes the balance proportionally.

| id | financial potential | evidence strength | actionability | R3 model fit | external support | delivery risk (inverse) | evidence_ids_per_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| O1 |  |  |  |  |  |  |  |
| O2 |  |  |  |  |  |  |  |
| O3 |  |  |  |  |  |  |  |
| O4 |  |  |  |  |  |  |  |
| O5 |  |  |  |  |  |  |  |
| O6 |  |  |  |  |  |  |  |
| O7 |  |  |  |  |  |  |  |

## Kill criteria

No defensible model; impact cannot be quantified even under stated assumptions; or the client controls no lever.
