# Data audit

Observed sample, all 100,000 rows. Outcome values excluded at read. 43 fields have missing entries and 106 pairs meet the assumed Jaccard threshold of 0.95. All counts and distributions below and in tables 02–11 are Observed sample quantities.

| total | parts | complete_n | exact_n | beyond_tolerance_n | max_abs_difference |
| --- | --- | --- | --- | --- | --- |
| drop_blk_Mean | drop_vce_Mean + drop_dat_Mean + blck_vce_Mean + blck_dat_Mean | 100000 | 62674 | 0 | 7.000002710810804e-08 |
| attempt_Mean | plcd_vce_Mean + plcd_dat_Mean | 100000 | 88068 | 0 | 6.699999630654929e-07 |
| complete_Mean | comp_vce_Mean + comp_dat_Mean | 100000 | 89344 | 0 | 6.669999947916949e-07 |

## Proposed cleaning rules

- C1. Keep missingness indicators for review; validate shared collection blocks before imputation.
- C2. Keep U and blank codes distinct until their definitions are available.
- C3. Review negative levels against billing and device records; preserve signed changes.
- C4. Mark derived ratios undefined for zero or missing denominators.
- C5. Review extreme values and correlated totals on development data before pruning.
- C6. Require source timing confirmation before operational use of change or aggregate fields.

## Open questions

The dataset overview is missing. Descriptions for every field listed in [the full inventory](data_dictionary.csv) are unknown. Confirm source windows, currency, sentinel meanings, and whether churn is the sole post-snapshot outcome. No records were changed.
