"""Gate 2 evidence, without policy or opportunity selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from telecom_poc.eda import weighted_share
from telecom_poc.sampling import population_weights, odds_ratio, implied_rate
from telecom_poc.m2_outputs import table, publish, markdown

WEIGHTS = pd.Series({"financial potential": 25, "evidence strength": 20, "actionability": 20,
                     "R3 model fit": 15, "external support": 10, "delivery risk (inverse)": 10})


def weight_sensitivity(scores: pd.DataFrame) -> pd.DataFrame:
    """Move each criterion by ±10 percentage points; rescale the others proportionally."""
    ratings = scores[WEIGHTS.index]
    if ((ratings < 1) | (ratings > 5)).any().any():
        raise ValueError("Scores must lie between 1 and 5.")
    results = {"base": ratings.mul(WEIGHTS).sum(axis=1, min_count=6) / 100}
    for criterion, base in WEIGHTS.items():
        for move in (-10, 10):
            weights = WEIGHTS * ((100 - base - move) / (100 - base))
            weights[criterion] = base + move
            results[f"{criterion} {move:+}pp"] = ratings.mul(weights).sum(axis=1, min_count=6) / 100
    return pd.DataFrame(results)


def opportunity_evidence(df: pd.DataFrame, priors: dict, base_weights: np.ndarray) -> pd.DataFrame:
    """Use fixed descriptive scopes and compare known members with known nonmembers."""
    failure = df.drop_blk_Mean.div(df.attempt_Mean.where(df.attempt_Mean > 0))
    def scope(x: pd.Series, threshold: float, lower: bool = False) -> pd.Series:
        return (x.le(threshold) if lower else x.gt(threshold)).astype("boolean").mask(x.isna())
    def cut(x: pd.Series, quantile: float) -> float:
        valid = x.notna()
        order = np.argsort(x[valid].to_numpy())
        values = x[valid].to_numpy()[order]
        cw = base_weights[valid][order].cumsum()
        return values[np.searchsorted(cw, quantile * cw[-1])]
    network_cut, decline_cut = cut(failure, .9), cut(df.change_rev, .1)
    all_rows = pd.Series(True, index=df.index)
    groups = [
        ("O1", all_rows, "all subscribers", "churn; assumed post-snapshot A5", "OOF discrimination and offer response pending"),
        ("O2", scope(df.eqpdays, 365), "eqpdays > 365", "churn; assumed post-snapshot A5", "E6 adjusted association; subsidy unknown"),
        ("O3", scope(df.ovrrev_Mean, 0), "ovrrev_Mean > 0", "churn; assumed post-snapshot A5", "E11; foregone overage revenue"),
        ("O4", scope(failure, network_cut), f"failure ratio > {network_cut:.5g}", "churn by area; assumed post-snapshot A5", "E9/E12; intervention cost and ownership unknown"),
        ("O5", scope(df.custcare_Mean, 0), "custcare_Mean > 0", "churn; assumed post-snapshot A5", "E10; care demand may reflect other factors"),
        ("O6", scope(df.change_rev, decline_cut, True), f"change_rev <= {decline_cut:.5g}", "future decline unavailable; existing change window unknown", "E8; earlier-only measurement unavailable"),
        ("O7", all_rows, "all subscribers", "clustering; no post-snapshot target", "E2; segment stability untested")]
    y = df.churn
    rho = y.mean()
    rev = df.rev_Mean
    rows = []
    for oid, mask, definition, target, limitation in groups:
        inside = mask.fillna(False)
        outside = (~mask).fillna(False)
        a, c = y[inside].sum(), y[outside].sum()
        ratio = odds_ratio([[a, inside.sum()-a], [c, outside.sum()-c]])
        for pi in priors.values():
            w = population_weights(y, pi, rho)
            rest = implied_rate(y[outside].mean(), pi, rho)
            rate = implied_rate(y[inside].mean(), pi, rho)
            # Revenue estimand uses observed-revenue customers; no zero imputation.
            cases = y.eq(1) & rev.notna()
            risk = 100000 * pi * rev[cases & inside].sum() / cases.sum()
            rows.append((oid, definition, pi, weighted_share(inside, w), weighted_share(mask.isna(), w),
                         (w[inside]*rev[inside]).sum()/(w*rev).sum(), *ratio, rate, rest, risk, target, limitation))
    frame = pd.DataFrame(rows, columns=["id", "scope", "pi", "customer_share", "unknown_scope_share", "revenue_share",
                    "or", "or_lo", "or_hi", "group_rate", "rest_rate", "monthly_usd_at_risk_per_100k", "target_and_timing", "limitation"])
    table("tbl_35_opportunities", frame)
    blank = pd.DataFrame(index=[g[0] for g in groups], columns=WEIGHTS.index, dtype=float)
    sheet = blank.rename_axis("id").reset_index()
    sheet["evidence_ids_per_score"] = ""
    table("tbl_36_scoring", sheet)
    report = ("# Gate 2 opportunity evidence\n\nObserved development odds ratios with Woolf 95% intervals. "
              "All customer shares, revenue shares, rates and dollars are Model-based under the Assumed pi in each row. "
              "Dollar units assume USD per month (A7). At-risk dollars per 100,000 equal 100,000 × pi × Observed mean revenue contribution "
              "among churners with recorded revenue, assigning zero contribution outside the identified scope. "
              "Missing scope stays unclassified; shares use the full population. ORs and rates compare known members and known nonmembers. "
              "Blank comparisons for whole-population scopes have no complement. These amounts measure exposure; pilot effects and costs are unknown. "
              "O4/O6 cutoffs use Assumed base pi 0.018 and are held fixed across scenarios. O2 uses an Assumed one-year cutoff. "
              "O6 scope uses the current proxy outcome, so it cannot serve as a prospective list. O1/O7 have the same addressable base.\n\n"
              + markdown(frame.round(5).fillna("—")) + "\n\n## Unscored decision sheet\n\n"
              + "Assumed weights in percent: " + ", ".join(f"{k} {v}" for k,v in WEIGHTS.items())
              + ". Score each criterion 1–5 and cite evidence for each cell. "
              "weight_sensitivity moves each weight up and down 10 percentage points and redistributes the balance proportionally.\n\n"
              + markdown(sheet.fillna("")) + "\n\n## Kill criteria\n\n"
              "No defensible model; impact cannot be quantified even under stated assumptions; or the client controls no lever.\n")
    publish(Path("reports/findings/opportunity_matrix.md"), report.encode())
    return frame
