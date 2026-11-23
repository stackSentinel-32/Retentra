"""One-campaign unit economics, weighted targeting and randomized pilot design."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from telecom_poc.sampling import adjust_to_prior, population_weights


@dataclass(frozen=True)
class Economics:
    """Explicit scenario assumptions in USD for one campaign per 100,000 subscribers."""
    gamma: float
    margin: float
    months: int
    contact: float
    incentive: float
    loyal_claim: float
    fixed: float


SCENARIOS = {
    "conservative": Economics(.15,.30,6,3,20,.20,5000),
    "base": Economics(.30,.40,12,2,15,.10,2500),
    "optimistic": Economics(.45,.50,12,1,10,.05,1000),
}
N = 100000


def economics(n: float, beta: float, value: float, s: Economics, offer: str) -> dict:
    """One-off contact and incentive costs; value is contribution per incremental save."""
    if n<=0 or not 0<=beta<=1 or offer not in ("conditional","cash"):
        raise ValueError("Invalid campaign inputs")
    saved = n*beta*s.gamma
    loyal = n*(1-beta)
    if offer=="conditional":
        incentive_cost = s.incentive*(saved+loyal*s.loyal_claim)
        denominator = n*beta*(value-s.incentive)
        overhead = n*s.contact + loyal*s.loyal_claim*s.incentive + s.fixed
        kmax = ((saved*(value-s.incentive)-n*s.contact-s.fixed)/(loyal*s.incentive)
                if loyal*s.incentive>0 else np.nan)
    else:
        incentive_cost = n*s.incentive
        denominator = n*beta*value
        overhead = n*(s.contact+s.incentive)+s.fixed
        kmax = np.nan
    cost = n*s.contact+incentive_cost+s.fixed
    profit = saved*value-cost
    return dict(contacted=n,beta=beta,value_per_save=value,expected_saved=saved,contact_usd=n*s.contact,
                incentive_usd=incentive_cost,fixed_usd=s.fixed,total_cost_usd=cost,
                retained_contribution_usd=saved*value,profit_usd=profit,roi=profit/cost if cost else np.nan,
                break_even_gamma=overhead/denominator if denominator>0 else np.nan,
                max_loyal_claim=kmax)


def ranking(strategy: str, risk: np.ndarray, revenue: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Permitted policy inputs; deploy a general offer with no demographic routing."""
    if strategy=="risk":
        return risk
    if strategy=="risk_value":
        return risk*revenue
    if strategy=="device_rule":
        return np.asarray(age>365,dtype=float)
    raise ValueError(strategy)


def weighted_prefix(score: np.ndarray, w: np.ndarray, quantities: dict, depths: np.ndarray) -> dict:
    """Weighted contact-set means, splitting each boundary score tie uniformly."""
    if np.any((depths<=0)|(depths>1)):
        raise ValueError("Invalid depth")
    groups = pd.DataFrame({"score":score,"weight":w,**{k:w*v for k,v in quantities.items()}})
    cum = groups.groupby("score").sum().sort_index(ascending=False).cumsum()/w.sum()
    return {k:np.interp(depths,np.r_[0,cum.weight],np.r_[0,cum[k]])/depths for k in quantities}


def policy_grid(dev: pd.DataFrame, sample_p: np.ndarray, raw: np.ndarray, priors: dict,
                depths: np.ndarray) -> pd.DataFrame:
    """Evaluate prospective portfolio economics and observed OOF class-weighted checks."""
    y = dev.churn.to_numpy()
    rho = y.mean()
    rev = dev.avg3rev.clip(lower=0).fillna(0).to_numpy()
    base_p = adjust_to_prior(sample_p,priors["base"],rho)
    rows = []
    for strategy in ["risk","risk_value","device_rule"]:
        # The value score always uses the frozen base prior. Risk-only uses raw margin.
        score = ranking(strategy,raw if strategy=="risk" else base_p,rev,dev.eqpdays.to_numpy())
        for prevalence,pi in priors.items():
            p = adjust_to_prior(sample_p,pi,rho)
            w = population_weights(y,pi,rho)
            means = weighted_prefix(score,w,dict(p=p,pr=p*rev,y=y,yr=y*rev),depths)
            for i,depth in enumerate(depths):
                beta = means["p"][i]
                revenue_per_case = means["pr"][i]/beta if beta else 0
                for scenario,s in SCENARIOS.items():
                    v = revenue_per_case*s.months*s.margin
                    for offer in ("conditional","cash"):
                        metrics = economics(N*depth,beta,v,s,offer)
                        emp = means["y"][i]
                        emp_v = means["yr"][i]*s.months*s.margin/emp if emp else 0
                        rows.append(dict(strategy=strategy,offer=offer,scenario=scenario,pi=pi,
                            prevalence=prevalence,depth=depth,observed_weighted_beta=emp,
                            observed_case_value=emp_v,observed_outcome_profit_check=economics(N*depth,emp,emp_v,s,offer)["profit_usd"],
                            revenue_per_case=revenue_per_case,**metrics))
    return pd.DataFrame(rows)


def select_policy(grid: pd.DataFrame) -> pd.Series:
    """Maximize base-case campaign profit; ties favor smaller contact lists."""
    return grid.query("prevalence=='base' and scenario=='base'").sort_values(
        ["profit_usd","depth","strategy","offer"],ascending=[False,True,True,True]).iloc[0]


def pilot_design(control_rate: float, gamma: float, depth: float) -> dict:
    """Balanced two-proportion test, two-sided alpha .05 and 80% power, complete follow-up."""
    treatment = control_rate*(1-gamma)
    effect = proportion_effectsize(control_rate,treatment)
    per_arm = int(np.ceil(NormalIndPower().solve_power(effect_size=effect,alpha=.05,power=.8,ratio=1)))
    return dict(control_rate=control_rate,treatment_rate=treatment,absolute_mde=control_rate-treatment,
                power=.8,alpha=.05,per_arm=per_arm,total=2*per_arm,eligible_fraction=depth,
                minimum_population_to_screen=int(np.ceil(2*per_arm/depth)),follow_up_days=60,
                allocation="1:1 randomized within baseline risk/value and enrollment cohort",
                outcome="intent-to-treat churn between days 31 and 60 after observation",
                owners="CRM assigns unique eligible customers; care delivers outreach; analytics owns randomization and outcomes; finance reconciles costs",
                controls="Business as usual control; one general retention discussion plus conditional incentive in treatment. Log assignment, delivery, opt-outs, contamination, redemption and support complaints.",
                analysis="Enroll before outreach, mature every label through day 60, estimate risk difference and interval. Incremental saves = treatment size times control-minus-treatment incidence. Report total incremental cost per incremental save only if positive saves. Track realized contribution across the assumed value horizon.",
                assumptions="Independent subscriber outcomes, complete follow-up, no interference or attrition. Increase enrollment for expected missing outcomes or cluster assignment.")
