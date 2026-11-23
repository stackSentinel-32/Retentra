"""Prespecified M5 ranking, calibration, segment and campaign summaries."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from telecom_poc.business import Economics, economics, ranking, weighted_prefix
from telecom_poc.calibration import diagnostics
from telecom_poc.sampling import adjust_to_prior, population_weights

DEPTHS=np.array([.05,.06,.10,.20])


def check_membership(ids: pd.Series, dev_ids: set, frozen_ids: set) -> None:
    """Require the exact reserved population without duplicate or development rows."""
    if not ids.is_unique or set(ids)!=frozen_ids or not dev_ids.isdisjoint(ids):
        raise ValueError("Invalid held-out membership")


def fixed_share(score: np.ndarray, weights: np.ndarray, depth: float) -> np.ndarray:
    """Fractional individual selection for segment auditing at the global boundary."""
    order=np.argsort(-score,kind="stable")
    cutoff=score[order[np.searchsorted(weights[order].cumsum(),depth*weights.sum())]]
    above=score>cutoff
    tied=score==cutoff
    fraction=(depth*weights.sum()-weights[above].sum())/weights[tied].sum()
    return above.astype(float)+tied*np.clip(fraction,0,1)


def segment_checks(frame: pd.DataFrame, raw: np.ndarray, selection: np.ndarray,
                   weights: np.ndarray, value_cuts: list) -> pd.DataFrame:
    """Fixed global selection and within-segment AUC with pointwise DeLong intervals."""
    segments={"tenure_months":pd.cut(frame.months,[-np.inf,12,24,36,np.inf]),
              "equipment_days":pd.cut(frame.eqpdays,[-np.inf,-1,180,365,730,np.inf]),
              "area":frame.area,"avg3rev_dev_quartile":pd.cut(frame.avg3rev,[-np.inf,*value_cuts,np.inf])}
    rows=[]
    y=frame.churn.to_numpy()
    for field,groups in segments.items():
        levels=groups.astype("string").fillna("(missing)")
        for level in sorted(levels.unique()):
            m=levels.eq(level).to_numpy(dtype=bool)
            pos=np.sort(raw[m&(y==1)])
            neg=np.sort(raw[m&(y==0)])
            auc=lo=hi=np.nan
            if min(len(pos),len(neg))>=30:
                v=(np.searchsorted(neg,pos,"left")+np.searchsorted(neg,pos,"right"))/(2*len(neg))
                u=1-(np.searchsorted(pos,neg,"left")+np.searchsorted(pos,neg,"right"))/(2*len(pos))
                auc=v.mean()
                half=norm.ppf(.975)*np.sqrt(v.var(ddof=1)/len(v)+u.var(ddof=1)/len(u))
                lo,hi=max(0.,auc-half),min(1.,auc+half)
            rows.append((field,level,m.sum(),len(pos),auc,lo,hi,np.average(selection[m],weights=weights[m])))
    return pd.DataFrame(rows,columns=["segment","band","sample_n","cases","auc","auc_lo","auc_hi","base_contact_share"])


def replay(frame: pd.DataFrame, sample_p: np.ndarray, raw: np.ndarray, policy: dict,
           score_cuts: list, value_cuts: list) -> dict:
    """Evaluate the fixed list and extra descriptive depths. Finance uses only frozen depth."""
    y=frame.churn.to_numpy()
    rev=frame.avg3rev.clip(lower=0).fillna(0).to_numpy()
    rho=policy["sample_prior"]
    priors=policy["population_priors_assumed"]
    base_p=adjust_to_prior(sample_p,priors["base"],rho)
    score=ranking(policy["strategy"],base_p,rev,frame.eqpdays.to_numpy())
    depth=policy["depth"]
    n=policy["population_size"]
    targets,profits,cal,bands=[],[],[],[]
    risk_band=np.searchsorted(score_cuts,raw)
    for name,pi in priors.items():
        p=adjust_to_prior(sample_p,pi,rho)
        w=population_weights(y,pi,rho)
        observed=np.average(y,weights=w)
        means=weighted_prefix(score,w,{"cases":y,"p":p,"pr":p*rev,"yr":y*rev},DEPTHS)
        for j,alpha in enumerate(DEPTHS):
            precision=means["cases"][j]
            targets.append(dict(prevalence=name,pi=pi,depth=alpha,contacted=n*alpha,
                                capture=alpha*precision/observed,precision=precision,lift=precision/observed,
                                expected_churners=n*alpha*precision,predicted_incidence=means["p"][j]))
        j=DEPTHS.tolist().index(depth)
        beta=means["p"][j]
        for scenario,params in policy["assumptions"].items():
            s=Economics(**params)
            value=means["pr"][j]/beta*s.margin*s.months
            emp=means["cases"][j]
            emp_v=means["yr"][j]/emp*s.margin*s.months if emp else 0.
            for offer in ("conditional","cash"):
                result=economics(n*depth,beta,value,s,offer)
                profits.append(dict(prevalence=name,pi=pi,scenario=scenario,offer=offer,depth=depth,
                    observed_weighted_beta=emp,observed_outcome_profit_check=economics(n*depth,emp,emp_v,s,offer)["profit_usd"],**result))
        cal.append(dict(prevalence=name,pi=pi,**diagnostics(y,p,w)))
        for band in np.unique(risk_band):
            mask=risk_band==band
            bands.append(dict(prevalence=name,pi=pi,dev_risk_decile=int(band)+1,n=int(mask.sum()),
                          predicted=np.average(p[mask],weights=w[mask]),observed=np.average(y[mask],weights=w[mask])))
    bw=population_weights(y,priors["base"],rho)
    return dict(targeting=pd.DataFrame(targets),profit=pd.DataFrame(profits),calibration=pd.DataFrame(cal),
                reliability=pd.DataFrame(bands),segments=segment_checks(frame,raw,fixed_share(score,bw,depth),bw,value_cuts))
