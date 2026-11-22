"""Execute the M2 development analyses and render their evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from telecom_poc.audit import redundancy_clusters, invalid_value_rules, RULES
from telecom_poc.config import load_config
from telecom_poc.split import load_partition
from telecom_poc.eda import (weighted_mean, weighted_share, weighted_lorenz, weighted_bands,
                             implied_rate_table, single_signal_auc, cliffs_delta)
from telecom_poc.sampling import population_weights, odds_ratio
from telecom_poc.m2_outputs import table, figure, publish, markdown
from telecom_poc.opportunity import opportunity_evidence

QUESTIONS = ["Who are the customers?", "How concentrated is revenue?", "What is revenue made of?",
             "Is price aligned with usage?", "Which signals separate churners?", "Does phone age matter?",
             "When in the lifecycle do customers leave?", "Does falling usage precede churn?",
             "Does network quality relate to churn?", "Do care calls relate to churn?",
             "Do overage payers churn more?", "Do areas differ?", "How does credit class relate to churn?",
             "Which features are redundant?", "What looks wrong?"]
DECISIONS = ["Segments to report", "Value weighting", "Plan fit", "Plan right-sizing", "Driver review and leakage screening",
             "Upgrade hypothesis", "Lifecycle timing", "Early-warning hypothesis", "Network investigation",
             "Care trigger", "Plan migration", "Regional focus", "Descriptive review only; no credit-based treatment",
             "Feature-pruning review", "Proposed cleaning rules"]
STEMS = ["profile","lorenz","composition","usage","signals","phone_age","tenure","decline","network",
         "care","overage","areas","credit","redundancy","ranges"]


def _weighted_ranks(x: pd.Series, w: np.ndarray) -> np.ndarray:
    masses = pd.Series(w, index=x).groupby(level=0).sum().sort_index()
    return x.map(masses.cumsum() - masses / 2).to_numpy()


def _band_plot(ax, data: pd.DataFrame, kind: str = "bar") -> None:
    d = data[data.band != "(missing)"]
    x = np.arange(len(d))
    y = d.implied_rate.to_numpy() * 100
    errors = np.maximum(0, np.vstack([y - d.implied_lo.to_numpy()*100, d.implied_hi.to_numpy()*100 - y]))
    if kind == "line":
        ax.plot(x, y, marker="o")
        ax.fill_between(x, d.implied_lo.to_numpy()*100, d.implied_hi.to_numpy()*100, alpha=.2)
    elif kind == "dots":
        ax.errorbar(x, y, yerr=errors, fmt="o")
    else:
        ax.bar(x, y, yerr=errors, color="#377493")
    step = max(1, len(d)//18)
    ax.set_xticks(x[::step], d.band.iloc[::step], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Model-based churn (%)")


def run_eda() -> list[str]:
    """Compute aggregate development evidence and return a takeaway per business question."""
    cfg = load_config()
    df = load_partition("dev", cfg)
    y = df.churn
    priors = cfg["sampling"]["population_base_rate"]
    base = priors["base"]
    w = population_weights(y, base, y.mean())
    seed = cfg["project"]["seed"]
    notes = []
    def rates(name: str, series: pd.Series) -> pd.DataFrame:
        data = pd.DataFrame({"churn": y, name: series})
        return pd.concat([implied_rate_table(data, name, pi=p) for p in priors.values()], ignore_index=True)
    def base_rows(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        return frame[(frame.pi == base) & (frame.column == col)]
    def finish(i: int, frame: pd.DataFrame, fig, note: str, weighted: bool = True) -> None:
        fig.suptitle(f"E{i} · {QUESTIONS[i-1]}", fontsize=13)
        fig.text(.01,.005, f"Development | {'Model-based, assumed pi = '+str(base) if weighted else 'Observed sample'}", fontsize=8)
        fig.tight_layout(rect=(0,.035,1,.97))
        table(f"tbl_{11+i:02}_{STEMS[i-1]}", frame)
        figure(f"fig_{i:02}_{STEMS[i-1]}", fig)
        notes.append(note)
    def signal_note(frame: pd.DataFrame, column: str, band: str) -> str:
        r = base_rows(frame, column).set_index("band").loc[band]
        return (f"{column}, {band} versus {r.reference}: Observed OR {r['or']:.2f} "
                f"(95% CI {r.or_lo:.2f}–{r.or_hi:.2f}); Model-based rate {r.implied_rate:.2%} at Assumed pi={base}.")
    def positive(x: pd.Series) -> pd.Series:
        return x.gt(0).astype(float).mask(x.isna())
    # E1. Numeric codes retain their recorded levels.
    profiles = []
    fig, axes = plt.subplots(3,3,figsize=(15,12))
    for ax, c in zip(axes.flat, ["months","area","crclscod","income","adults","prizm_social_one","marital"]):
        s = pd.cut(df[c], [0,12,24,36,np.inf]) if c == "months" else df[c]
        level = s.astype("string").fillna("(missing)")
        for p in priors.values():
            weights = population_weights(y,p,y.mean())
            profile = pd.Series(weights,index=level).groupby(level=0).sum().div(weights.sum()).sort_values()
            profiles.extend((c,k,p,v) for k,v in profile.items())
            if p == base:
                profile.tail(5).plot.barh(ax=ax, color="#377493")
                ax.set_title(c); ax.set_ylabel("")
    for ax in axes.flat[7:]:
        ax.axis("off")
    profile = pd.DataFrame(profiles,columns=["column","level","pi","customer_share"])
    top = profile.query("column == 'area' and pi == @base").iloc[-1]
    finish(1,profile,fig,f"{top.level} is the largest recorded area, with Model-based customer share {top.customer_share:.1%} at Assumed pi={base}. Charts show the five largest levels per field.")
    # E2
    curves = []
    fig, ax = plt.subplots()
    for p in priors.values():
        x, z = weighted_lorenz(df.rev_Mean,population_weights(y,p,y.mean()))
        grid = np.linspace(0,1,101)
        curves.extend(zip([p]*101,grid,np.interp(grid,x,z)))
        if p == base:
            top_share = 1-np.interp(.8,x,z)
            ax.plot(x,z); ax.plot([0,1],[0,1],"--",color="gray")
    ax.set(xlabel="Cumulative customer share",ylabel="Cumulative net revenue share")
    finish(2,pd.DataFrame(curves,columns=["pi","customer_share","revenue_share"]),fig,
           f"The highest-revenue fifth accounts for Model-based {top_share:.1%} of recorded net revenue at Assumed pi={base}.")
    # E3
    parts = ["totmrc_Mean","ovrrev_Mean","roam_Mean"]
    components = df[[*parts,"rev_Mean"]].dropna().copy()
    components["residual"] = components.rev_Mean-components[parts].sum(axis=1)
    rows = []
    for p in priors.values():
        weights = population_weights(y,p,y.mean())[components.index]
        bands = weighted_bands(components.rev_Mean,weights,10)
        for band in bands.cat.categories:
            mask = bands == band
            total = np.dot(components.rev_Mean[mask],weights[mask])
            for c in [*parts,"residual"]:
                rows.append((p,str(band),c,np.dot(components[c][mask],weights[mask])/total))
    comp = pd.DataFrame(rows,columns=["pi","revenue_band","component","revenue_share"])
    fig, ax = plt.subplots()
    panel = comp[comp.pi == base].pivot_table(index="revenue_band",columns="component",values="revenue_share",sort=False)
    panel.plot.bar(stacked=True,ax=ax); ax.set_ylabel("Share of band revenue")
    finish(3,comp,fig,f"Across revenue bands, totmrc_Mean represents Model-based {panel.totmrc_Mean.min():.0%}–{panel.totmrc_Mean.max():.0%} of net revenue at Assumed pi={base}. Residual is an arithmetic balance with unknown composition.")
    # E4
    sub = df[["rev_Mean","mou_Mean"]].dropna()
    rows = []
    for p in priors.values():
        weights = population_weights(y,p,y.mean())[sub.index]
        ranks = [_weighted_ranks(sub[c],weights) for c in sub]
        cov = np.cov(ranks,aweights=weights)
        r = cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
        unit = weighted_mean(sub.rev_Mean/sub.mou_Mean.where(sub.mou_Mean>0),weights)
        rows.append((p,r,unit,len(sub),sub.mou_Mean.le(0).sum()))
    usage = pd.DataFrame(rows,columns=["pi","weighted_spearman","mean_usd_per_minute","complete_n","nonpositive_minutes_n"])
    fig, ax = plt.subplots()
    sub = sub[(sub>0).all(axis=1)]
    h = ax.hexbin(sub.mou_Mean,sub.rev_Mean,C=w[sub.index],reduce_C_function=np.sum,xscale="log",yscale="log",gridsize=38,bins="log")
    fig.colorbar(h,ax=ax,label="Weighted count"); ax.set(xlabel="Minutes (positive)",ylabel="Monthly revenue (assumed USD)")
    row = usage[usage.pi == base].iloc[0]
    finish(4,usage,fig,f"Model-based weighted Spearman correlation is {row.weighted_spearman:.2f}; mean customer revenue per positive minute is {row.mean_usd_per_minute:.2f} assumed USD at Assumed pi={base}.")
    # E5. Nominal levels are screened descriptively; no fitted predictor.
    scores, quintiles, missing = [], [], []
    for c in df.drop(columns=["Customer_ID","churn","ethnic"]):
        s = df[c]
        auc, direction = single_signal_auc(y,s)
        if pd.api.types.is_numeric_dtype(s):
            effect_signal = s
            bands = weighted_bands(s,w,5) if s.notna().any() else s
        else:
            level = direction.rsplit(" ",1)[0]
            effect_signal = s.eq(level).astype(float).mask(s.isna())
            bands = s
        scores.append((c,auc,direction,cliffs_delta(y,effect_signal,seed),s.notna().sum(),auc>=.8))
        quintiles.append(rates(c,bands))
        mask = s.isna()
        a, b = y[mask].sum(), y[~mask].sum()
        missing.append((c,mask.sum(),*odds_ratio([[a,mask.sum()-a],[b,(~mask).sum()-b]])))
    # Audit-only missingness comparison for excluded fields, never signal screening.
    for c in ["Customer_ID","ethnic"]:
        mask=df[c].isna()
        a,b=y[mask].sum(),y[~mask].sum()
        missing.append((c,mask.sum(),*odds_ratio([[a,mask.sum()-a],[b,(~mask).sum()-b]])))
    table("tbl_27_signal_bands",pd.concat(quintiles,ignore_index=True))
    table("tbl_28_missing_odds",pd.DataFrame(missing,columns=["column","missing_n","or","or_lo","or_hi"]))
    signals=pd.DataFrame(scores,columns=["column","auc","direction","cliffs_delta","observed_n","leakage_flag"]).sort_values("auc",ascending=False)
    fig,ax=plt.subplots()
    signals.head(10).iloc[::-1].plot.barh(x="column",y="auc",ax=ax,legend=False); ax.set(xlim=(.5,1),xlabel="Observed direction-free AUC")
    finish(5,signals,fig,f"{signals.iloc[0].column} has the largest Observed descriptive AUC ({signals.iloc[0].auc:.3f}); {signals.leakage_flag.sum()} signals reach the Assumed 0.80 screen.",False)
    # E6. Fixed one-year comparison and categorical tenure adjustment.
    age = pd.cut(df.eqpdays,[-np.inf,0,180,365,540,730,np.inf])
    tenure = pd.cut(df.months,[0,12,24,36,np.inf])
    supported = df.eqpdays.notna() & tenure.notna()
    design = pd.get_dummies(tenure[supported],drop_first=True,dtype=float)
    design["older"] = df.eqpdays[supported].gt(365).astype(float)
    fit = sm.GLM(y[supported],sm.add_constant(design),family=sm.families.Binomial()).fit()
    adj = np.exp([fit.params["older"],*fit.conf_int().loc["older"]])
    table("tbl_29_age_adjusted",pd.DataFrame([[supported.sum(),*adj]],columns=["observed_n","adjusted_or","lo","hi"]))
    frame = pd.concat([rates("eqpdays",age),rates("months",tenure),rates("hnd_price",weighted_bands(df.hnd_price,w,5)),
                       *(rates(c,df[c]) for c in ["refurb_new","hnd_webcap","models"])])
    fig,ax=plt.subplots(); _band_plot(ax,base_rows(frame,"eqpdays"),"line")
    finish(6,frame,fig,f"For eqpdays >365 versus ≤365, the tenure-band-adjusted Model-based OR is {adj[0]:.2f} (95% CI {adj[1]:.2f}–{adj[2]:.2f}).")
    # E7
    frame = rates("months",df.months)
    fig,ax=plt.subplots(figsize=(11,5)); _band_plot(ax,base_rows(frame,"months"))
    year = base_rows(frame,"months").set_index("band").loc["12"]
    finish(7,frame,fig,f"At month 12 the Model-based rate is {year.implied_rate:.2%} at Assumed pi={base}. Timing around an annual milestone is consistent with a contract end; contract dates are unavailable.")
    # E8
    ratio=df.mou_Mean/df.avg3mou.where(df.avg3mou>0)
    frame=pd.concat([rates("usage_ratio",weighted_bands(ratio,w,5)),
                     *(rates(c,weighted_bands(df[c],w,5)) for c in ["change_mou","change_rev"]),
                     rates("falling_usage",df.change_mou.lt(0).astype(float).mask(df.change_mou.isna()))])
    fig,ax=plt.subplots(); _band_plot(ax,base_rows(frame,"change_mou"))
    finish(8,frame,fig,signal_note(frame,"falling_usage","1.0")+" The change window is unverified.")
    # E9
    failure=df.drop_blk_Mean/df.attempt_Mean.where(df.attempt_Mean>0)
    bands=weighted_bands(failure,w,10)
    network=rates("failure_ratio",bands)
    regional = pd.Series([f"{a} | {b}" if pd.notna(a) and pd.notna(b) else None for a,b in zip(df.area,bands)],index=df.index)
    frame=pd.concat([network,rates("area",df.area),rates("area_and_ratio",regional)])
    fig,axes=plt.subplots(1,2,figsize=(15,6)); _band_plot(axes[0],base_rows(frame,"failure_ratio"),"line"); _band_plot(axes[1],base_rows(frame,"area"))
    band=base_rows(frame,"failure_ratio").query("band != '(missing)'").iloc[-1].band
    finish(9,frame,fig,signal_note(frame,"failure_ratio",band))
    # E10-E11
    for i,cols in [(10,["custcare_Mean","cc_mou_Mean"]),(11,["ovrrev_Mean","ovrmou_Mean"])]:
        pieces=[rates(c,positive(df[c])) for c in cols]
        if i==11:
            pieces.extend(rates(c+"_band",weighted_bands(df[c],w,5)) for c in cols)
        frame=pd.concat(pieces)
        fig,axes=plt.subplots(1,2,figsize=(9,5))
        for ax,c in zip(axes,cols):
            key=c if i==10 else c+"_band"
            _band_plot(ax,base_rows(frame,key)); ax.set_title(c)
        finish(i,frame,fig,signal_note(frame,cols[0],"1.0"))
    # E12
    frame=rates("area",df.area)
    contingency=pd.crosstab(df.area,y)
    chi,p,dof,_=chi2_contingency(contingency)
    table("tbl_30_area_chi_square",pd.DataFrame([[chi,p,dof]],columns=["chi_square","p","df"]))
    regions=base_rows(frame,"area").query("band != '(missing)'").sort_values("implied_rate")
    fig,ax=plt.subplots(figsize=(10,6)); _band_plot(ax,regions,"dots")
    finish(12,frame,fig,f"Model-based area rates span {regions.implied_rate.min():.2%}–{regions.implied_rate.max():.2%} at Assumed pi={base}; Observed chi-square {chi:.1f} on {dof} df.")
    # E13
    frame=pd.concat([rates(c,df[c]) for c in ["crclscod","asl_flag"]])
    fig,ax=plt.subplots(figsize=(12,5)); _band_plot(ax,base_rows(frame,"crclscod"))
    credit=base_rows(frame,"crclscod").sort_values("n",ascending=False)
    finish(13,frame,fig,signal_note(frame,"crclscod",credit[credit.band != credit.reference].iloc[0].band)+" Descriptive only; credit is excluded from targeting.")
    # E14
    corr,clusters=redundancy_clusters(df)
    table("tbl_31_dev_correlations",corr.rename_axis("column").reset_index())
    order=clusters.sort_values("component",kind="stable").column
    fig,ax=plt.subplots(figsize=(12,10)); img=ax.imshow(corr.loc[order,order],vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(order)),order,rotation=90,fontsize=5); ax.set_yticks(range(len(order)),order,fontsize=5)
    fig.colorbar(img,ax=ax)
    sizes=clusters.component.value_counts()
    finish(14,clusters,fig,f"Observed pairwise Spearman correlations yield {(sizes>1).sum()} multi-feature components at Assumed |r| ≥0.95; the largest has {sizes.max()} features.",False)
    # E15
    frame=invalid_value_rules(df)
    fig,ax=plt.subplots(figsize=(11,4)); ax.axis("off")
    cells=frame[["column","min","max","negative_n","zero_n"]].round(2)
    grid=ax.table(cellText=cells.values,colLabels=cells.columns,loc="center"); grid.scale(1,1.4)
    n=frame.set_index("column").loc["eqpdays","negative_n"]
    finish(15,frame,fig,f"Observed development records include {n} negative eqpdays values. Signed changes are retained separately from level-field review candidates.",False)
    opportunity_evidence(df,priors,w)
    lines=[f"**E{i}. {q}** {note} Decision: {decision}." for i,(q,note,decision) in enumerate(zip(QUESTIONS,notes,DECISIONS),1)]
    report=("# Development findings\n\nObserved sample counts, odds ratios, AUC and rank effects use development customers only "
            f"(n={len(y):,}, Observed rho={y.mean():.6f}). All population estimates are Model-based conditional on Assumed pi. "
            "Tables 12–31 carry the numerical detail. Sample rate intervals use Wilson limits, transformed at fixed pi and rho; "
            "OR intervals use Woolf with a half-cell correction for sampling zeros. Empty comparisons are unidentified. "
            "Intervals are pointwise and exploratory. Missing values are separate bands. Quintiles and deciles use the base population weights, "
            "except revenue composition which recalculates deciles for each prior. E5 chooses direction and the strongest one-vs-rest "
            "nominal level on the same development data, so its rankings can be optimistic. Cliff’s delta uses up to 20,000 seeded observed rows "
            "and the selected indicator for nominal fields. H3 regression is an association estimate. No OOF predictions were generated.\n\n"
            +"\n\n".join(lines)+"\n\n## Top ten observed single-signal AUCs\n\n"+markdown(signals.head(10).round(4))
            +"\n\n## Proposed cleaning rules\n\n"+"\n".join(f"- {k}. {v}" for k,v in RULES.items())+"\n")
    publish(Path("reports/findings/eda_findings.md"),report.encode())
    return notes
