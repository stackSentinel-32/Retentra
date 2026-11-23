"""Explain sampled outer-validation predictions using exact native TreeSHAP."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import DMatrix, XGBClassifier
from telecom_poc.features import engineer
from telecom_poc.models import XGB
from telecom_poc.preprocess import preprocessor
from telecom_poc.sampling import population_weights
from telecom_poc.m2_outputs import table, figure

THEMES = {"Device": ["eqpdays","hnd_price","equipment_age_invalid","dev_age_vs_tenure"],
          "Tenure": ["months","contract_window"],
          "Usage": ["avg3mou","avg6mou","avg3qty","avg6qty","usage_trend_3v6"],
          "Revenue": ["avg3rev","avg6rev"], "History availability": ["history6_missing"]}


def explain(dev: pd.DataFrame, oof: pd.DataFrame, seed: int, pi: float) -> tuple:
    """Reconstruct M3 outer fits and verify margins before explaining held-out customers."""
    x = engineer(dev)
    y = dev.churn.to_numpy()
    rng = np.random.default_rng(seed)
    iterations = pd.read_csv("reports/tables/tbl_39_xgb_iterations.csv").set_index("fold")
    parts, indices, drops = [], [], []
    for fold in sorted(oof.fold.unique()):
        train = oof.fold.ne(fold).to_numpy()
        valid = rng.choice(np.flatnonzero(~train),1000,replace=False)
        transform = preprocessor(x,False)
        model = XGBClassifier(**(XGB | {"n_estimators":int(iterations.loc[fold,"best_iteration_zero_based"])+1}),
                              random_state=seed+int(fold))
        model.fit(transform.fit_transform(x[train]),y[train])
        xv = transform.transform(x.iloc[valid])
        margins = model.predict(xv,output_margin=True)
        np.testing.assert_allclose(margins,oof.score_xgb.iloc[valid],atol=1e-6,rtol=1e-6)
        contributions = model.get_booster().predict(DMatrix(xv),pred_contribs=True)
        np.testing.assert_allclose(contributions.sum(axis=1),margins,atol=1e-5)
        parts.append(contributions[:,:-1])
        indices.extend(valid)
        baseline = roc_auc_score(y[valid],margins)
        for theme,names in THEMES.items():
            cols = x.columns.get_indexer(names)
            if (cols<0).any():
                raise ValueError(theme)
            for rep in range(3):
                shuffled = xv.copy()
                shuffled[:,cols] = xv[rng.permutation(len(xv))][:,cols]
                drops.append((theme,fold,rep,baseline-roc_auc_score(y[valid],model.predict(shuffled,output_margin=True))))
    shap = np.vstack(parts)
    w = population_weights(y[indices],pi,y.mean())
    imp = pd.DataFrame({"feature":x.columns,"mean_abs_shap_margin":np.average(abs(shap),axis=0,weights=w)})
    imp["theme"] = imp.feature.map({c:t for t,cols in THEMES.items() for c in cols})
    imp = imp.sort_values("mean_abs_shap_margin",ascending=False)
    perm = pd.DataFrame(drops,columns=["theme","fold","rep","auc_drop"]).groupby("theme").auc_drop.mean()
    themes = imp.groupby("theme").mean_abs_shap_margin.sum().to_frame("sum_feature_importance").join(perm).sort_values("sum_feature_importance",ascending=False)
    fig,axes = plt.subplots(1,3,figsize=(12,3.8))
    for ax,c in zip(axes,imp.feature.head(3)):
        ax.scatter(x.iloc[indices][c],shap[:,x.columns.get_loc(c)],s=4,alpha=.18)
        ax.set(xlabel=c,ylabel="SHAP contribution (raw margin)")
    fig.suptitle("Development validation customers | predictive associations")
    fig.tight_layout()
    figure("fig_18_shap_dependence",fig)
    table("tbl_43_shap_importance",imp)
    table("tbl_44_group_permutation",themes.reset_index())
    return imp,themes
