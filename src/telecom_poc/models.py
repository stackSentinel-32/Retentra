"""Nested early stopping and shared stratified outer folds for M3."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from telecom_poc.preprocess import preprocessor

XGB = dict(n_estimators=2000,learning_rate=.05,max_depth=5,subsample=.8,
           colsample_bytree=.8,min_child_weight=5,reg_lambda=1,tree_method="hist",
           n_jobs=4,eval_metric="logloss")
LOGREG = dict(C=1.,max_iter=1000,solver="lbfgs")


def fold_assignments(ids: pd.Series, y: pd.Series, seed: int) -> np.ndarray:
    """Assign outer folds deterministically in customer-ID order."""
    if not ids.is_unique:
        raise ValueError("Duplicate customer IDs")
    order = np.argsort(ids.to_numpy())
    result = np.full(len(y),-1)
    for fold, (_, valid) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(order,y.iloc[order])):
        result[order[valid]] = fold
    return result


def fit_oof(x: pd.DataFrame, y: pd.Series, ids: pd.Series, folds: np.ndarray,
            seed: int) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Fit models within folds; refit XGB on outer training data with fixed tree count."""
    out = pd.DataFrame({"Customer_ID":ids,"fold":folds,"churn":y})
    coef, history = [], []
    for fold in range(5):
        train, val = np.flatnonzero(folds!=fold), np.flatnonzero(folds==fold)
        inner, stop = train_test_split(train,test_size=.15,stratify=y.iloc[train],random_state=seed+fold)
        dummy = DummyClassifier(strategy="uniform",random_state=seed)
        dummy.fit(x.iloc[train],y.iloc[train])
        out.loc[val,"score_dummy"] = dummy.predict_proba(x.iloc[val])[:,1]
        linear = preprocessor(x,True)
        design = linear.fit_transform(x.iloc[train])
        model = LogisticRegression(**LOGREG,random_state=seed).fit(design,y.iloc[train])
        out.loc[val,"score_logreg"] = model.decision_function(linear.transform(x.iloc[val]))
        coef.extend((fold,c,v) for c,v in zip(linear.get_feature_names_out(),model.coef_[0]))
        early = preprocessor(x,False)
        search = XGBClassifier(**XGB,early_stopping_rounds=50,random_state=seed+fold)
        search.fit(early.fit_transform(x.iloc[inner]),y.iloc[inner],
                   eval_set=[(early.transform(x.iloc[stop]),y.iloc[stop])],verbose=False)
        best = int(search.best_iteration)
        tree = preprocessor(x,False)
        final = XGBClassifier(**(XGB | {"n_estimators":best+1}),random_state=seed+fold)
        final.fit(tree.fit_transform(x.iloc[train]),y.iloc[train])
        out.loc[val,"score_xgb"] = final.predict(tree.transform(x.iloc[val]),output_margin=True)
        history.append((fold,len(train),len(inner),len(stop),len(val),best))
    if out.isna().any().any() or not out.Customer_ID.is_unique:
        raise RuntimeError("OOF coverage failed")
    return (out, pd.DataFrame(coef,columns=["fold","feature","coefficient"]),
            pd.DataFrame(history,columns=["fold","n_train","n_inner","n_stop","n_outer_valid","best_iteration_zero_based"]))
