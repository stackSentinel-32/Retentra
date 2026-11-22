"""Training-fold preprocessing for linear and tree estimators."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from telecom_poc.features import HISTORY


class FoldClipper(TransformerMixin, BaseEstimator):
    """Optional train-fold quantile clipping; disabled for the M3 comparison."""
    def __init__(self, quantiles: tuple[float,float] = (.01,.99)):
        self.quantiles = quantiles

    def fit(self, x: np.ndarray, y: object = None) -> "FoldClipper":
        self.bounds_ = np.nanquantile(x, self.quantiles, axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, *self.bounds_)

    def get_feature_names_out(self, input_features: np.ndarray) -> np.ndarray:
        return input_features


def signed_log(x: np.ndarray) -> np.ndarray:
    """Compress magnitudes while preserving sign and missing values."""
    return np.sign(x)*np.log1p(np.abs(x))


def preprocessor(x: pd.DataFrame, linear: bool, clip_columns: tuple[str,...] = ()) -> ColumnTransformer:
    """Construct an unfitted transformer; use only schema for column selection."""
    numeric = x.select_dtypes("number").columns
    categoricals = x.columns.difference(numeric).tolist()
    groups = []
    if linear:
        for label, cols in [("history",[c for c in numeric if c in HISTORY and c not in clip_columns]),
                            ("level",[c for c in numeric if c not in HISTORY and c not in clip_columns]),
                            ("clip",list(clip_columns))]:
            if not cols:
                continue
            steps = []
            if label == "history":
                steps.append(("log",FunctionTransformer(signed_log, feature_names_out="one-to-one")))
            if label == "clip":
                steps.append(("clip",FoldClipper()))
            steps += [("impute", SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),
                      ("scale",StandardScaler())]
            groups.append((label, Pipeline(steps), cols))
    else:
        groups.append(("numeric","passthrough",list(numeric)))
    if categoricals:
        cat = Pipeline([("missing",SimpleImputer(strategy="constant",fill_value="__MISSING__")),
                        ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
        groups.append(("category",cat,categoricals))
    return ColumnTransformer(groups)
