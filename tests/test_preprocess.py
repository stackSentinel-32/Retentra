"""Verify that held-out extremes, missing values and categories cannot alter fits."""
import numpy as np
import pandas as pd
from telecom_poc.preprocess import preprocessor


def test_fold_scoped_imputation_scaling_clipping_encoding():
    train = pd.DataFrame({"level":[0.,2.,4.,np.nan],"extreme":[0.,1.,2.,100.],"cat":["U","",np.nan,"A"]})
    linear = preprocessor(train,True,("extreme",)).fit(train)
    valid = pd.DataFrame({"level":[np.nan,1e6],"extreme":[1e6,-1e6],"cat":["unseen","U"]})
    before = linear.transform(train)
    transformed = linear.transform(valid)
    steps = linear.named_transformers_["level"].named_steps
    assert steps["impute"].statistics_[0]==2.
    assert steps["scale"].mean_[0]==2.
    np.testing.assert_allclose(linear.named_transformers_["clip"].named_steps["clip"].bounds_[:,0],
                               np.quantile(train.extreme,[.01,.99]))
    categories = linear.named_transformers_["category"].named_steps["encode"].categories_[0]
    assert {"","U","__MISSING__"} <= set(categories)
    assert "unseen" not in categories and np.isfinite(transformed).all()
    np.testing.assert_array_equal(before,linear.transform(train))
    tree = preprocessor(train,False).fit(train)
    assert np.isnan(tree.transform(valid)[0,0])
