"""Toy-frame checks for missingness blocks, additive identities and redundancy."""
import numpy as np
import pandas as pd
from telecom_poc.audit import (missing_profile, co_missing_blocks, exact_identities,
                              category_profile, redundancy_clusters, invalid_value_rules)


def test_audit_blocks():
    df=pd.DataFrame({"a":[1,np.nan,3,4],"b":[2,np.nan,6,8],"churn":[0,0,1,1],
                     "cat":["U","A","U",None],"eqpdays":[-1,2,3,4]})
    assert "churn" not in set(missing_profile(df).column)
    assert co_missing_blocks(df)[["a","b"]].values.tolist()==[["a","b"]]
    corr,clusters=redundancy_clusters(df)
    assert corr.loc["a","b"]==1
    assert clusters.component.nunique()==1
    assert category_profile(df).query("possible_sentinel").n.item()==2
    assert invalid_value_rules(df).negative_n.item()==1


def test_identity_complete_rows_only():
    cols=["drop_vce","drop_dat","blck_vce","blck_dat","plcd_vce","plcd_dat","comp_vce","comp_dat"]
    df=pd.DataFrame({c+"_Mean":[1.,2.,np.nan] for c in cols})
    for total,multiple in [("drop_blk",4),("attempt",2),("complete",2)]:
        df[total+"_Mean"]=[multiple,2*multiple+.01,0]
    result=exact_identities(df)
    assert (result.complete_n==2).all()
    assert (result.beyond_tolerance_n==1).all()
