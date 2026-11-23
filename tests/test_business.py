"""Independent unit economics, population-depth, pilot and frozen policy checks."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
from telecom_poc.business import Economics,economics,pilot_design,ranking,select_policy,weighted_prefix
from telecom_poc.policy import digest,load_evidence
from telecom_poc.sampling import population_weights


def test_profit_units_and_breakeven():
    s=Economics(.3,.4,12,1,10,.1,100)
    p=economics(1000,.1,100,s,"conditional")
    assert p["expected_saved"]==30 and p["total_cost_usd"]==2300 and p["profit_usd"]==700
    assert abs(economics(1000,.1,100,replace(s,gamma=p["break_even_gamma"]),"conditional")["profit_usd"])<1e-8
    assert abs(economics(1000,.1,100,replace(s,loyal_claim=p["max_loyal_claim"]),"conditional")["profit_usd"])<1e-8
    assert economics(1000,.1,100,replace(s,gamma=0),"conditional")["profit_usd"]==-2000
    assert economics(1000,.1,100,replace(s,contact=2),"conditional")["profit_usd"]==-300
    assert economics(1000,.1,100,s,"cash")["profit_usd"]==-8100
    assert economics(2000,.1,100,s,"conditional")["profit_usd"]==1500
    assert economics(1000,.02,100,s,"conditional")["profit_usd"]<700


def test_weighted_ties_and_policy_inputs():
    y=np.array([1,1,0,0])
    for pi in [.009,.018,.027]:
        w=population_weights(y,pi,.5)
        depths=np.array([.01,.10])
        ties=weighted_prefix(np.ones(4),w,{"y":y},depths)
        np.testing.assert_allclose(ties["y"],pi)
        perfect=weighted_prefix(y,w,{"y":y},depths)
        np.testing.assert_allclose(perfect["y"],np.minimum(pi/depths,1))
    risk=np.array([.01,.02])
    np.testing.assert_array_equal(ranking("risk_value",risk,[100,20],[5,500]),[1,.4])
    grid=pd.DataFrame(dict(scenario=["base"]*2,prevalence=["base"]*2,strategy=["risk"]*2,
                           offer=["cash"]*2,depth=[.1,.2],profit_usd=[100,100]))
    assert select_policy(grid).depth==select_policy(grid.iloc[::-1]).depth==.1


def test_pilot_and_frozen_artifacts():
    pilot=pilot_design(.04,.30,.1)
    assert pilot["total"]==2*pilot["per_arm"] and pilot["per_arm"]>1000
    assert pilot["follow_up_days"]>=60 and np.isclose(pilot["absolute_mde"],.012)
    cfg,dev,oof,*_=load_evidence()
    assert len(dev)==len(oof)==80000
    policy_path=cfg["policy"]["file"]
    policy=json.loads(Path(policy_path).read_bytes())
    assert not set(policy["features"]) & {"ethnic","crclscod","creditcd","asl_flag","Customer_ID","churn"}
    assert policy["hashes"]["calibrator"]==digest("models/calibrator.joblib")
    decisions=Path("reports/decisions.md").read_text("utf8").splitlines()
    assert "PROPOSED_POLICY_SHA256: "+digest(policy_path) in decisions
    assert not any(line.startswith("APPROVED_POLICY_SHA256:") for line in decisions)
