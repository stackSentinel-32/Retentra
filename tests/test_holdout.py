"""M5 gate, interruption, accounting and full synthetic single-use evaluation."""
import json
from pathlib import Path
import shutil
import joblib
import numpy as np
import pandas as pd
import pytest
from telecom_poc import holdout as m
from telecom_poc.business import Economics,economics
from telecom_poc.calibration import ScoreMap
from telecom_poc.features import RAW,engineer
from telecom_poc.holdout_metrics import check_membership,replay
from telecom_poc.models import LOGREG
from telecom_poc.split import load_partition,_id_list_sha256
from telecom_poc.test_once import POLICY_SHA,read_window,record_verified_freeze,verify_record,sha

SOURCE=Path(__file__).resolve().parents[1]


def setup_register(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    m.POLICY.parent.mkdir()
    shutil.copyfile(SOURCE/m.POLICY,m.POLICY)
    m.REGISTER.parent.mkdir()
    m.REGISTER.write_text("PROPOSED_POLICY_SHA256: "+POLICY_SHA+"\n")


def test_pinned_hash_and_freeze(tmp_path,monkeypatch):
    setup_register(tmp_path,monkeypatch)
    old=m.POLICY.read_bytes()
    m.POLICY.write_bytes(old+b" ")
    with pytest.raises(PermissionError):
        record_verified_freeze(m.POLICY,m.REGISTER)
    assert "FROZEN_POLICY_SHA256:" not in m.REGISTER.read_text()
    m.POLICY.write_bytes(old)
    m.REGISTER.write_text("PROPOSED_POLICY_SHA256: other\n")
    with pytest.raises(PermissionError):
        record_verified_freeze(m.POLICY,m.REGISTER)
    m.REGISTER.write_text("PROPOSED_POLICY_SHA256: "+POLICY_SHA+"\n")
    record_verified_freeze(m.POLICY,m.REGISTER)
    verify_record(m.POLICY,m.REGISTER,frozen=True)
    assert "APPROVED_POLICY_SHA256:" not in m.REGISTER.read_text()
    with pytest.raises(PermissionError):
        load_partition("test",allow_test=True)


def test_recovery_identity(tmp_path):
    path=tmp_path/"TEST_USED"
    identity={"model":"first","policy":"pinned","code":"one"}
    with pytest.raises(InterruptedError),read_window(path,identity):
        raise InterruptedError()
    for key in identity:
        with pytest.raises(PermissionError),read_window(path,identity|{key:"changed"}):
            pytest.fail()
    with read_window(path,identity) as state:
        assert state["attempts"]==2
    path.write_text(json.dumps(state|{"status":"completed"}))
    with pytest.raises(PermissionError),read_window(path,identity):
        pytest.fail()


def test_weighted_policy_and_financial_replay():
    p=json.loads((SOURCE/m.POLICY).read_bytes())
    p["sample_prior"]=.5
    # Lower-risk churners have higher value; top 6% spans part of their tied group and then nonchurners.
    y=np.array([1,1,0,0])
    frame=pd.DataFrame(dict(churn=y,avg3rev=[100,100,1,1],eqpdays=[91]*4,months=[12]*4,area=["x"]*4))
    raw=np.array([-1.,-1.,1.,1.])
    result=replay(frame,np.array([.25,.25,.75,.75]),raw,p,[0],[50])
    r=result["targeting"].query("depth==.06 and pi==.018").iloc[0]
    assert np.isclose(r.capture,1) and np.isclose(r.precision,.018/.06)
    assert np.isclose(r.lift,1/.06) and np.isclose(r.expected_churners,1800)
    assert set(result["profit"].depth)=={p["depth"]} and len(result["profit"])==18
    assert result["calibration"].brier.between(0,1).all()
    s=Economics(**p["assumptions"]["base"])
    out=economics(6000,.02,300,s,"conditional")
    expected=6000*(.02*.3*(300-15)-2-.98*.1*15)-2500
    assert out["profit_usd"]==pytest.approx(expected) and expected<0
    from dataclasses import replace
    for k,field in [("break_even_gamma","gamma"),("max_loyal_claim","loyal_claim")]:
        revised=replace(s,**{field:out[k]})
        assert economics(6000,.02,300,revised,"conditional")["profit_usd"]==pytest.approx(0,abs=1e-8)
    with pytest.raises(ValueError):
        check_membership(pd.Series([1,2]),{2},{1,2})


def test_full_synthetic_workflow_and_cached_notebook_path(tmp_path,monkeypatch):
    setup_register(tmp_path,monkeypatch)
    proc=m.MANIFEST.parent
    proc.mkdir(parents=True)
    p=json.loads(m.POLICY.read_bytes())
    rng=np.random.default_rng(42)
    df=pd.DataFrame({c:rng.uniform(1,80,300) for c in RAW})
    df["area"]="Synthetic"
    df["Customer_ID"]=np.arange(300)
    df["churn"]=np.tile([0,1],150)
    dev=df.iloc[:200].copy()
    held=set(range(200,300))
    df.to_parquet(proc/"merged.parquet",index=False)
    (proc/"holdout_ids.json").write_text(json.dumps(dict(holdout_ids=sorted(held),
        id_list_sha256=_id_list_sha256(list(held)),dev_count=200,test_count=100)))
    cal=ScoreMap("none")
    joblib.dump(cal,m.CALIBRATOR)
    oof=pd.DataFrame({"score_xgb":rng.normal(size=200)})
    grid=pd.DataFrame([dict(pi=pi,scenario=sc,offer=offer,profit_usd=0,roi=0)
        for pi in p["population_priors_assumed"].values() for sc in p["assumptions"] for offer in ["conditional","cash"]])
    monkeypatch.setattr(m,"preflight",lambda:(p,dev,engineer(dev),oof,{"logistic":LOGREG},cal,grid,held))
    monkeypatch.setattr(m,"input_identity",lambda *args:dict(policy=POLICY_SHA,calibrator=sha(m.CALIBRATOR)))
    calls=[]
    def counted(*args,**kwargs):
        calls.append(args[0])
        return load_partition(*args,**kwargs)
    monkeypatch.setattr(m,"load_partition",counted)
    report=m.run_m5()
    assert report["rows"]==100 and report["class_counts"]=={"0":50,"1":50}
    assert report["tables"]["model_comparison"][0]["test_auc"]==.5
    assert report["tables"]["model_comparison"][0]["test_lo"]==.5
    assert report["tables"]["model_comparison"][0]["test_hi"]==.5
    assert m.run_m5()==report and calls==["test"]
    with pytest.raises(PermissionError):
        load_partition("test",allow_test=True)
    m.REPORT.write_bytes(b"changed")
    with pytest.raises(PermissionError):
        m.run_m5()
    assert calls==["test"]
