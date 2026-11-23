"""Release notebook evidence access and optional independent development reconstruction."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from telecom_poc.config import load_config
from telecom_poc.features import engineer
from telecom_poc.io import merge_tables
from telecom_poc.models import fit_oof, fold_assignments
from telecom_poc.split import _id_list_sha256, load_partition

RAW_HASHES = {"Client.csv":"264a58512dc857fff29e11ef43fd53bc4407be23aac9dcc2c0df23536c800778",
              "Record.csv":"5bd563bb77b357920832510b78d6842060d928cb5de8c0aaf79aa2a647e2271a"}
MANIFEST = "e62761cdb89b34576ae23b370a67415628fdabd859f69610903da98f21ec8533"


def digest(path: Path) -> str:
    """Hash a file without interpreting its contents."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obj(path: str) -> dict:
    return json.loads(Path(path).read_bytes())


def table(stem: str) -> pd.DataFrame:
    names = list(Path("reports/tables").glob(stem+"*.csv"))
    if len(names) != 1:
        raise ValueError(f"Expected one table for {stem}: {names}")
    return pd.read_csv(names[0])


def check() -> dict:
    """Verify M5 aggregate artifacts, configuration, and any supplied frozen binary."""
    marker=Path("data/processed/TEST_USED")
    if digest(marker)!=MANIFEST:
        raise ValueError("Changed M5 manifest")
    state=obj(str(marker))
    if state["status"]!="completed" or state["attempts"]!=1:
        raise ValueError("Unexpected M5 state")
    required={p:h for p,h in state["outputs"].items() if p.startswith("reports/")}
    required.update({"models/policy.json":state["identity"]["policy"],
                     "config/project.yaml":state["identity"]["reference_hashes"]["config/project.yaml"]})
    for path,expected in required.items():
        if digest(Path(path))!=expected:
            raise ValueError("Changed evidence: "+path)
    return {"status":state["status"],"attempts":state["attempts"],"verified_artifacts":len(required),
            "policy_sha256":state["identity"]["policy"],"test_use_sha256":MANIFEST}


def reproduce_development() -> pd.DataFrame:
    """Read permitted raw inputs by frozen development row positions; reconstruct M3 fits."""
    paths=[Path("data/raw")/name for name in RAW_HASHES]
    if not any(p.exists() for p in paths):
        return pd.DataFrame({"mode":["Packaged aggregate evidence"],"development_retraining":["Original CSVs absent"]})
    for p in paths:
        if not p.exists() or digest(p)!=RAW_HASHES[p.name]:
            raise ValueError("Provide both original, unmodified files: "+p.name)
    ids=[pd.read_csv(p,usecols=["Customer_ID"]).Customer_ID for p in paths]
    if not all(s.is_unique for s in ids) or set(ids[0])!=set(ids[1]):
        raise ValueError("Source keys fail one-to-one coverage")
    ordered=np.sort(ids[0].to_numpy())
    mask=np.unpackbits(np.fromfile("m6/partition_mask.bin",dtype=np.uint8))[:len(ordered)].astype(bool)
    hold=ordered[mask].tolist()
    state=obj("data/processed/TEST_USED")["identity"]
    if _id_list_sha256(hold)!=state["holdout"] or _id_list_sha256(ordered[~mask].tolist())!=state["dev_ids"]:
        raise ValueError("Frozen stratified membership mismatch")
    frames=[pd.read_csv(path,skiprows=(np.flatnonzero(keys.isin(hold))+1).tolist(),low_memory=False)
            for path,keys in zip(paths,ids)]
    cfg=load_config()
    with TemporaryDirectory() as tmp:
        proc=Path(tmp)
        merge_tables(*frames,cfg=cfg).to_parquet(proc/"merged.parquet",index=False)
        hp=proc/"holdout_ids.json"
        hp.write_text(json.dumps({"holdout_ids":hold,"id_list_sha256":state["holdout"],"dev_count":len(ordered)-len(hold)}))
        cfg["split"]["holdout_file"]=str(hp)
        cfg["paths"]["processed_dir"]=tmp
        dev=load_partition("dev",cfg)
    policy=obj("models/policy.json")
    x=engineer(dev)
    assert list(x)==policy["features"]
    seed=cfg["project"]["seed"]
    folds=fold_assignments(dev.Customer_ID,dev.churn,seed)
    records=pd.DataFrame({"Customer_ID":dev.Customer_ID,"fold":folds}).to_dict("records")
    frozen=json.dumps({"seed":seed,"n_splits":5,"assignments":records},separators=(",",":")).encode()
    assert hashlib.sha256(frozen).hexdigest()==policy["hashes"]["folds"]
    oof,_,it=fit_oof(x,dev.churn,dev.Customer_ID,folds,seed)
    np.testing.assert_array_equal(it.best_iteration_zero_based,table("tbl_39").best_iteration_zero_based)
    ref=table("tbl_48").set_index("model")
    rows=[]
    for model in ["dummy","logreg","xgb"]:
        auc=roc_auc_score(dev.churn,oof["score_"+model])
        np.testing.assert_allclose(auc,ref.loc[model,"dev_auc"],rtol=0,atol=1e-6)
        rows.append({"model":model,"rows":len(dev),"columns":len(x.columns),"rebuilt_OOF_AUC":auc,
                     "frozen_OOF_AUC":ref.loc[model,"dev_auc"],"within_1e-6":True})
    return pd.DataFrame(rows)

