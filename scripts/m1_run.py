"""M1 data pipeline: load, merge, freeze holdout, write rho, save artifacts."""
import sys
sys.path.insert(0, r"c:\Projects\Retentra\src")

import json
import hashlib
from pathlib import Path

import pandas as pd
import yaml

from telecom_poc.config import load_config, config_hash
from telecom_poc.io import load_raw, merge_tables, save_parquet
from telecom_poc.validate import check_keys, compare_coverage, dtype_report, provenance_facts
from telecom_poc.split import freeze_holdout, load_partition
from telecom_poc.viz import save_table

import os
os.chdir(r"c:\Projects\Retentra")

from telecom_poc.m1_verify import FROZEN, verify_frozen

if any(Path(name).exists() for name in FROZEN):
    verify_frozen()
    print("Verified existing M1 artifacts. Reusing the frozen handoff.")
    raise SystemExit(0)

cfg = load_config()
print("Config loaded. Hash:", config_hash(cfg))

# 1. Load raw
print("\n--- Loading raw data ---")
client, record = load_raw(cfg)
print(f"Client: {client.shape}, Record: {record.shape}")

# 2. Key checks
print("\n--- Key checks ---")
key_info = check_keys(client, record)
print(json.dumps(key_info, indent=2))

cov = compare_coverage(client, record)
print("Coverage:", cov)

# 3. Merge
print("\n--- Merging ---")
merged = merge_tables(client, record, cfg)
print(f"Merged shape: {merged.shape}")

# 4. Save merged.parquet
merged_path = Path(cfg["paths"]["processed_dir"]) / "merged.parquet"
save_parquet(merged, merged_path, overwrite=True)
print(f"Saved: {merged_path}")

# 5. dtype report
print("\n--- Dtype report ---")
dr = dtype_report(merged)
save_table("tbl_01_dtype_report", dr, cfg, overwrite=True)
print("Dtype report saved.")
print(dr.to_string())

# 6. Provenance facts
print("\n--- Provenance facts ---")
facts = provenance_facts(merged, cfg)
print(json.dumps(facts, indent=2))

# Save integrity.json
audit_dir = Path("reports/audit")
audit_dir.mkdir(parents=True, exist_ok=True)
integrity = {**key_info, **facts, "coverage": cov}
with open(audit_dir / "integrity.json", "w") as fh:
    json.dump(integrity, fh, indent=2)
print("Saved: reports/audit/integrity.json")

# 7. Freeze holdout
print("\n--- Freezing holdout ---")
holdout_meta = freeze_holdout(merged, cfg)
print(f"Dev count: {holdout_meta['dev_count']}, Test count: {holdout_meta['test_count']}")
print(f"Dev churn share: {holdout_meta['dev_churn_share']:.4%}")
print(f"Test churn share: {holdout_meta['test_churn_share']:.4%}")
print(f"SHA-256: {holdout_meta['id_list_sha256']}")

# 8. Measure rho (dev churn share) and write to config
rho = holdout_meta["dev_churn_share"]
print(f"\n--- Writing rho = {rho} to config/project.yaml ---")
cfg_path = Path("config/project.yaml")
with cfg_path.open() as fh:
    cfg_text = fh.read()
    cfg_data = yaml.safe_load(cfg_text)

cfg_data["sampling"]["sample_base_rate"] = round(rho, 4)
with cfg_path.open("w") as fh:
    yaml.dump(cfg_data, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)

print(f"Config updated: sampling.sample_base_rate = {round(rho, 4)}")

# Verify load_partition("dev") works
print("\n--- Verifying load_partition('dev') ---")
dev_df = load_partition("dev", cfg=load_config())
print(f"Dev partition shape: {dev_df.shape}")
rho_check = dev_df["churn"].mean()
print(f"Dev churn mean: {rho_check:.6f}")

print("\n=== M1 pipeline complete ===")
