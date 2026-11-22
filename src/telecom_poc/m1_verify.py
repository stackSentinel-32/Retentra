"""Read-only verification of this assignment's frozen M1 artifacts."""
import hashlib
from pathlib import Path

FROZEN = {
    "data/processed/holdout_ids.json": "83ffc05bab675d595a2a60d257f9ca754a6af2a58f76572d937b1c0948d78771",
    "data/processed/merged.parquet": "b60910aa687b78f50bc9c58ccf7802d827a53c05143d830325720d327f3ab785",
    "reports/tables/tbl_01_dtype_report.csv": "3257f19edbb87c306623748f0c0f43fe12336f08482845b0c84a9a91cad7013e",
    "reports/audit/integrity.json": "06f3f6958dd9f01fd0ad1666ce4737d231013db702c76883940c14fd85763d93",
}


def verify_frozen() -> list[str]:
    """Verify byte-for-byte agreement with the M1 handoff before reuse."""
    for name, expected in FROZEN.items():
        with Path(name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen artifact changed: {name}")
    return list(FROZEN)
