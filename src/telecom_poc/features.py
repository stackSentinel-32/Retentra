"""M3 documentation, eligibility decisions and row-local features."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

OVERVIEW = Path("data/raw/ENG_Company _A_ Dataset Overview.docx")
HISTORY = [f"avg{n}{measure}" for n in (3, 6) for measure in ("mou", "qty", "rev")]
RAW = ["eqpdays", "months", "hnd_price", *HISTORY]
# Required inputs, calculation, interpretation, hypothesis, status.
CANDIDATES = {
    "dev_age_months": ("eqpdays", "eqpdays / 30.4375", "Approximate age of current equipment in months", "H3", "duplicate scale of eqpdays"),
    "dev_age_vs_tenure": ("eqpdays months", "eqpdays / (30.4375 * months)", "Equipment age relative to service tenure", "H3", "included"),
    "fail_rate": ("drop_blk_Mean attempt_Mean", "drop_blk_Mean / attempt_Mean", "Failed calls per attempt", "H7", "window unresolved"),
    "drop_rate_vce": ("drop_vce_Mean plcd_vce_Mean", "drop_vce_Mean / plcd_vce_Mean", "Dropped voice calls per attempted voice call", "H7", "window unresolved"),
    "care_any": ("custcare_Mean", "custcare_Mean > 0", "Recorded care calls", "H5", "window unresolved"),
    "overage_share": ("ovrrev_Mean rev_Mean", "ovrrev_Mean / rev_Mean", "Overage share of revenue", "H6", "window unresolved"),
    "has_overage": ("ovrrev_Mean", "ovrrev_Mean > 0", "Recorded overage charge", "H6", "window unresolved"),
    "rev_per_min": ("rev_Mean mou_Mean", "rev_Mean / mou_Mean", "Revenue per minute", "E4", "window unresolved"),
    "usage_trend_3v6": ("avg3mou avg6mou", "avg3mou / avg6mou", "Recent usage relative to overlapping six-month average", "H4", "included"),
    "usage_recent_vs3": ("mou_Mean avg3mou", "mou_Mean / avg3mou", "Recent usage relative to previous three months", "H4", "window unresolved"),
    "handsets_per_year": ("phones months", "12 * phones / months", "Annualized handsets issued", "H3", "issuance cutoff unresolved"),
    "hh_active_ratio": ("actvsubs uniqsubs", "actvsubs / uniqsubs", "Active share of household subscriptions", "E1", "household count cutoff unresolved"),
    "contract_window": ("months", "10 <= months <= 12", "Tenure near first anniversary; proxy only", "E7", "included"),
    "equipment_age_invalid": ("eqpdays", "eqpdays < 0", "Negative recorded equipment age", "C3", "included"),
    "history6_missing": ("avg6mou avg6qty avg6rev", "all three previous-six-month inputs missing", "Six-month history unavailable", "C1", "included"),
}


def verified_dictionary() -> pd.DataFrame:
    """Match Word table cells to the frozen M2 column inventory."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(OVERVIEW) as doc:
        root = ET.fromstring(doc.read("word/document.xml"))
    mapping = {}
    for row in root.findall(".//w:tbl/w:tr", ns)[1:]:
        name, desc = ["".join(t.text or "" for t in cell.findall(".//w:t", ns))
                      for cell in row.findall("w:tc", ns)]
        if name in mapping:
            raise ValueError(f"Duplicate overview row {name}")
        mapping[name] = desc if desc and desc != "NaN" else "unknown"
    inventory = pd.read_csv("reports/tables/tbl_02_dictionary.csv")
    if set(inventory.column) != set(mapping):
        raise ValueError("Overview and frozen schema differ")
    inventory["description"] = inventory.column.map(mapping)
    inventory["documentation"] = OVERVIEW.name
    inventory["measurement_window"] = inventory.column.map(timing)
    return inventory


def timing(name: str) -> str:
    """Conservative observation-date interpretation of the overview wording."""
    if name == "churn":
        return "31-60 days after observation"
    if name in HISTORY:
        return f"previous {name[3]} months relative to observation"
    if name in RAW:
        return "current equipment or accrued tenure at observation (interpretation)"
    return "unresolved"


def feature_registry(dictionary: pd.DataFrame) -> pd.DataFrame:
    """Document raw and engineered candidates, including all exclusions."""
    rows = []
    for r in dictionary.itertuples():
        status = {"ethnic": "fairness exclusion", "Customer_ID": "join key", "churn": "post-snapshot target"}.get(
            r.column, "included" if r.column in RAW else "availability unresolved")
        rows.append((r.column, r.column, r.column, r.description, "O1", timing(r.column), status))
    for name, (cols, formula, meaning, hyp, status) in CANDIDATES.items():
        if not set(cols.split()).issubset(dictionary.column):
            raise ValueError(f"Missing input for {name}")
        available = "from eligible inputs at observation" if set(cols.split()) <= set(RAW) else "unresolved"
        rows.append((name, cols, formula, meaning, hyp, available, status))
    frame = pd.DataFrame(rows, columns=["feature","inputs","formula","meaning","hypothesis","availability","decision"])
    frame["missing_handling"] = np.where(frame.decision == "included",
        "propagate missing; linear fold median + indicator / tree native missing", "unused")
    frame.loc[frame.feature=="history6_missing","missing_handling"]="one for jointly missing inputs"
    return frame


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    """Transform an explicit allowlist without using labels, IDs or cohort statistics."""
    x = frame[RAW].copy().astype(float)
    age = x.eqpdays
    x["equipment_age_invalid"] = age.lt(0).astype(float).mask(age.isna())
    x["eqpdays"] = age.mask(age < 0)
    x["dev_age_vs_tenure"] = x.eqpdays / (30.4375*x.months.where(x.months > 0))
    x["usage_trend_3v6"] = x.avg3mou / x.avg6mou.where(x.avg6mou > 0)
    x["contract_window"] = x.months.between(10,12).astype(float).mask(x.months.isna())
    x["history6_missing"] = x[["avg6mou","avg6qty","avg6rev"]].isna().all(axis=1).astype(float)
    return x.replace([np.inf,-np.inf],np.nan)
