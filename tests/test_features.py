"""Test source-backed feature eligibility and row-local arithmetic."""
import numpy as np
import pandas as pd
from telecom_poc.features import RAW, engineer, feature_registry, verified_dictionary


def test_features_are_target_free_and_handle_invalid_values():
    data = pd.DataFrame({c:[2.,0.,np.nan] for c in RAW})
    data["eqpdays"] = [60.875,-4.,np.nan]
    data["months"] = [2.,0.,np.nan]
    data["avg3mou"] = [4.,2.,np.nan]
    result = engineer(data)
    pd.testing.assert_frame_equal(result,engineer(data.assign(churn=[1,1,0],Customer_ID=[1,2,3])))
    assert result.dev_age_vs_tenure.iloc[0] == 1
    assert result.usage_trend_3v6.iloc[0] == 2
    assert result.eqpdays.iloc[1:].isna().all()
    assert result.equipment_age_invalid.iloc[1] == 1
    assert result.usage_trend_3v6.iloc[1:].isna().all()
    assert result.history6_missing.iloc[2] == 1
    assert np.isnan(result.contract_window.iloc[2])


def test_verified_source_and_exclusions():
    doc = verified_dictionary().set_index("column")
    assert "31-60 days after observation" in doc.loc["churn","description"]
    assert doc.loc["roam_Mean","description"]=="Mean number of roaming calls"
    assert doc.loc["iwylis_vce_Mean","description"]=="unknown"
    registry = feature_registry(doc.reset_index()).set_index("feature")
    included = registry[registry.decision=="included"]
    assert set(" ".join(included.inputs).split()) <= set(RAW)
    assert not {"ethnic","churn","Customer_ID","fail_rate","rev_per_min"} & set(included.index)
