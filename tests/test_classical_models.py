"""Model construction, the XGBoost guard, and the threshold check."""
import numpy as np
import pytest

from asd_gait import classical_models
from asd_gait.classical_models import build_model_and_grid, check_thresholds, encode_labels, MODEL_NAMES


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_build_model_and_grid_tunes_select_k(name):
    pipeline, grid = build_model_and_grid(name)
    assert "select__k" in grid
    assert list(pipeline.named_steps) == ["drop_constant", "scale", "select", "clf"]


def test_missing_xgboost_stops_the_run_instead_of_substituting(monkeypatch):
    monkeypatch.setattr(classical_models, "_HAVE_XGB", False)
    monkeypatch.setattr(classical_models, "ALLOW_XGBOOST_FALLBACK", False)
    with pytest.raises(ImportError, match="xgboost"):
        build_model_and_grid("XGBoost")


def test_xgboost_substitute_is_labelled_when_explicitly_allowed(monkeypatch):
    monkeypatch.setattr(classical_models, "_HAVE_XGB", False)
    monkeypatch.setattr(classical_models, "ALLOW_XGBOOST_FALLBACK", True)
    pipeline, grid = build_model_and_grid("XGBoost")
    assert type(pipeline.named_steps["clf"]).__name__ == "HistGradientBoostingClassifier"
    assert "SUBSTITUTE" in classical_models.display_name("XGBoost")
    assert classical_models.xgboost_status()["is_substitute"] is True


def _pooled(sens, spec, auc, lo_shift=0.1):
    def m(v):
        return {"value": v, "ci95_low": v - lo_shift, "ci95_high": v + lo_shift}
    return {"sensitivity": m(sens), "specificity": m(spec), "auc_roc": m(auc)}


def test_check_thresholds_point_basis():
    assert all(check_thresholds(_pooled(0.85, 0.82, 0.90), basis="point").values())
    assert check_thresholds(_pooled(0.70, 0.82, 0.90), basis="point")["sensitivity_pass"] is False


def test_check_thresholds_ci_lower_basis_is_stricter():
    pooled = _pooled(0.85, 0.85, 0.90)  # lower bounds 0.75 / 0.75 / 0.80
    assert check_thresholds(pooled, basis="ci_lower") == {
        "sensitivity_pass": False, "specificity_pass": False, "auc_roc_pass": True}


def test_encode_labels_maps_asd_to_one():
    np.testing.assert_array_equal(encode_labels(np.array(["ASD", "TD", "ASD"])), [1, 0, 1])
