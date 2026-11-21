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


def test_xgb_loss_history_matches_xgboosts_own_eval_log():
    """The per-round curve computed from the fitted booster must equal the
    one XGBoost itself logs with eval_set, and must not need a refit."""
    pytest.importorskip("xgboost")
    from asd_gait.classical_models import xgb_loss_history

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 8))
    y = (X[:, 0] + rng.normal(0, 0.8, 120) > 0).astype(int)
    X_tr, y_tr, X_te, y_te = X[:90], y[:90], X[90:], y[90:]

    pipeline, _ = build_model_and_grid("XGBoost")
    pipeline.set_params(clf__n_estimators=25, clf__max_depth=3, select__k="all")
    pipeline.fit(X_tr, y_tr)
    hist = xgb_loss_history(pipeline, X_tr, y_tr, X_te, y_te)

    assert len(hist["train_loss"]) == len(hist["heldout_loss"]) == 25
    assert hist["train_loss"][-1] < hist["train_loss"][0]  # it is learning

    # reference: XGBoost's own eval log from an identical, eval_set-logged fit
    prep = pipeline[:-1]
    ref = classical_models.clone(pipeline.named_steps["clf"])
    ref.fit(prep.transform(X_tr), y_tr, verbose=False,
            eval_set=[(prep.transform(X_tr), y_tr), (prep.transform(X_te), y_te)])
    log = ref.evals_result()
    np.testing.assert_allclose(hist["train_loss"], log["validation_0"]["logloss"], atol=1e-5)
    np.testing.assert_allclose(hist["heldout_loss"], log["validation_1"]["logloss"], atol=1e-5)


def test_xgb_loss_history_is_none_for_the_substitute(monkeypatch):
    monkeypatch.setattr(classical_models, "_HAVE_XGB", False)
    monkeypatch.setattr(classical_models, "ALLOW_XGBOOST_FALLBACK", True)
    pipeline, _ = build_model_and_grid("XGBoost")
    X = np.random.default_rng(1).normal(size=(40, 4))
    y = np.array([0, 1] * 20)
    pipeline.set_params(select__k="all").fit(X, y)
    assert classical_models.xgb_loss_history(pipeline, X, y, X, y) is None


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


def test_the_svc_deprecation_warning_is_traded_for_one_note():
    """sklearn raises it once per SVC fit (~600 times a run) and no
    "once"/"default" filter survives sklearn's per-fit catch_warnings, so
    it is suppressed outright and the note stands in for it."""
    import warnings
    from sklearn.svm import SVC
    from asd_gait.classical_models import silence_svc_probability_warning

    X = np.random.default_rng(0).normal(size=(30, 3))
    y = np.array([0, 1] * 15)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        note = silence_svc_probability_warning()
        for _ in range(3):
            SVC(probability=True).fit(X, y)
        warnings.warn("something else entirely", FutureWarning)

    messages = [str(w.message) for w in caught]
    assert not [m for m in messages if "`probability` parameter" in m]
    # unrelated FutureWarnings must still get through
    assert any("something else entirely" in m for m in messages)
    assert "CalibratedClassifierCV" in note and "1.11" in note
