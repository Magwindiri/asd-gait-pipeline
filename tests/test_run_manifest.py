"""What run_manifest.json has to say for itself: the evidence behind the
Section 3.6.5 test choice, and an explicit record of whether the deep
comparison ran."""
import json

from asd_gait.run_manifest import write_manifest, _stats_block
from asd_gait.stats_tests import H1_LABEL, H0_LABEL, DERIVED_LABEL


def _stats_results():
    return [
        {"feature": "gait_cycle_time_s", "verdict": H1_LABEL, "test_name": "Mann-Whitney U",
         "p_value": 0.003, "p_value_fdr": 0.03, "effect_name": "rank-biserial r",
         "effect_size": 0.34, "effect_ci_low": 0.12, "effect_ci_high": 0.55,
         "moderate_threshold": 0.3, "shapiro_p_asd": 0.004, "shapiro_p_td": 0.01,
         "both_normal": False},
        {"feature": "step_width", "verdict": H0_LABEL, "test_name": "Welch t-test",
         "p_value": 0.4, "p_value_fdr": 0.9, "effect_name": "Cohen's d",
         "effect_size": 0.1, "effect_ci_low": -0.2, "effect_ci_high": 0.4,
         "moderate_threshold": 0.5, "shapiro_p_asd": 0.6, "shapiro_p_td": 0.2,
         "both_normal": True},
        {"feature": "swing_time_pct", "verdict": DERIVED_LABEL,
         "derived_from": "stance_time_pct"},
    ]


def _clf_results():
    pooled = {"original": {"sensitivity": {"value": 0.9, "ci95_low": 0.8, "ci95_high": 1.0},
                            "n_participants": 2, "n_rows": 2,
                            "decision_thresholds": [0.4, 0.6]}}
    summary = {"sensitivity": {"mean": 0.9, "ci95_low": 0.8, "ci95_high": 1.0,
                                "per_fold": [0.9, 0.9]}}
    return {"SelectedByInnerCV": {
        "evaluation_unit": "original", "threshold_selection": "youden_inner",
        "pooled": pooled, "summary": summary,
        "folds": [{"chosen_model": "XGBoost", "decision_threshold": 0.4}],
    }}


def _write(tmp_path, deep_results):
    path = tmp_path / "run_manifest.json"
    write_manifest(data_source="synthetic", stats_results=_stats_results(),
                   clf_results=_clf_results(),
                   final_model={"name": "XGBoost", "best_params": {},
                                "decision_threshold": 0.4},
                   thresh={"sensitivity_pass": True}, xgboost_status={"is_substitute": False},
                   augmentation=None, deep_results=deep_results, path=path)
    return json.loads(path.read_text())


def test_stats_block_keeps_the_evidence_for_the_test_it_chose():
    block = _stats_block(_stats_results())
    assert block["n_features_tested"] == 2
    assert block["tests_used"] == {"Mann-Whitney U": 1, "Welch t-test": 1}
    assert block["n_features_normal_in_both_groups"] == 1
    assert "alpha_normality" in block
    first = block["features"][0]
    # a reader must be able to see WHY Mann-Whitney U was chosen, and how
    # close the call was, not just that it was
    for key in ("shapiro_p_asd", "shapiro_p_td", "both_normal", "moderate_threshold"):
        assert key in first
    assert block["features"][2]["derived_from"] == "stance_time_pct"


def test_a_run_without_deep_models_says_so_rather_than_omitting_them(tmp_path):
    manifest = _write(tmp_path, deep_results=None)
    deep = manifest["exploratory_deep_models"]
    assert deep["run"] is False
    assert deep["models"] is None
    assert "not run" in deep["note"]


def test_a_run_with_deep_models_records_them_under_models(tmp_path):
    deep_results = {"LSTM": {**_clf_results()["SelectedByInnerCV"], "loss_history": [[0.6, 0.5]]}}
    manifest = _write(tmp_path, deep_results=deep_results)
    deep = manifest["exploratory_deep_models"]
    assert deep["run"] is True
    assert deep["models"]["LSTM"]["loss_history"] == [[0.6, 0.5]]


def test_the_manifest_records_how_the_threshold_was_chosen(tmp_path):
    manifest = _write(tmp_path, deep_results=None)
    model = manifest["section_3_6_6_classical_models"]["SelectedByInnerCV"]
    assert model["threshold_selection"] == "youden_inner"
    assert model["folds"][0]["decision_threshold"] == 0.4
    assert model["pooled"]["original"]["decision_thresholds"] == [0.4, 0.6]
    assert manifest["config"]["THRESHOLD_SELECTION"] in ("fixed", "youden_inner")
