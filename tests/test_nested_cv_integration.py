"""End-to-end check of the Section 3.6.6 procedure on a small synthetic
dataset (with tiny grids so it runs in seconds): every child is scored
exactly once per evaluation unit, and the inner-CV choice of algorithm
is recorded for every outer fold."""
import numpy as np

from asd_gait import classical_models
from asd_gait.classical_models import nested_cv_classical, fit_final_model, encode_labels, SELECTED
from asd_gait.data_simulation import build_dataset
from asd_gait.feature_cache import build_feature_caches


def test_nested_cv_scores_every_child_once(monkeypatch):
    monkeypatch.setattr(classical_models, "CLASSICAL_GRIDS", {
        "LogisticRegression": {"clf__C": [1.0]},
        "SVM-RBF": {"clf__C": [1.0], "clf__gamma": ["scale"]},
        "RandomForest": {"clf__n_estimators": [20], "clf__max_depth": [3]},
        "XGBoost": {"clf__n_estimators": [20], "clf__max_depth": [2]},
    })
    monkeypatch.setattr(classical_models, "SELECT_K_GRID", {"select__k": ["all"]})
    stats_records, train_records = build_dataset(n_per_group=10, n_variants=2)
    (X_o, _, _, pid_o), (X, _, y_str, pid) = build_feature_caches(stats_records, train_records)
    y = encode_labels(y_str)

    results = nested_cv_classical(X, y, pid, X_orig=X_o, pid_orig=pid_o)
    sel = results[SELECTED]
    assert len(sel["folds"]) == 5
    assert all(f["chosen_model"] in classical_models.MODEL_NAMES for f in sel["folds"])
    for unit, n_rows in (("original", 20), ("variant_mean", 20), ("recording", 40)):
        oof = sel["oof"][unit]
        assert len(oof["pid"]) == n_rows
        assert sel["pooled"][unit]["n_participants"] == 20
    assert sorted(sel["oof"]["original"]["pid"]) == sorted(pid_o)

    final = fit_final_model(X, y, pid)
    assert final["name"] in classical_models.MODEL_NAMES
    assert set(final["cv_auc_by_model"]) == set(classical_models.MODEL_NAMES)


def test_each_outer_fold_chooses_its_own_threshold(monkeypatch):
    """The cut-off is part of the procedure being estimated: every outer
    fold records one, chosen from its training children, and the pooled
    metrics apply each fold's own."""
    monkeypatch.setattr(classical_models, "CLASSICAL_GRIDS",
                        {"LogisticRegression": {"clf__C": [1.0]}})
    monkeypatch.setattr(classical_models, "SELECT_K_GRID", {"select__k": ["all"]})
    stats_records, train_records = build_dataset(n_per_group=10, n_variants=2)
    (X_o, _, _, pid_o), (X, _, y_str, pid) = build_feature_caches(stats_records, train_records)
    y = encode_labels(y_str)

    results = nested_cv_classical(X, y, pid, X_orig=X_o, pid_orig=pid_o,
                                  model_names=("LogisticRegression",))
    res = results["LogisticRegression"]
    assert res["threshold_selection"] == "youden_inner"
    per_fold = [f["decision_threshold"] for f in res["folds"]]
    assert len(per_fold) == 5
    assert all(0.0 <= t <= 1.0 for t in per_fold)
    # every pooled prediction carries the threshold of the fold it came from
    oof = res["oof"]["original"]
    assert sorted(set(oof["threshold"])) == sorted(set(per_fold))
    assert sorted(res["pooled"]["original"]["decision_thresholds"]) == sorted(set(per_fold))


def test_the_final_model_settles_its_own_threshold(monkeypatch):
    monkeypatch.setattr(classical_models, "CLASSICAL_GRIDS",
                        {"LogisticRegression": {"clf__C": [1.0]}})
    monkeypatch.setattr(classical_models, "SELECT_K_GRID", {"select__k": ["all"]})
    stats_records, train_records = build_dataset(n_per_group=10, n_variants=2)
    (X_o, _, _, pid_o), (X, _, y_str, pid) = build_feature_caches(stats_records, train_records)
    y = encode_labels(y_str)

    tuned = fit_final_model(X, encode_labels(y_str), pid, X_orig=X_o, pid_orig=pid_o,
                            model_names=("LogisticRegression",))
    assert tuned["threshold_selection"] == "youden_inner"
    assert 0.0 <= tuned["decision_threshold"] <= 1.0

    # without the originals there is nothing to calibrate on, so it says so
    fallback = fit_final_model(X, y, pid, model_names=("LogisticRegression",))
    assert fallback["decision_threshold"] == 0.5
    assert "fixed" in fallback["threshold_selection"]
