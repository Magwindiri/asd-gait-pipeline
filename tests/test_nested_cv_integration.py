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
