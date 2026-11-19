"""Held-out scoring and pooled metrics: the model is trained on augmented
recordings, scored per child, and original recordings are only ever
predicted - never fitted."""
import numpy as np
import pytest

from asd_gait.metrics import (score_held_out, pooled_metrics_with_ci, labels_from_scores,
                              fast_metrics)


def _setup():
    pid = np.repeat(["A", "B", "C", "D"], 3)            # 4 children x 3 variants
    y = np.repeat([1, 0, 1, 0], 3)
    X = np.arange(len(pid), dtype=float).reshape(-1, 1)
    X_orig = np.array([[100.0], [200.0], [300.0], [400.0]])
    pid_orig = np.array(["A", "B", "C", "D"])
    return X, y, pid, X_orig, pid_orig


def test_held_out_scoring_units():
    X, y, pid, X_orig, pid_orig = _setup()
    test_idx = np.flatnonzero(np.isin(pid, ["B", "C"]))
    seen = []

    def predict(Z):
        seen.append(Z.copy())
        return np.full(len(Z), 0.5) if Z[0, 0] < 100 else Z[:, 0] / 1000.0

    out = score_held_out(predict, X, pid, test_idx, y, X_orig, pid_orig)
    ids, y_rec, _ = out["recording"]
    assert len(ids) == 6
    ids, y_child, s = out["variant_mean"]
    assert list(ids) == ["B", "C"] and list(y_child) == [0, 1]
    ids, y_child, s = out["original"]
    assert list(ids) == ["B", "C"]
    np.testing.assert_allclose(s, [0.2, 0.3])  # only B's and C's originals were scored
    np.testing.assert_array_equal(seen[1][:, 0], [200.0, 300.0])


def test_missing_original_raises_clear_error():
    X, y, pid, X_orig, pid_orig = _setup()
    test_idx = np.flatnonzero(pid == "D")
    with pytest.raises(KeyError, match="variant_mean"):
        score_held_out(lambda Z: np.zeros(len(Z)), X, pid, test_idx, y, X_orig[:3], pid_orig[:3])


def test_pooled_metrics_ci_brackets_point_and_resamples_children():
    rng = np.random.default_rng(0)
    y = np.array([1] * 50 + [0] * 50)
    score = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 100), 0, 1)
    pooled = pooled_metrics_with_ci(y, score, np.arange(100), n_boot=300)
    for k in ("sensitivity", "specificity", "auc_roc"):
        assert pooled[k]["ci95_low"] <= pooled[k]["value"] <= pooled[k]["ci95_high"]
    assert pooled["n_participants"] == 100


def test_labels_use_the_configured_threshold():
    np.testing.assert_array_equal(labels_from_scores(np.array([0.49, 0.5, 0.9])), [0, 1, 1])


def test_fast_metrics_match_sklearn_versions():
    from asd_gait.metrics import fast_metrics, fold_metrics
    rng = np.random.default_rng(4)
    for _ in range(20):
        y = rng.integers(0, 2, 60); y[:2] = [0, 1]
        s = np.round(rng.random(60), 1)  # rounding creates ties
        a = fast_metrics(y, s)
        b = fold_metrics(y, labels_from_scores(s), s)
        for k in a:
            assert np.isclose(a[k], b[k]), k


def test_pooled_metrics_apply_each_folds_own_threshold():
    """Pooled out-of-fold predictions come from five outer folds, each
    with its own cut-off, so the threshold travels with the row."""
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    # first four rows came from a fold that chose 0.25, the rest from one that chose 0.65
    thresholds = np.array([0.25] * 4 + [0.65] * 4)
    pooled = pooled_metrics_with_ci(y, score, np.arange(8), thresholds, n_boot=50)
    assert pooled["decision_thresholds"] == [0.25, 0.65]
    expected = fast_metrics(y, score, thresholds)
    assert pooled["sensitivity"]["value"] == expected["sensitivity"]
    assert pooled["specificity"]["value"] == expected["specificity"]
    # and that is not what a single cut-off would have given
    assert pooled["sensitivity"]["value"] != fast_metrics(y, score, 0.5)["sensitivity"]


def test_pooled_metrics_default_to_the_fixed_threshold():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.2, 0.4, 0.6, 0.8])
    pooled = pooled_metrics_with_ci(y, score, np.arange(4), n_boot=25)
    assert pooled["decision_thresholds"] == [0.5]
