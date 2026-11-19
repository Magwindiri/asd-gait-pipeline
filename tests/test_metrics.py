"""metrics.py is the module the architecture review's dedup fix
introduced - exercised directly here since classical_models.py and
deep_models.py both now depend on it."""
import numpy as np

from asd_gait.config import DECISION_THRESHOLD
from asd_gait.metrics import (choose_threshold, fold_metrics, mean_ci_t, summarise_folds,
                              fast_metrics)


def test_fold_metrics_on_a_known_confusion_matrix():
    # 2 TD correct, 2 ASD correct, 1 ASD missed (false negative)
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0])
    y_score = np.array([0.1, 0.2, 0.9, 0.8, 0.4])

    m = fold_metrics(y_true, y_pred, y_score)
    assert m["sensitivity"] == 2 / 3   # 2 true positives / 3 actual positives
    assert m["specificity"] == 1.0     # both TD correctly identified
    assert 0.0 <= m["auc_roc"] <= 1.0


def test_mean_ci_t_brackets_the_mean():
    values = np.array([0.80, 0.82, 0.78, 0.81, 0.79])
    mean, lo, hi = mean_ci_t(values)
    assert lo <= mean <= hi
    assert np.isclose(mean, values.mean())


def test_summarise_folds_shape():
    folds = [
        {"accuracy": a, "sensitivity": a, "specificity": a,
         "precision": a, "f1": a, "auc_roc": a}
        for a in (0.7, 0.75, 0.8, 0.72, 0.78)
    ]
    summary = summarise_folds(folds)
    assert set(summary.keys()) == {"accuracy", "sensitivity", "specificity",
                                    "precision", "f1", "auc_roc"}
    for metric_summary in summary.values():
        assert len(metric_summary["per_fold"]) == 5
        assert metric_summary["ci95_low"] <= metric_summary["mean"] <= metric_summary["ci95_high"]


def test_mean_ci_t_is_clipped_to_the_range_a_proportion_can_take():
    """Five folds and t=2.78 push the interval past 1.0 whenever a metric
    sits near its ceiling; a sensitivity of 1.036 is not a thing."""
    values = np.array([1.0, 1.0, 1.0, 0.9, 1.0])
    mean, lo, hi = mean_ci_t(values)
    assert hi == 1.0
    assert 0.0 <= lo <= mean <= 1.0
    # the clipping is a presentation choice, not a change to the maths
    _, _, unclipped_hi = mean_ci_t(values, bounds=None)
    assert unclipped_hi > 1.0


def test_choose_threshold_separates_two_clean_groups():
    y = np.array([0] * 10 + [1] * 10)
    score = np.concatenate([np.linspace(0.05, 0.35, 10), np.linspace(0.65, 0.95, 10)])
    cut = choose_threshold(y, score)
    assert 0.35 < cut < 0.65
    m = fast_metrics(y, score, cut)
    assert m["sensitivity"] == 1.0 and m["specificity"] == 1.0


def test_choose_threshold_handles_scores_that_never_reach_one_half():
    """The defect this fixes: a model can rank well and still put every
    score below 0.5, so the fixed cut-off calls every child TD."""
    y = np.array([0] * 10 + [1] * 10)
    score = np.concatenate([np.linspace(0.02, 0.18, 10), np.linspace(0.25, 0.45, 10)])
    fixed = fast_metrics(y, score, DECISION_THRESHOLD)
    assert fixed["sensitivity"] == 0.0
    tuned = fast_metrics(y, score, choose_threshold(y, score))
    assert tuned["sensitivity"] >= 0.9 and tuned["specificity"] >= 0.9


def test_choose_threshold_is_deterministic_and_falls_back_safely():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    assert choose_threshold(y, score) == choose_threshold(y, score)
    # one class only, or one distinct score: nothing to choose from
    assert choose_threshold(np.zeros(4), score) == DECISION_THRESHOLD
    assert choose_threshold(y, np.full(4, 0.7)) == DECISION_THRESHOLD


def test_choose_threshold_prefers_the_least_extreme_of_the_tied_cut_offs():
    """J is a step function of a few dozen points, so a plateau of
    cut-offs shares the maximum; the plain arg-max can sit at 0.002."""
    y = np.array([0] * 10 + [1] * 10)
    score = np.concatenate([np.full(10, 0.001), np.linspace(0.004, 0.9, 10)])
    argmax_only = choose_threshold(y, score, j_tolerance=0.0)
    forgiving = choose_threshold(y, score, j_tolerance=0.2)
    assert argmax_only < 0.01
    assert forgiving > argmax_only
    # whatever the tolerance, the cut-off still has to be usable
    for cut in (argmax_only, forgiving):
        m = fast_metrics(y, score, cut)
        assert m["sensitivity"] + m["specificity"] - 1 >= 0.7
