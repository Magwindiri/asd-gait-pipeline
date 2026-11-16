"""metrics.py is the module the architecture review's dedup fix
introduced - exercised directly here since classical_models.py and
deep_models.py both now depend on it."""
import numpy as np

from asd_gait.metrics import fold_metrics, mean_ci_t, summarise_folds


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
