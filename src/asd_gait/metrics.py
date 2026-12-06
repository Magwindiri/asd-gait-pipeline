"""Shared evaluation helpers used by both model families.

classical_models.py (four sklearn-pipeline models) and deep_models.py
(the three exploratory PyTorch models) report the same six metrics, in
the same two ways, from this one implementation:

  * per outer fold, summarised as a mean with a t-distribution CI across
    the five folds (kept for continuity with earlier reports);
  * pooled over all out-of-fold predictions, with a 95% CI from a
    participant-level bootstrap. This pooled figure is what the Section
    3.6.6 threshold check uses: five folds of about 10 ASD children each
    give a very unstable fold mean, while the pooled estimate uses all
    100 children at once.
"""
from __future__ import annotations
import numpy as np
from scipy import stats as scipy_stats
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score, roc_auc_score, confusion_matrix,
)

from asd_gait.config import (DECISION_THRESHOLD, EVAL_BOOTSTRAP_N, SEEDS,
                            EVALUATION_UNITS, THRESHOLD_J_TOLERANCE as J_TOLERANCE)

METRIC_NAMES = ("accuracy", "sensitivity", "specificity", "precision", "f1", "auc_roc")


def labels_from_scores(y_score: np.ndarray, threshold=DECISION_THRESHOLD) -> np.ndarray:
    """P(ASD) -> 0/1 label. Every model is thresholded the same way here;
    estimator.predict() is NOT used, because for SVC(probability=True) it
    follows the decision function and can disagree with predict_proba.

    `threshold` may be a single cut-off or one per row: pooled
    out-of-fold predictions carry the threshold of the outer fold that
    produced them, because each fold chooses its own."""
    return (np.asarray(y_score) >= np.asarray(threshold)).astype(int)


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray,
                    j_tolerance: float = J_TOLERANCE) -> float:
    """The cut-off on `y_score` that maximises Youden's J
    (sensitivity + specificity - 1), taking the least extreme of the
    cut-offs that are effectively tied for best.

    Section 3.6.6 asks for sensitivity AND specificity >= 0.80, so the
    operating point has to balance the two instead of sitting at a fixed
    0.5. It must be chosen from TRAINING children only - see
    classical_models._tuned_threshold(); choosing it from the held-out
    predictions would be fitting to the test set and would invalidate
    every metric computed from them.

    Candidates are the midpoints between adjacent observed scores, plus
    0.0 and 1.0 at the ends. The scores are assumed to be probabilities
    in [0, 1]: the end points and the tie-break towards
    DECISION_THRESHOLD both depend on that scale.

    Why the tolerance: J is a step function of the cut-off computed from
    only a few dozen training children, so a whole plateau of cut-offs
    shares the maximum and the arg-max alone is unstable - on nearly
    separable data it wanders out to 0.003, which generalises badly even
    though it is optimal in-sample. Among the candidates within
    `j_tolerance` of the best J, the one nearest DECISION_THRESHOLD is
    taken: the least extreme operating point that the training children
    cannot distinguish from the best one. That also makes the choice
    deterministic. j_tolerance=0 restores the plain arg-max."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_true == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float(DECISION_THRESHOLD)
    seen = np.unique(y_score)
    if len(seen) < 2:
        return float(DECISION_THRESHOLD)
    cuts = np.concatenate([[0.0], (seen[:-1] + seen[1:]) / 2.0, [1.0]])
    predicted = y_score[None, :] >= cuts[:, None]
    youden_j = (predicted[:, pos].sum(axis=1) / n_pos
                - predicted[:, ~pos].sum(axis=1) / n_neg)
    tied = np.flatnonzero(youden_j >= youden_j.max() - j_tolerance)
    return float(cuts[tied[np.argmin(np.abs(cuts[tied] - DECISION_THRESHOLD))]])


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """y_true/y_pred are 0 (TD) / 1 (ASD) integer labels; y_score is the
    predicted probability of the positive (ASD) class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "auc_roc": roc_auc_score(y_true, y_score),
    }


def fast_metrics(y_true: np.ndarray, y_score: np.ndarray,
                 threshold=DECISION_THRESHOLD) -> dict:
    """Same six metrics as fold_metrics(), in plain numpy (AUC via the
    rank-sum identity, ties averaged). Used inside the bootstrap, where the
    sklearn versions' input validation would dominate the run time.

    `threshold` may be a single cut-off or one per row."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = y_score >= threshold
    pos = y_true == 1
    tp = np.sum(y_pred & pos); fn = np.sum(~y_pred & pos)
    tn = np.sum(~y_pred & ~pos); fp = np.sum(y_pred & ~pos)
    n_pos, n_neg = tp + fn, tn + fp
    sens = tp / n_pos if n_pos else 0.0
    spec = tn / n_neg if n_neg else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    ranks = rankdata(y_score)
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"accuracy": (tp + tn) / len(y_true), "sensitivity": sens, "specificity": spec,
            "precision": prec, "f1": f1, "auc_roc": auc}


def mean_ci_t(values: np.ndarray,
              bounds: tuple[float, float] | None = (0.0, 1.0)) -> tuple[float, float, float]:
    """Mean and an approximate 95% CI using the t-distribution with
    (k-1) degrees of freedom, per the spec (outer k=5 -> df=4).

    Every metric summarised this way is a proportion, so the interval is
    clipped to `bounds` (pass None to leave it alone). Unclipped, the
    t interval on k=5 folds (df=4, t=2.78) runs past 1.0
    whenever a metric sits near its ceiling: a mean sensitivity of 0.98
    was being reported as [0.924, 1.036], which is not a value a
    sensitivity can take. Clipping does not make the interval honest -
    five folds simply cannot support a tight one - which is why the
    threshold check uses the pooled participant bootstrap instead."""
    mean = float(values.mean())
    sem = float(values.std(ddof=1) / np.sqrt(len(values)))
    tcrit = scipy_stats.t.ppf(0.975, df=len(values) - 1)
    lo, hi = mean - tcrit * sem, mean + tcrit * sem
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return mean, lo, hi


def summarise_folds(fold_metric_dicts: list[dict], metric_names=METRIC_NAMES) -> dict:
    """Turns a list of per-fold fold_metrics() dicts into the
    {metric: {mean, ci95_low, ci95_high, per_fold}} summary shape."""
    summary = {}
    for metric in metric_names:
        vals = np.array([f[metric] for f in fold_metric_dicts])
        mean, lo, hi = mean_ci_t(vals)
        summary[metric] = {"mean": mean, "ci95_low": lo, "ci95_high": hi,
                            "per_fold": vals.tolist()}
    return summary


def pooled_metrics_with_ci(y_true: np.ndarray, y_score: np.ndarray, groups: np.ndarray,
                           thresholds=DECISION_THRESHOLD,
                           n_boot: int = EVAL_BOOTSTRAP_N,
                           seed: int = SEEDS["bootstrap_eval"]) -> dict:
    """Metrics on pooled out-of-fold predictions plus a 95% percentile CI.

    The bootstrap resamples PARTICIPANTS (all of a child's rows together),
    stratified by class so every resample contains both ASD and TD
    children. With one row per child this is an ordinary stratified
    bootstrap; with recording-level rows it keeps a child's seven variants
    together instead of treating them as independent.

    Returns {metric: {"value", "ci95_low", "ci95_high"}, "n_participants",
    "n_rows", "decision_thresholds"}, where "decision_thresholds" is the
    sorted list of distinct cut-offs applied to the pooled rows."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    groups = np.asarray(groups)
    # one threshold per row: pooled predictions come from several outer
    # folds and each fold chooses its own cut-off
    thr = np.broadcast_to(np.asarray(thresholds, dtype=float), y_true.shape)
    point = fold_metrics(y_true, labels_from_scores(y_score, thr), y_score)

    ids = np.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in ids}
    label_of = {g: y_true[rows_of[g][0]] for g in ids}
    ids_asd = np.array([g for g in ids if label_of[g] == 1])
    ids_td = np.array([g for g in ids if label_of[g] == 0])

    rng = np.random.default_rng(seed)
    boot = {m: np.empty(n_boot) for m in METRIC_NAMES}
    for b in range(n_boot):
        pick = np.concatenate([rng.choice(ids_asd, len(ids_asd), replace=True),
                               rng.choice(ids_td, len(ids_td), replace=True)])
        idx = np.concatenate([rows_of[g] for g in pick])
        m = fast_metrics(y_true[idx], y_score[idx], thr[idx])
        for k in METRIC_NAMES:
            boot[k][b] = m[k]

    out = {}
    for k in METRIC_NAMES:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        out[k] = {"value": float(point[k]), "ci95_low": float(lo), "ci95_high": float(hi)}
    out["n_participants"] = int(len(ids))
    out["n_rows"] = int(len(y_true))
    out["decision_thresholds"] = [float(t) for t in np.unique(thr)]
    return out


# ---------------------------------------------------------------------
# Scoring held-out children (shared by classical and deep models)
# ---------------------------------------------------------------------
def empty_oof(have_originals: bool) -> dict:
    units = [u for u in EVALUATION_UNITS if u != "original" or have_originals]
    return {u: {"pid": [], "y": [], "score": [], "threshold": []} for u in units}


def score_held_out(predict_fn, X: np.ndarray, groups: np.ndarray, test_idx: np.ndarray,
                   y: np.ndarray, X_orig: np.ndarray | None, pid_orig: np.ndarray | None) -> dict:
    """Scores one fitted model on the held-out children of one outer fold,
    in every evaluation unit. predict_fn maps an input array to P(ASD).

    Returns {unit: (participant_ids, y_true, score)}:
      "recording"    - each held-out augmented recording
      "variant_mean" - one row per held-out child: mean P(ASD) of its variants
      "original"     - one row per held-out child: P(ASD) of its original,
                       non-augmented recording (only if X_orig is given)
    The original recordings are only ever PREDICTED here - nothing is
    fitted on them."""
    rec_ids = np.asarray(groups)[test_idx]
    rec_y = np.asarray(y)[test_idx]
    rec_scores = np.asarray(predict_fn(X[test_idx]))
    test_children = list(dict.fromkeys(rec_ids))  # stable order, one per child
    child_y = np.array([rec_y[rec_ids == c][0] for c in test_children])
    out = {
        "recording": (rec_ids, rec_y, rec_scores),
        "variant_mean": (np.array(test_children), child_y,
                         np.array([rec_scores[rec_ids == c].mean() for c in test_children])),
    }
    if X_orig is not None:
        lookup = {p: i for i, p in enumerate(pid_orig)}
        missing = [c for c in test_children if c not in lookup]
        if missing:
            raise KeyError(
                f"No original (non-augmented) recording found for {len(missing)} held-out "
                f"participant(s), e.g. {missing[:5]}. Either supply originals for every "
                f"participant or set EVALUATION_UNIT = 'variant_mean' in config.py.")
        rows = [lookup[c] for c in test_children]
        out["original"] = (np.array(test_children), child_y, np.asarray(predict_fn(X_orig[rows])))
    return out


def record_fold(res: dict, fold_record: dict, scored: dict, evaluation_unit: str,
                threshold: float = DECISION_THRESHOLD) -> None:
    """Adds one outer fold to a model's result dict: the fold's metrics in
    the chosen evaluation unit, and every unit's predictions to the
    pooled out-of-fold store.

    `threshold` is the cut-off applied in this fold: chosen per fold by
    classical_models._tuned_threshold for the classical models, or the
    fixed DEEP_DECISION_THRESHOLD for deep_models.py. It is stored on the fold record
    and against every pooled prediction, so the pooled metrics can apply
    each fold's own cut-off and the manifest shows which ones were
    used.

    It also stores the fold's held-out participant IDs ("heldout_pids"),
    so the manifest shows which children each fold scored without having
    to rerun the splitter."""
    threshold = float(threshold)
    ids, y_true, score = scored[evaluation_unit]
    fold_record["decision_threshold"] = threshold
    fold_record["heldout_pids"] = [str(p) for p in scored["variant_mean"][0]]
    fold_record.update(fold_metrics(y_true, labels_from_scores(score, threshold), score))
    res["folds"].append(fold_record)
    for unit, (u_ids, u_y, u_score) in scored.items():
        if unit in res["oof"]:
            res["oof"][unit]["pid"].extend(u_ids)
            res["oof"][unit]["y"].extend(u_y)
            res["oof"][unit]["score"].extend(u_score)
            res["oof"][unit]["threshold"].extend([threshold] * len(u_ids))


if __name__ == "__main__":
    # tiny smoke test with fabricated predictions, no cache file needed
    rng = np.random.default_rng(0)
    y_true = np.array([0, 1] * 10)
    y_score = np.clip(y_true + rng.normal(0, 0.3, 20), 0, 1)
    m = fold_metrics(y_true, labels_from_scores(y_score), y_score)
    print("fold_metrics:", {k: round(v, 3) for k, v in m.items()})
    pooled = pooled_metrics_with_ci(y_true, y_score, np.arange(20), n_boot=200)
    print("pooled auc_roc:", pooled["auc_roc"])
    print("chosen threshold:", choose_threshold(y_true, y_score))
