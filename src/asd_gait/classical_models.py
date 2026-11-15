"""Steps 3.6.2 / 3.6.3 / 3.6.4 / 3.6.6 for the four classical model
families: Logistic Regression, SVM-RBF, Random Forest, XGBoost.

- 3.6.2: model + small hyperparameter grid definitions.
- 3.6.3: nested stratified, participant-grouped CV (outer k=5 / inner k=4).
- 3.6.4: grouping enforced at both CV levels (cv_splits.py checks every
  split for overlap); scaling and the SelectKBest feature filter are fitted
  only on each fold's training participants.
- 3.6.6: six metrics, reported independently of Step 3.6.5.

What is evaluated, and on what
------------------------------
Models TRAIN on the augmented recordings of the training children only.
They are SCORED on the held-out children, one prediction per child, using
config.EVALUATION_UNIT (default: each held-out child's original,
non-augmented recording, which is what the model would receive in use).
The two alternative units are recorded too, for comparison.

How the final model is chosen
-----------------------------
Choosing the algorithm is part of the procedure being evaluated. Inside
every outer fold, the algorithm with the best inner-CV AUC-ROC is picked
using the training children only, and its predictions on the held-out
children form the "SelectedByInnerCV" row. That row is an honest
estimate for the whole pipeline (tune + choose + refit), and it is the
one the deployment threshold check is applied to. The final model is
chosen by the same rule on all 100 children and then refitted.

XGBoost
-------
`xgboost` is required. If it is missing, the run stops, unless
config.ALLOW_XGBOOST_FALLBACK is True, in which case scikit-learn's
HistGradientBoostingClassifier is used and labelled as a substitute
everywhere it is reported.
"""
from __future__ import annotations
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV

from asd_gait.config import (CLASSICAL_GRIDS, SELECT_K_GRID, INNER_K, THRESHOLDS, SEEDS,
                    EVALUATION_UNIT, EVALUATION_UNITS, THRESHOLD_BASIS,
                    ALLOW_XGBOOST_FALLBACK)
from asd_gait.cv_splits import outer_splits, checked_inner_splits
from asd_gait.metrics import (summarise_folds, pooled_metrics_with_ci, score_held_out,
                     record_fold, empty_oof)

try:
    from xgboost import XGBClassifier
    _HAVE_XGB = True
except ImportError:
    _HAVE_XGB = False

POSITIVE_LABEL = "ASD"  # sensitivity == recall on ASD, specificity == recall on TD
MODEL_NAMES = ("LogisticRegression", "SVM-RBF", "RandomForest", "XGBoost")
SELECTED = "SelectedByInnerCV"


def xgboost_status() -> dict:
    """What the 'XGBoost' slot actually contains in this environment."""
    if _HAVE_XGB:
        import xgboost
        return {"estimator": "xgboost.XGBClassifier", "version": xgboost.__version__,
                "is_substitute": False}
    return {"estimator": "sklearn HistGradientBoostingClassifier", "version": None,
            "is_substitute": True}


def display_name(name: str) -> str:
    if name == "XGBoost" and not _HAVE_XGB:
        return "XGBoost slot: HistGradientBoosting SUBSTITUTE (xgboost not installed)"
    return name


def _base_pipeline(clf) -> Pipeline:
    """Shared preprocessing: drop zero-variance features, standardise,
    then a univariate ANOVA-F filter (SelectKBest) - all fitted only on the
    training participants of the fold they are used in."""
    return Pipeline([
        ("drop_constant", VarianceThreshold(threshold=0.0)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif, k=20)),
        ("clf", clf),
    ])


def build_model_and_grid(name: str):
    """Returns (pipeline, grid). Every grid is merged with SELECT_K_GRID
    so the inner CV tunes how many features SelectKBest keeps alongside
    each model's own clf__* hyperparameters."""
    if name == "LogisticRegression":
        return _base_pipeline(LogisticRegression(max_iter=2000)), {**CLASSICAL_GRIDS[name], **SELECT_K_GRID}
    if name == "SVM-RBF":
        clf = SVC(kernel="rbf", probability=True, random_state=SEEDS["model"])
        return _base_pipeline(clf), {**CLASSICAL_GRIDS[name], **SELECT_K_GRID}
    if name == "RandomForest":
        clf = RandomForestClassifier(random_state=SEEDS["model"])
        return _base_pipeline(clf), {**CLASSICAL_GRIDS[name], **SELECT_K_GRID}
    if name == "XGBoost":
        if _HAVE_XGB:
            clf = XGBClassifier(eval_metric="logloss", random_state=SEEDS["model"])
            return _base_pipeline(clf), {**CLASSICAL_GRIDS[name], **SELECT_K_GRID}
        if not ALLOW_XGBOOST_FALLBACK:
            raise ImportError(
                "xgboost is not installed, but XGBoost is one of the four classifiers "
                "reported in the thesis. Install it (pip install -r requirements.txt) "
                "or, for a smoke test only, set ALLOW_XGBOOST_FALLBACK = True in config.py.")
        clf = HistGradientBoostingClassifier(random_state=SEEDS["model"])
        fallback_grid = {"clf__max_iter": CLASSICAL_GRIDS[name]["clf__n_estimators"],
                         "clf__max_depth": CLASSICAL_GRIDS[name]["clf__max_depth"],
                         **SELECT_K_GRID}
        return _base_pipeline(clf), fallback_grid
    raise ValueError(name)


def _positive_scores(estimator, X: np.ndarray) -> np.ndarray:
    return estimator.predict_proba(X)[:, list(estimator.classes_).index(1)]


def nested_cv_classical(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                        X_orig: np.ndarray | None = None, pid_orig: np.ndarray | None = None,
                        model_names=MODEL_NAMES, evaluation_unit: str = EVALUATION_UNIT) -> dict:
    """Outer k=5 participant-grouped CV for the performance estimate; inner
    k=4 participant-grouped CV (inside each outer training partition) for
    tuning each model AND for choosing among the models.

    X, y, groups: the augmented release (recordings, labels 0/1, participant ids).
    X_orig, pid_orig: the original recording of each participant (the
    stats-set features). They are used ONLY to score held-out children,
    never for training or tuning. Required when evaluation_unit == 'original'.

    Returns {name: {"folds": [...], "oof": {unit: {...}}, "summary": ...,
    "pooled": {unit: ...}}} for each model plus SELECTED."""
    if evaluation_unit not in EVALUATION_UNITS:
        raise ValueError(f"evaluation_unit must be one of {EVALUATION_UNITS}")
    if evaluation_unit == "original" and X_orig is None:
        raise ValueError("evaluation_unit='original' needs X_orig/pid_orig (the original recordings).")

    names = list(model_names) + [SELECTED]
    results = {n: {"folds": [], "oof": empty_oof(X_orig is not None)} for n in names}

    for fold_i, train_idx, test_idx in outer_splits(X, y, groups):
        X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups[train_idx]
        inner = checked_inner_splits(X_tr, y_tr, g_tr, fold_i)

        fold_best = None
        for name in model_names:
            pipeline, grid = build_model_and_grid(name)
            search = GridSearchCV(pipeline, grid, cv=inner, scoring="roc_auc", n_jobs=1)
            search.fit(X_tr, y_tr)
            est = search.best_estimator_
            scored = score_held_out(lambda Z, est=est: _positive_scores(est, Z),
                                    X, groups, test_idx, y, X_orig, pid_orig)
            fold_record = {"best_params": search.best_params_,
                           "inner_cv_auc": float(search.best_score_)}
            record_fold(results[name], fold_record, scored, evaluation_unit)
            if fold_best is None or search.best_score_ > fold_best[1]:
                fold_best = (name, float(search.best_score_), search.best_params_, scored)

        chosen, inner_auc, params, scored = fold_best
        record_fold(results[SELECTED], {"chosen_model": chosen, "best_params": params,
                                    "inner_cv_auc": inner_auc}, scored, evaluation_unit)

    for name in names:
        res = results[name]
        res["summary"] = summarise_folds(res["folds"])
        res["pooled"] = {}
        for unit, d in res["oof"].items():
            res["oof"][unit] = {k: np.asarray(v) for k, v in d.items()}
            d = res["oof"][unit]
            res["pooled"][unit] = pooled_metrics_with_ci(d["y"], d["score"], d["pid"])
        res["evaluation_unit"] = evaluation_unit
    return results


def fit_final_model(X_full: np.ndarray, y_full: np.ndarray, groups_full: np.ndarray,
                    model_names=MODEL_NAMES) -> dict:
    """Applies the same rule used inside every outer fold to all 100
    children: tune each model with participant-grouped k=4 CV, pick the
    algorithm with the best CV AUC-ROC, refit it on everything.

    The CV scores here only CHOOSE the configuration; they are never
    reported as performance. The performance estimate for this procedure
    is the SelectedByInnerCV row of nested_cv_classical()."""
    cv = StratifiedGroupKFold(n_splits=INNER_K, shuffle=True, random_state=SEEDS["final_model_cv"])
    splits = list(cv.split(X_full, y_full, groups_full))
    candidates = {}
    for name in model_names:
        pipeline, grid = build_model_and_grid(name)
        search = GridSearchCV(pipeline, grid, cv=splits, scoring="roc_auc", n_jobs=1)
        search.fit(X_full, y_full)
        candidates[name] = search
    chosen = max(candidates, key=lambda n: candidates[n].best_score_)
    return {
        "name": chosen,
        "estimator": candidates[chosen].best_estimator_,
        "best_params": candidates[chosen].best_params_,
        "cv_auc_by_model": {n: float(s.best_score_) for n, s in candidates.items()},
    }


def check_thresholds(pooled: dict, basis: str = THRESHOLD_BASIS) -> dict:
    """Threshold check on POOLED participant-level metrics (see metrics.py).
    basis='point' compares the pooled estimate; basis='ci_lower' compares
    the lower bound of its 95% bootstrap CI."""
    if basis not in ("point", "ci_lower"):
        raise ValueError("basis must be 'point' or 'ci_lower'")
    field = "value" if basis == "point" else "ci95_low"
    return {f"{metric}_pass": bool(pooled[metric][field] >= THRESHOLDS[metric])
            for metric in ("sensitivity", "specificity", "auc_roc")}


def encode_labels(y_str: np.ndarray) -> np.ndarray:
    """'ASD'/'TD' string labels -> 1/0 integers (required by XGBoost and
    used consistently by every metric function)."""
    return (np.asarray(y_str) == "ASD").astype(int)


if __name__ == "__main__":
    from asd_gait.feature_cache import load_train_cache, load_stats_cache
    X, _, y_str, pid, source = load_train_cache()
    X_orig, _, y_orig, pid_orig, _ = load_stats_cache()
    y = encode_labels(y_str)
    print(f"data source: {source}; XGBoost slot: {xgboost_status()}")
    results = nested_cv_classical(X, y, pid, X_orig=X_orig, pid_orig=pid_orig)
    for name, res in results.items():
        p = res["pooled"][EVALUATION_UNIT]
        print(f"\n{display_name(name)}  (pooled, unit={EVALUATION_UNIT}, n={p['n_participants']})")
        for metric in ("sensitivity", "specificity", "auc_roc"):
            m = p[metric]
            print(f"  {metric:12s}: {m['value']:.3f}  95% CI [{m['ci95_low']:.3f}, {m['ci95_high']:.3f}]")
