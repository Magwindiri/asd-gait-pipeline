"""Participant-grouped cross-validation splits shared by every model.

Both model families (classical_models.py and deep_models.py) take their
outer and inner folds from here, so there is one place that decides how
children are assigned to folds, and one guard that refuses to continue if
any child ever appears on both sides of a split.
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from asd_gait.config import OUTER_K, INNER_K, SEEDS


class GroupLeakageError(RuntimeError):
    """Raised when a participant appears in both the training and the
    held-out side of a split."""


def assert_no_group_overlap(groups: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    overlap = set(np.asarray(groups)[train_idx]) & set(np.asarray(groups)[test_idx])
    if overlap:
        raise GroupLeakageError(
            f"{len(overlap)} participant(s) appear in both the training and held-out "
            f"partitions, e.g. {sorted(overlap)[:5]}")


def outer_splits(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Yields (fold_index, train_idx, test_idx) for the outer k=5 loop."""
    cv = StratifiedGroupKFold(n_splits=OUTER_K, shuffle=True, random_state=SEEDS["outer_cv"])
    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        assert_no_group_overlap(groups, train_idx, test_idx)
        yield fold_i, train_idx, test_idx


def inner_cv(fold_i: int) -> StratifiedGroupKFold:
    """The inner k=4 splitter used for tuning inside outer fold `fold_i`."""
    return StratifiedGroupKFold(n_splits=INNER_K, shuffle=True,
                                random_state=SEEDS["inner_cv_base"] + fold_i)


def checked_inner_splits(X: np.ndarray, y: np.ndarray, groups: np.ndarray, fold_i: int) -> list:
    """Inner splits as a list (so GridSearchCV can reuse them), each
    checked for participant overlap."""
    splits = list(inner_cv(fold_i).split(X, y, groups))
    for tr, va in splits:
        assert_no_group_overlap(groups, tr, va)
    return splits
