"""The participant-grouping safeguard: no child may ever appear on both
sides of an outer or inner split."""
import numpy as np
import pytest

from asd_gait.config import OUTER_K
from asd_gait.cv_splits import (outer_splits, checked_inner_splits, assert_no_group_overlap,
                       GroupLeakageError)


def _toy(n_children=40, n_variants=7):
    pid = np.repeat([f"P{i:03d}" for i in range(n_children)], n_variants)
    y = np.repeat(np.arange(n_children) % 2, n_variants)
    X = np.random.default_rng(0).normal(size=(len(pid), 3))
    return X, y, pid


def test_outer_and_inner_splits_never_share_a_child():
    X, y, pid = _toy()
    seen_test = []
    for fold_i, tr, te in outer_splits(X, y, pid):
        assert not set(pid[tr]) & set(pid[te])
        seen_test.extend(set(pid[te]))
        for itr, iva in checked_inner_splits(X[tr], y[tr], pid[tr], fold_i):
            assert not set(pid[tr][itr]) & set(pid[tr][iva])
    # every child is held out exactly once across the outer folds
    assert sorted(seen_test) == sorted(set(pid))
    assert fold_i == OUTER_K - 1


def test_all_variants_of_a_child_stay_together():
    X, y, pid = _toy()
    for _, tr, te in outer_splits(X, y, pid):
        for child in set(pid[te]):
            assert np.all(np.isin(np.flatnonzero(pid == child), te))


def test_overlap_guard_raises():
    pid = np.array(["a", "a", "b", "b"])
    with pytest.raises(GroupLeakageError):
        assert_no_group_overlap(pid, np.array([0, 2]), np.array([1, 3]))
