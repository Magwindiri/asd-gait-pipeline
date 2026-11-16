"""Exploratory deep models: same folds and evaluation unit as the
classical models, seeded (reproducible), and a loss history per fold.
Skipped automatically if PyTorch is not installed."""
import numpy as np
import pytest

pytest.importorskip("torch")

from asd_gait.data_simulation import build_dataset  # noqa: E402
from asd_gait.feature_cache import build_feature_caches  # noqa: E402
from asd_gait.deep_models import nested_cv_deep  # noqa: E402


def test_gru_runs_reproducibly_and_logs_losses():
    stats_records, train_records = build_dataset(n_per_group=5, n_variants=2)
    (_, S_o, _, pid_o), (_, S, y_str, pid) = build_feature_caches(stats_records, train_records)
    y = (y_str == "ASD").astype(int)
    a = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1)
    b = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1)
    np.testing.assert_allclose(a["oof"]["original"]["score"], b["oof"]["original"]["score"])
    assert sorted(a["oof"]["original"]["pid"]) == sorted(pid_o)
    assert len(a["loss_history"]) == 5
    assert all(len(h["train_loss"]) == len(h["heldout_loss"]) == 1 for h in a["loss_history"])
