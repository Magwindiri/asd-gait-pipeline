"""Cache round trip, plus the two guards that stop a cache being misused:
the recorded data source and the feature-extraction version."""
import numpy as np
import pytest

from asd_gait.data_simulation import build_dataset
from asd_gait.feature_cache import (
    build_feature_caches, save_caches, load_stats_cache, load_train_cache, caches_exist,
    StaleCacheError,
)


def test_cache_round_trip_keeps_arrays_and_data_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stats_records, train_records = build_dataset(n_per_group=2, n_variants=2)
    stats, train = build_feature_caches(stats_records, train_records)
    save_caches(stats, train, data_source="synthetic")
    assert caches_exist()

    X_s, S_s, y_s, pid_s, src_s = load_stats_cache()
    X_t, S_t, y_t, pid_t, src_t = load_train_cache()
    for loaded, original in zip((X_s, S_s, y_s, pid_s), stats):
        np.testing.assert_array_equal(loaded, original)
    for loaded, original in zip((X_t, S_t, y_t, pid_t), train):
        np.testing.assert_array_equal(loaded, original)
    assert src_s == src_t == "synthetic"


def test_missing_cache_raises_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert not caches_exist()
    with pytest.raises(FileNotFoundError, match="asd_gait.feature_cache"):
        load_train_cache()
    with pytest.raises(FileNotFoundError, match="asd_gait.feature_cache"):
        load_stats_cache()


def test_cache_from_an_older_version_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    np.savez("cache_train.npz", X=np.zeros((2, 56)), S=np.zeros((2, 1)),
             y=np.array(["ASD", "TD"]), pid=np.array(["a", "b"]))  # old format: no version/source
    with pytest.raises(StaleCacheError, match="rebuild"):
        load_train_cache()
