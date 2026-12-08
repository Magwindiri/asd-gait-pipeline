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


def test_the_file_listing_survives_the_cache(tmp_path, monkeypatch):
    """A --use-cache run must still be able to say which files its features came from."""
    from asd_gait.feature_cache import load_input_files
    monkeypatch.chdir(tmp_path)
    stats, train = build_feature_caches(*build_dataset(n_per_group=1, n_variants=1))
    listing = [{"role": "original", "participant_id": "A001", "group": "ASD",
                "variant_id": None, "path": "/data/A001.csv", "sha256": "ab" * 32, "n_frames": 90}]
    save_caches(stats, train, data_source="real: x + y", input_files=listing)
    assert load_input_files() == listing

    save_caches(stats, train, data_source="synthetic")  # no listing
    assert load_input_files() is None


def test_provenance_hashes_match_between_fresh_and_cached_arrays(tmp_path, monkeypatch):
    """The manifest must be able to show a --use-cache run trained on exactly
    the sequences a fresh run extracted."""
    from asd_gait.feature_cache import feature_provenance, load_build_info, CACHE_VERSION
    monkeypatch.chdir(tmp_path)
    stats, train = build_feature_caches(*build_dataset(n_per_group=2, n_variants=2))
    info = save_caches(stats, train, data_source="synthetic")
    fresh = feature_provenance(stats, train, from_cache=False, info=info)

    loaded_stats = load_stats_cache()[:4]
    loaded_train = load_train_cache()[:4]
    cached = feature_provenance(loaded_stats, loaded_train, from_cache=True,
                                info=load_build_info())

    assert fresh["from_cache"] is False and cached["from_cache"] is True
    assert fresh["sets"] == cached["sets"]
    assert cached["built_at"] == info["built_at"]
    assert cached["built_by_code_version"] == info["code_version"]
    assert cached["feature_extraction_version"] == CACHE_VERSION
    seqs = cached["sets"]["augmented"]
    assert seqs["n_recordings"] == len(train[2]) and seqs["sequence_shape"] == [100, 25, 3]
    assert len(seqs["sha256"]["S_sequences"]) == 64


def test_array_hash_changes_with_values_shape_or_dtype():
    from asd_gait.feature_cache import array_sha256
    a = np.arange(6, dtype=float).reshape(2, 3)
    assert array_sha256(a) == array_sha256(a.copy())
    b = a.copy()
    b[0, 0] += 1e-12
    assert array_sha256(b) != array_sha256(a)
    assert array_sha256(a.reshape(3, 2)) != array_sha256(a)
    assert array_sha256(a.astype(np.float32)) != array_sha256(a)


def test_a_cache_without_build_info_is_explained(tmp_path, monkeypatch):
    from asd_gait.feature_cache import feature_provenance, load_build_info, CACHE_VERSION
    monkeypatch.chdir(tmp_path)
    stats, train = build_feature_caches(*build_dataset(n_per_group=1, n_variants=1))
    for path, (X, S, y, pid) in (("cache_stats.npz", stats), ("cache_train.npz", train)):
        # the format written before build_info was kept
        np.savez(path, X=X, S=S, y=y, pid=pid, data_source=np.array("synthetic"),
                 cache_version=np.array(CACHE_VERSION))
    assert load_build_info() is None
    block = feature_provenance(stats, train, from_cache=True, info=None)
    assert block["built_by_code_version"] is None and "--use-cache" in block["note"]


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
