"""Step 3.6.1 feature extraction as its own cacheable pipeline stage.

  1. build_feature_caches() - runs feature extraction over both record sets.
  2. save_caches() / load_stats_cache() / load_train_cache() - persistence
     to cache_stats.npz / cache_train.npz.

Every cache records two things besides the arrays:
  * data_source  - "synthetic" or a description of the real files it came
                   from, so a cached run can never be mistaken for the
                   other kind (run_all.py refuses to mix them).
  * cache_version - bumped whenever feature extraction changes, so
                   caches written by an earlier version are rejected with a
                   message asking you to rebuild them. Version 2 used exact
                   DTW everywhere and median-based skeleton scaling;
                   version 3 measures the 9 symmetry_joint_* features after
                   reflecting the right side onto the left in the body
                   frame, instead of on raw left/right coordinates, where
                   the fixed gap between the two sides dominated.

For real data the stats cache also holds the per-file listing of every
recording the features came from (load_input_files()). Caches without it
still load; the manifest then says the listing was not recorded.

classical_models.py, stats_tests.py and deep_models.py each have a
standalone __main__ self-test that loads these files.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

from asd_gait.feature_extraction import extract

DEFAULT_STATS_CACHE = "cache_stats.npz"
DEFAULT_TRAIN_CACHE = "cache_train.npz"
CACHE_VERSION = 3


class StaleCacheError(RuntimeError):
    pass


def build_feature_caches(stats_records: list[dict], train_records: list[dict]):
    """Runs Step 3.6.1 feature extraction over both record sets.

    Returns ((X_stats, S_stats, y_stats, pid_stats), (X_train, S_train, y_train, pid_train)):
      X_stats    : (100, 56) features of the original, non-augmented recordings
      S_stats    : (100, 100, N_JOINTS, 3) their normalised sequences
      y_stats    : (100,) 'ASD'/'TD' labels
      pid_stats  : (100,) participant ids
      X_train    : (700, 56) features of the augmented release
      S_train    : (700, 100, N_JOINTS, 3) normalised sequences (deep models)
      y_train    : (700,) 'ASD'/'TD' labels
      pid_train  : (700,) participant ids, for grouped CV
    """
    def run(records):
        feats, seqs = [], []
        for r in records:
            out = extract(r["sequence"])
            feats.append(out["features"])
            seqs.append(out["sequence_norm"])
        return (np.vstack(feats), np.stack(seqs),
                np.array([r["group"] for r in records]),
                np.array([str(r["participant_id"]) for r in records]))

    return run(stats_records), run(train_records)


def save_caches(stats: tuple, train: tuple, data_source: str,
                stats_path: str | Path = DEFAULT_STATS_CACHE,
                train_path: str | Path = DEFAULT_TRAIN_CACHE,
                input_files: list[dict] | None = None) -> None:
    """input_files (real_data_loader.input_file_listing()) is stored as JSON
    in the stats cache, so a later --use-cache run can still say which
    files its features were extracted from."""
    X_s, S_s, y_s, pid_s = stats
    X_t, S_t, y_t, pid_t = train
    meta = {"data_source": np.array(data_source), "cache_version": np.array(CACHE_VERSION)}
    extra = {} if input_files is None else {"input_files": np.array(json.dumps(input_files))}
    np.savez(stats_path, X=X_s, S=S_s, y=y_s, pid=pid_s, **meta, **extra)
    np.savez(train_path, X=X_t, S=S_t, y=y_t, pid=pid_t, **meta)


def _load(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
             f"{path} not found. Build it first with `python -m asd_gait.feature_cache` "
            f"(synthetic data) or `asd-gait-run --source ...` (writes both caches).")
    data = np.load(path, allow_pickle=False)
    version = int(data["cache_version"]) if "cache_version" in data.files else 1
    if version != CACHE_VERSION or "data_source" not in data.files:
        raise StaleCacheError(
            f"{path} was written by an older version of the feature extraction "
            f"(cache version {version}, current {CACHE_VERSION}). Delete it and rebuild: "
            f"its DTW and scaling differ from the current code.")
    return data


def load_stats_cache(path: str | Path = DEFAULT_STATS_CACHE):
    """Returns (X, S, y, pid, data_source) for the original recordings."""
    d = _load(path)
    return d["X"], d["S"], d["y"], d["pid"], str(d["data_source"])


def load_train_cache(path: str | Path = DEFAULT_TRAIN_CACHE):
    """Returns (X, S, y, pid, data_source) for the augmented release."""
    d = _load(path)
    return d["X"], d["S"], d["y"], d["pid"], str(d["data_source"])


def load_input_files(path: str | Path = DEFAULT_STATS_CACHE) -> list[dict] | None:
    """The per-file listing stored by save_caches(), or None if the cache
    has none (synthetic data, or a cache written before listings were
    kept)."""
    d = _load(path)
    return json.loads(str(d["input_files"])) if "input_files" in d.files else None


def caches_exist(stats_path: str | Path = DEFAULT_STATS_CACHE,
                 train_path: str | Path = DEFAULT_TRAIN_CACHE) -> bool:
    return Path(stats_path).exists() and Path(train_path).exists()


if __name__ == "__main__":
    from asd_gait.data_simulation import build_dataset

    print("Building the SYNTHETIC dataset and running Step 3.6.1 feature extraction...")
    stats_records, train_records = build_dataset()
    stats, train = build_feature_caches(stats_records, train_records)
    save_caches(stats, train, data_source="synthetic")
    print(f"Wrote {DEFAULT_STATS_CACHE} (X {stats[0].shape}) and "
          f"{DEFAULT_TRAIN_CACHE} (X {train[0].shape}, S {train[1].shape}); data_source=synthetic.")
