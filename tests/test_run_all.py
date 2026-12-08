"""Command-line contract of run_all.py: the data source must be explicit,
and real data needs file locations (given, or the converted dataset at the default path)."""
import pytest

from asd_gait import run_all
from asd_gait.run_all import parse_args, describe_source


def test_source_is_required():
    with pytest.raises(SystemExit):
        parse_args([])


def test_real_source_needs_file_locations(monkeypatch, tmp_path):
    # no paths given and no converted dataset at the default location
    monkeypatch.setattr(run_all, "DEFAULT_STATS_METADATA", tmp_path / "nonaug" / "metadata.csv")
    monkeypatch.setattr(run_all, "DEFAULT_TRAIN_METADATA", tmp_path / "aug" / "metadata.csv")
    with pytest.raises(SystemExit):
        parse_args(["--source", "real"])


def test_real_source_defaults_to_converted_dataset(monkeypatch, tmp_path):
    stats, train = tmp_path / "nonaug" / "metadata.csv", tmp_path / "aug" / "metadata.csv"
    for f in (stats, train):
        f.parent.mkdir()
        f.write_text("participant_id,group,variant_id,filepath\n")
    monkeypatch.setattr(run_all, "DEFAULT_STATS_METADATA", stats)
    monkeypatch.setattr(run_all, "DEFAULT_TRAIN_METADATA", train)
    args = parse_args(["--source", "real"])
    assert (args.stats_metadata, args.train_metadata) == (str(stats), str(train))


def test_real_source_with_metadata_csvs():
    args = parse_args(["--source", "real", "--stats-metadata", "s.csv", "--train-metadata", "t.csv"])
    assert describe_source(args) == "real: s.csv + t.csv"


def test_synthetic_source():
    assert describe_source(parse_args(["--source", "synthetic"])) == "synthetic"


def test_a_cached_run_reports_where_its_features_came_from(tmp_path, monkeypatch):
    from asd_gait.data_simulation import build_dataset
    from asd_gait.feature_cache import build_feature_caches, save_caches, feature_provenance
    from asd_gait.run_all import get_features
    monkeypatch.chdir(tmp_path)
    stats, train = build_feature_caches(*build_dataset(n_per_group=1, n_variants=1))
    info = save_caches(stats, train, data_source="synthetic")
    *_, features = get_features(parse_args(["--source", "synthetic", "--use-cache"]))
    assert features["from_cache"] is True
    assert features["built_by_code_version"] == info["code_version"]
    # the hashes identify the very arrays that were written to the cache
    assert features["sets"] == feature_provenance(stats, train, False, info)["sets"]


def test_cache_from_the_other_data_source_is_refused(tmp_path, monkeypatch):
    from asd_gait.data_simulation import build_dataset
    from asd_gait.feature_cache import build_feature_caches, save_caches
    from asd_gait.run_all import get_features
    monkeypatch.chdir(tmp_path)
    stats, train = build_feature_caches(*build_dataset(n_per_group=1, n_variants=1))
    save_caches(stats, train, data_source="synthetic")
    args = parse_args(["--source", "real", "--use-cache"])
    with pytest.raises(SystemExit, match="cache holds 'synthetic'"):
        get_features(args)
