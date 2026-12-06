"""Thin pytest wrapper around real_data_loader's own fixture-based self
check, so `pytest` alone exercises it instead of requiring a separate
manual `python3 real_data_loader.py` run."""
import csv
import hashlib

from asd_gait.real_data_loader import (_self_test, _write_fake_skeleton_csv,
                                       build_dataset_from_files,
                                       build_dataset_from_folder_convention, input_file_listing)


def test_real_data_loader_self_test_passes():
    assert _self_test() == 0


def _metadata_dataset(tmp_path):
    """2 children: one original each, plus 2 variants each."""
    (tmp_path / "nonaug").mkdir()
    (tmp_path / "aug").mkdir()
    nonaug = [["participant_id", "group", "variant_id", "filepath"]]
    aug = [["participant_id", "group", "variant_id", "filepath"]]
    for i, (pid, group) in enumerate((("A001", "ASD"), ("T001", "TD"))):
        _write_fake_skeleton_csv(tmp_path / "nonaug" / f"{pid}.csv", n_frames=30 + i, seed=i)
        nonaug.append([pid, group, "", f"{pid}.csv"])
        for v in range(2):
            _write_fake_skeleton_csv(tmp_path / "aug" / f"{pid}_v{v}.csv", n_frames=20, seed=10 + v)
            aug.append([pid, group, v, f"{pid}_v{v}.csv"])
    for folder, rows in (("nonaug", nonaug), ("aug", aug)):
        with open(tmp_path / folder / "metadata.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
    return build_dataset_from_files(tmp_path / "nonaug" / "metadata.csv",
                                    tmp_path / "aug" / "metadata.csv")


def test_file_listing_records_role_participant_path_hash_and_frames(tmp_path):
    listing = input_file_listing(*_metadata_dataset(tmp_path))
    assert [f["role"] for f in listing] == ["original"] * 2 + ["augmented"] * 4

    first = listing[0]
    assert (first["participant_id"], first["group"], first["variant_id"]) == ("A001", "ASD", None)
    assert first["path"] == str((tmp_path / "nonaug" / "A001.csv").resolve())
    assert first["n_frames"] == 30
    assert first["sha256"] == hashlib.sha256((tmp_path / "nonaug" / "A001.csv").read_bytes()).hexdigest()

    # augmented rows keep metadata order: A001 v0, A001 v1, T001 v0, T001 v1
    assert [(f["participant_id"], f["variant_id"]) for f in listing[2:]] == [
        ("A001", 0), ("A001", 1), ("T001", 0), ("T001", 1)]
    assert listing[3]["path"].endswith("A001_v1.csv")


def test_file_listing_works_for_the_folder_convention(tmp_path):
    (tmp_path / "n").mkdir()
    (tmp_path / "a").mkdir()
    _write_fake_skeleton_csv(tmp_path / "n" / "P1_ASD.csv", n_frames=25, seed=0)
    _write_fake_skeleton_csv(tmp_path / "a" / "P1_ASD_v0.csv", n_frames=25, seed=1)
    listing = input_file_listing(*build_dataset_from_folder_convention(tmp_path / "n", tmp_path / "a"))
    assert [(f["role"], f["participant_id"], f["variant_id"]) for f in listing] == [
        ("original", "P1", None), ("augmented", "P1", 0)]


def test_synthetic_records_have_no_file_listing():
    from asd_gait.data_simulation import build_dataset
    assert input_file_listing(*build_dataset(n_per_group=1, n_variants=1)) is None
