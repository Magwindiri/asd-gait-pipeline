"""Real-dataset loader - drop-in replacement for data_simulation.build_dataset().

Everything else in the project (feature_extraction.py, stats_tests.py,
classical_models.py, deep_models.py, run_all.py) only ever consumes the
two structures this module produces:

    stats_records: list of 100 dicts - {"participant_id", "group", "sequence",
                    "source_file"}
                    (the unique, non-augmented set, for Step 3.6.5 only)
    train_records: list of 700 dicts - {"participant_id", "group",
                    "variant_id", "sequence", "source_file"}
                    (the augmented release, for Steps 3.6.2-3.6.4/3.6.6)

"source_file" is the absolute path the recording was read from;
input_file_listing() turns both lists into the per-file record that
run_manifest.json keeps.

`sequence` must be a numpy array of shape (n_frames, 25, 3), with the
joint axis in exactly the order of config.JOINT_NAMES (the standard
Kinect v2 25-joint layout). Nothing downstream cares how you produced
that array - this module just gets you there from files on disk.

------------------------------------------------------------------------
Expected file layout (edit the two "metadata CSV" formats below to match
your actual export if it differs - the joint-CSV reader is the part most
likely to need a tweak for your specific Kinect export tool):

1. A metadata CSV per dataset (one for the 100 non-augmented recordings,
   one for the 700 augmented recordings), with columns:

       participant_id, group, variant_id, filepath

   - participant_id: any string/int, consistent across a child's own
     recordings (used for GroupKFold grouping downstream - this is the
     single most important column to get right, since it is what
     prevents participant-level leakage in every later step).
   - group: "ASD" or "TD" (case-insensitive; other spellings like
     "autism"/"td" are also accepted, see GROUP_ALIASES below).
   - variant_id: integer 0-6 for the augmented set; ignored (may be
     blank) for the non-augmented set.
   - filepath: path to that recording's per-frame skeleton CSV, relative
     to the metadata CSV's own directory (or absolute).

2. Each per-frame skeleton CSV has one row per frame and, for every
   joint in config.JOINT_NAMES, three columns named "<Joint>_X",
   "<Joint>_Y", "<Joint>_Z" (case-insensitive; a leading "Joint" prefix,
   e.g. "JointType_SpineBase_X", is also stripped automatically - see
   _match_column()). Extra columns (timestamps, frame numbers, tracking
   confidence, etc.) are ignored.

If your export tool uses a different metadata scheme (e.g. one folder
per participant containing 7 numbered variant files, no CSV index), see
`build_dataset_from_folder_convention()` near the bottom for a
directory-scanning alternative you can adapt instead.
------------------------------------------------------------------------
"""
from __future__ import annotations
import csv
import hashlib
import re
from pathlib import Path

import numpy as np

from asd_gait.config import JOINT_NAMES, N_JOINTS

GROUP_ALIASES = {
    "asd": "ASD", "autism": "ASD", "autistic": "ASD", "1": "ASD",
    "td": "TD", "typical": "TD", "typically developing": "TD",
    "control": "TD", "0": "TD",
}


def normalise_group(raw: str) -> str:
    key = raw.strip().lower()
    if key not in GROUP_ALIASES:
        raise ValueError(
            f"Unrecognised group label '{raw}'. Expected one of ASD/TD "
            f"(or add your own spelling to GROUP_ALIASES in real_data_loader.py)."
        )
    return GROUP_ALIASES[key]


def _normalise_header(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"^jointtype_", "", name)  # some Kinect exports prefix this
    return name


def _match_column(headers_lower: dict, joint: str, axis: str) -> str:
    """Finds the actual CSV column name for <joint>_<axis>, tolerant of
    case and an optional 'JointType_' prefix."""
    wanted = f"{joint.lower()}_{axis.lower()}"
    if wanted in headers_lower:
        return headers_lower[wanted]
    raise KeyError(
        f"Could not find a column for {joint}_{axis.upper()} "
        f"(looked for header '{wanted}', case-insensitive). "
        f"Available headers: {sorted(headers_lower.values())}"
    )


def load_skeleton_sequence(csv_path: str | Path) -> np.ndarray:
    """Reads one per-frame skeleton CSV into a (n_frames, 25, 3) array,
    ordered per config.JOINT_NAMES."""
    csv_path = Path(csv_path)
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} has no header row.")
        headers_lower = {_normalise_header(h): h for h in reader.fieldnames}

        # resolve every column we need once, up front, so a missing joint
        # fails fast with a clear message rather than mid-parse
        column_map = {
            joint: tuple(_match_column(headers_lower, joint, axis) for axis in "xyz")
            for joint in JOINT_NAMES
        }

        rows = list(reader)

    if not rows:
        raise ValueError(f"{csv_path} has a header but no data rows.")

    n_frames = len(rows)
    seq = np.zeros((n_frames, N_JOINTS, 3), dtype=float)
    for i, row in enumerate(rows):
        for j, joint in enumerate(JOINT_NAMES):
            x_col, y_col, z_col = column_map[joint]
            seq[i, j, 0] = float(row[x_col])
            seq[i, j, 1] = float(row[y_col])
            seq[i, j, 2] = float(row[z_col])

    if np.isnan(seq).any():
        raise ValueError(f"{csv_path} produced NaNs after parsing - check for "
                          f"empty cells or non-numeric values in the joint columns.")
    return seq


def _read_metadata(metadata_csv: str | Path) -> list[dict]:
    metadata_csv = Path(metadata_csv)
    base_dir = metadata_csv.parent
    with open(metadata_csv, newline="") as f:
        reader = csv.DictReader(f)
        required = {"participant_id", "group", "filepath"}
        missing = required - {h.strip().lower() for h in (reader.fieldnames or [])}
        if missing:
            raise ValueError(f"{metadata_csv} is missing required column(s): {missing}")
        # re-key rows with lower-cased headers so we're tolerant of casing
        rows = []
        for raw_row in reader:
            row = {k.strip().lower(): v for k, v in raw_row.items()}
            row["_resolved_path"] = (base_dir / row["filepath"]).resolve() \
                if not Path(row["filepath"]).is_absolute() else Path(row["filepath"])
            rows.append(row)
        return rows


def load_stats_records(metadata_csv: str | Path) -> list[dict]:
    """The 100 unique, non-augmented participants (Step 3.6.5 input only)."""
    rows = _read_metadata(metadata_csv)
    records = []
    for row in rows:
        records.append({
            "participant_id": row["participant_id"],
            "group": normalise_group(row["group"]),
            "sequence": load_skeleton_sequence(row["_resolved_path"]),
            "source_file": str(row["_resolved_path"]),
        })
    _validate_stats_records(records)
    return records


def load_train_records(metadata_csv: str | Path) -> list[dict]:
    """The 700-recording augmented release (Steps 3.6.2-3.6.4/3.6.6 input)."""
    rows = _read_metadata(metadata_csv)
    records = []
    for row in rows:
        variant_raw = row.get("variant_id", "")
        records.append({
            "participant_id": row["participant_id"],
            "group": normalise_group(row["group"]),
            "variant_id": int(variant_raw) if str(variant_raw).strip() != "" else None,
            "sequence": load_skeleton_sequence(row["_resolved_path"]),
            "source_file": str(row["_resolved_path"]),
        })
    _validate_train_records(records)
    return records


def _validate_stats_records(records: list[dict]) -> None:
    n = len(records)
    if n != 100:
        print(f"WARNING: expected 100 non-augmented participants, got {n}.")
    ids = [r["participant_id"] for r in records]
    if len(set(ids)) != n:
        raise ValueError("Duplicate participant_id values found in the "
                          "non-augmented metadata - each of the 100 rows "
                          "must be a distinct child.")
    n_asd = sum(r["group"] == "ASD" for r in records)
    if n_asd != n - n_asd:
        print(f"WARNING: group counts are not balanced (ASD={n_asd}, TD={n - n_asd}); "
              "the spec calls for 50/50.")


def _validate_train_records(records: list[dict]) -> None:
    n = len(records)
    if n != 700:
        print(f"WARNING: expected 700 augmented recordings, got {n}.")
    from collections import Counter
    per_participant = Counter(r["participant_id"] for r in records)
    off = {pid: c for pid, c in per_participant.items() if c != 7}
    if off:
        print(f"WARNING: {len(off)} participant(s) do not have exactly 7 "
              f"variants in the augmented set: {off}")


def build_dataset_from_files(stats_metadata_csv: str | Path,
                              train_metadata_csv: str | Path) -> tuple[list[dict], list[dict]]:
    """Drop-in replacement for data_simulation.build_dataset().

    Usage (e.g. in run_all.py):
        from asd_gait.real_data_loader import build_dataset_from_files
        stats_records, train_records = build_dataset_from_files(
            "data/nonaugmented/metadata.csv", "data/augmented/metadata.csv"
        )
    """
    stats_records = load_stats_records(stats_metadata_csv)
    train_records = load_train_records(train_metadata_csv)

    stats_ids = {r["participant_id"] for r in stats_records}
    train_ids = {r["participant_id"] for r in train_records}
    if stats_ids != train_ids:
        only_stats = stats_ids - train_ids
        only_train = train_ids - stats_ids
        print("WARNING: the non-augmented and augmented participant ID sets "
              f"don't match exactly. Only in stats set: {only_stats or 'none'}; "
              f"only in augmented set: {only_train or 'none'}.")

    return stats_records, train_records


# ---------------------------------------------------------------------
# Alternative: plain directory-scanning convention, if you don't want to
# hand-maintain metadata CSVs. Adapt the folder/file naming pattern below
# to whatever your export tool actually produces.
#
# Assumed layout for this alternative:
#   nonaug_root/P001_ASD.csv, P002_TD.csv, ...            (100 files)
#   aug_root/P001_ASD_v0.csv ... P001_ASD_v6.csv, ...     (700 files)
# ---------------------------------------------------------------------
_FOLDER_CONVENTION_RE_NONAUG = re.compile(r"^(?P<pid>.+)_(?P<group>ASD|TD)$", re.IGNORECASE)
_FOLDER_CONVENTION_RE_AUG = re.compile(r"^(?P<pid>.+)_(?P<group>ASD|TD)_v(?P<variant>\d+)$", re.IGNORECASE)


def build_dataset_from_folder_convention(nonaug_root: str | Path,
                                          aug_root: str | Path) -> tuple[list[dict], list[dict]]:
    nonaug_root, aug_root = Path(nonaug_root), Path(aug_root)

    stats_records = []
    for path in sorted(nonaug_root.glob("*.csv")):
        m = _FOLDER_CONVENTION_RE_NONAUG.match(path.stem)
        if not m:
            raise ValueError(f"Filename '{path.name}' doesn't match the expected "
                              f"'<participant_id>_<ASD|TD>.csv' pattern.")
        stats_records.append({
            "participant_id": m.group("pid"),
            "group": normalise_group(m.group("group")),
            "sequence": load_skeleton_sequence(path),
            "source_file": str(path.resolve()),
        })
    _validate_stats_records(stats_records)

    train_records = []
    for path in sorted(aug_root.glob("*.csv")):
        m = _FOLDER_CONVENTION_RE_AUG.match(path.stem)
        if not m:
            raise ValueError(f"Filename '{path.name}' doesn't match the expected "
                              f"'<participant_id>_<ASD|TD>_v<variant>.csv' pattern.")
        train_records.append({
            "participant_id": m.group("pid"),
            "group": normalise_group(m.group("group")),
            "variant_id": int(m.group("variant")),
            "sequence": load_skeleton_sequence(path),
            "source_file": str(path.resolve()),
        })
    _validate_train_records(train_records)

    return stats_records, train_records


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_file_listing(stats_records: list[dict], train_records: list[dict]) -> list[dict] | None:
    """One entry per recording file that went into a run, in load order:
    role ("original" or "augmented"), participant_id, group, variant_id
    (None for originals), absolute path, SHA-256 of the file's bytes, and
    the number of frames read from it.

    The hash identifies the exact file content, so a later run can be
    checked against this one even if files were moved or renamed.

    Returns None when the records did not come from files (the synthetic
    dataset is generated in memory)."""
    roles = (("original", stats_records), ("augmented", train_records))
    if not all("source_file" in r for _, recs in roles for r in recs):
        return None
    return [{
        "role": role,
        "participant_id": str(r["participant_id"]),
        "group": r["group"],
        "variant_id": r.get("variant_id"),
        "path": r["source_file"],
        "sha256": _sha256(r["source_file"]),
        "n_frames": int(r["sequence"].shape[0]),
    } for role, recs in roles for r in recs]


def _write_fake_skeleton_csv(path: Path, n_frames: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    header = ["frame"] + [f"{j}_{axis}" for j in JOINT_NAMES for axis in "XYZ"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for t in range(n_frames):
            row = [t] + list(rng.normal(0, 1, N_JOINTS * 3).round(4))
            writer.writerow(row)


def _self_test() -> int:
    """Builds a tiny fabricated dataset (2 participants) on disk, loads it
    back through both the metadata-CSV path and the folder-naming-convention
    path, and confirms the shapes come out right. No real data needed -
    this only proves the parsing logic itself works before you point it at
    your actual dataset."""
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="real_data_loader_selftest_"))
    try:
        # --- metadata-CSV mode ---
        nonaug_dir = tmp / "nonaug"
        nonaug_dir.mkdir()
        _write_fake_skeleton_csv(nonaug_dir / "p1.csv", n_frames=40, seed=1)
        _write_fake_skeleton_csv(nonaug_dir / "p2.csv", n_frames=45, seed=2)
        with open(nonaug_dir / "metadata.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["participant_id", "group", "variant_id", "filepath"])
            w.writerow(["P001", "ASD", "", "p1.csv"])
            w.writerow(["P002", "TD", "", "p2.csv"])

        aug_dir = tmp / "aug"
        aug_dir.mkdir()
        rows = [["participant_id", "group", "variant_id", "filepath"]]
        for pid, group, seed in (("P001", "ASD", 10), ("P002", "TD", 20)):
            for v in range(7):
                fname = f"{pid}_v{v}.csv"
                _write_fake_skeleton_csv(aug_dir / fname, n_frames=42, seed=seed + v)
                rows.append([pid, group, v, fname])
        with open(aug_dir / "metadata.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)

        stats_records, train_records = build_dataset_from_files(
            nonaug_dir / "metadata.csv", aug_dir / "metadata.csv"
        )
        assert len(stats_records) == 2 and len(train_records) == 14
        assert stats_records[0]["sequence"].shape == (40, N_JOINTS, 3)
        print("[metadata-CSV mode] OK - "
              f"{len(stats_records)} non-augmented, {len(train_records)} augmented, "
              f"first sequence shape {stats_records[0]['sequence'].shape}")

        # --- folder-naming-convention mode ---
        conv_nonaug = tmp / "conv_nonaug"
        conv_nonaug.mkdir()
        _write_fake_skeleton_csv(conv_nonaug / "P001_ASD.csv", n_frames=40, seed=1)
        _write_fake_skeleton_csv(conv_nonaug / "P002_TD.csv", n_frames=45, seed=2)

        conv_aug = tmp / "conv_aug"
        conv_aug.mkdir()
        for pid, group, seed in (("P001", "ASD", 10), ("P002", "TD", 20)):
            for v in range(7):
                _write_fake_skeleton_csv(conv_aug / f"{pid}_{group}_v{v}.csv",
                                          n_frames=42, seed=seed + v)

        stats2, train2 = build_dataset_from_folder_convention(conv_nonaug, conv_aug)
        assert len(stats2) == 2 and len(train2) == 14
        print("[folder-convention mode] OK - "
              f"{len(stats2)} non-augmented, {len(train2)} augmented, "
              f"first sequence shape {stats2[0]['sequence'].shape}")

        print("\nSelf-test passed. Point --stats-metadata/--train-metadata or "
              "--nonaug-root/--aug-root at your real files to load your actual dataset.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.split("---")[0])
    parser.add_argument("--stats-metadata", help="metadata CSV for the 100 non-augmented recordings")
    parser.add_argument("--train-metadata", help="metadata CSV for the 700 augmented recordings")
    parser.add_argument("--nonaug-root", help="alternative: folder of <id>_<ASD|TD>.csv files")
    parser.add_argument("--aug-root", help="alternative: folder of <id>_<ASD|TD>_v<n>.csv files")
    args = parser.parse_args()

    if args.stats_metadata and args.train_metadata:
        stats_records, train_records = build_dataset_from_files(
            args.stats_metadata, args.train_metadata
        )
    elif args.nonaug_root and args.aug_root:
        stats_records, train_records = build_dataset_from_folder_convention(
            args.nonaug_root, args.aug_root
        )
    else:
        print("No paths given - running a self-test with fabricated CSVs "
              "so you can confirm the parsing logic works before pointing "
              "it at your real dataset:\n")
        sys.exit(_self_test())

    print(f"Loaded {len(stats_records)} non-augmented participants "
          f"({sum(r['group'] == 'ASD' for r in stats_records)} ASD)")
    print(f"Loaded {len(train_records)} augmented recordings "
          f"({len(set(r['participant_id'] for r in train_records))} unique participants)")
    print(f"Example sequence shape: {stats_records[0]['sequence'].shape}")
