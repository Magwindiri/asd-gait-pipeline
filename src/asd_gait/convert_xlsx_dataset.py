"""
Convert the Kinect-v2 xlsx gait dataset into the CSV + metadata layout that
real_data_loader.build_dataset_from_files() reads.

Input layout (dataset root):
    Typical/<n>/video/<m>.xlsx                         original recording
    Typical/<n>/augmentation_v2/<k>/<m>.xlsx           augmented variant k = 1..7
    Autism/children with ASD/<n>/...                   same, ASD group

Each xlsx has one header row of joint names (each spanning its X, Y, Z
columns), then one row per frame. Extra columns (timestamp, angle series,
gait scalars, QA flags) are ignored.

Output (--out, default src/asd_gait/data/real):
    nonaug/<pid>.csv, nonaug/metadata.csv              100 originals
    aug/<pid>_v<k>.csv, aug/metadata.csv               700 augmented

Usage:
    python -m asd_gait.convert_xlsx_dataset --dataset-root "D:\\CPUT\\Masters\\Proposal\\Dataset"
    asd-gait-run --source real
"""
from __future__ import annotations
import argparse
import csv
import re
import sys
from pathlib import Path

import openpyxl

from asd_gait.config import JOINT_NAMES

# the dataset's spelling -> config.JOINT_NAMES spelling
XLSX_JOINT_ALIASES = {"Midspain": "SpineMid"}

GROUP_DIRS = {"TD": ("Typical", "T"), "ASD": (str(Path("Autism") / "children with ASD"), "A")}
POSITION_FILE_RE = re.compile(r"^\d+\.xlsx$")

# same folder run_all.DEFAULT_REAL_ROOT reads from
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "real"


def _position_file(folder: Path) -> Path:
    """The single <m>.xlsx in a folder (not <m>_2d.xlsx or <m>features.xlsx)."""
    hits = [f for f in folder.glob("*.xlsx") if POSITION_FILE_RE.match(f.name)]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one <n>.xlsx in {folder}, found {[f.name for f in hits]}")
    return hits[0]


def read_xlsx_skeleton(path: Path) -> list[list[float]]:
    """Returns one row per frame with 75 values ordered per config.JOINT_NAMES x XYZ."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(wb[wb.sheetnames[0]].iter_rows(values_only=True))
    finally:
        wb.close()
    header = rows[0]
    start = {}
    for idx, name in enumerate(header):
        if isinstance(name, str):
            name = XLSX_JOINT_ALIASES.get(name.strip(), name.strip())
            start.setdefault(name, idx)
    missing = [j for j in JOINT_NAMES if j not in start]
    if missing:
        raise KeyError(f"{path}: missing joint column(s) {missing}")
    cols = [start[j] + a for j in JOINT_NAMES for a in range(3)]

    frames = []
    for r_i, row in enumerate(rows[1:], start=2):
        vals = [row[c] if c < len(row) else None for c in cols]
        if all(v is None for v in vals):
            continue  # trailing blank rows
        if any(not isinstance(v, (int, float)) for v in vals):
            raise ValueError(f"{path}: non-numeric or empty joint value on row {r_i}")
        frames.append([float(v) for v in vals])
    if not frames:
        raise ValueError(f"{path}: no frames")
    return frames


def write_csv(path: Path, frames: list[list[float]]) -> None:
    header = [f"{j}_{a}" for j in JOINT_NAMES for a in "XYZ"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(frames)


def participants(group_dir: Path) -> list[Path]:
    return sorted((p for p in group_dir.iterdir() if p.is_dir() and p.name.isdigit()),
                  key=lambda p: int(p.name))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help=f"output folder (default: {DEFAULT_OUT}, where asd-gait-run --source real looks)")
    ap.add_argument("--aug-folder", default="augmentation_v2",
                    help="per-participant folder holding the 7 augmented variants")
    args = ap.parse_args()

    root, out = Path(args.dataset_root), Path(args.out)
    nonaug_dir, aug_dir = out / "nonaug", out / "aug"
    nonaug_dir.mkdir(parents=True, exist_ok=True)
    aug_dir.mkdir(parents=True, exist_ok=True)

    nonaug_rows, aug_rows, errors = [], [], []
    for group, (sub, prefix) in GROUP_DIRS.items():
        for pdir in participants(root / sub):
            pid = f"{prefix}{int(pdir.name):03d}"
            try:
                frames = read_xlsx_skeleton(_position_file(pdir / "video"))
                write_csv(nonaug_dir / f"{pid}.csv", frames)
                nonaug_rows.append((pid, group, "", f"{pid}.csv"))
            except Exception as e:
                errors.append(str(e))
            vdirs = sorted((d for d in (pdir / args.aug_folder).glob("*") if d.is_dir() and d.name.isdigit()),
                           key=lambda d: int(d.name))
            for vdir in vdirs:
                k = int(vdir.name)
                try:
                    frames = read_xlsx_skeleton(_position_file(vdir))
                    name = f"{pid}_v{k}.csv"
                    write_csv(aug_dir / name, frames)
                    aug_rows.append((pid, group, k - 1, name))  # loader expects 0-6
                except Exception as e:
                    errors.append(str(e))
            print(f"{pid}: original + {len(vdirs)} variants", flush=True)

    for path, rows in ((nonaug_dir / "metadata.csv", nonaug_rows), (aug_dir / "metadata.csv", aug_rows)):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["participant_id", "group", "variant_id", "filepath"])
            w.writerows(rows)

    print(f"\nWrote {len(nonaug_rows)} originals -> {nonaug_dir / 'metadata.csv'}")
    print(f"Wrote {len(aug_rows)} augmented -> {aug_dir / 'metadata.csv'}")
    if errors:
        print(f"\n{len(errors)} file(s) skipped:")
        for e in errors:
            print("  " + e)
        sys.exit(1)


if __name__ == "__main__":
    main()
