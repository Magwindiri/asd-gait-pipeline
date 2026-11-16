"""Synthetic Kinect v2 gait-cycle data, standing in for the real dataset
(100 unique participants, 50 ASD / 50 TD, plus a 700-folder augmented
release with 7 variants per participant). No real motion-capture data is
available in this environment, so this module fabricates plausible
single-gait-cycle skeletal sequences with a built-in, modest group-level
difference (ASD synthetic sequences get more stride-to-stride jitter and
mild bilateral asymmetry) purely so every downstream stage can be run and
sanity-checked end-to-end. Replace this module with a real data loader
before drawing any reportable conclusion.
"""
from __future__ import annotations
import numpy as np
from asd_gait.config import JOINT_NAMES, N_JOINTS, J, FPS, SEEDS


def _neutral_pose() -> np.ndarray:
    """A roughly-anatomical standing pose, (N_JOINTS, 3), used as the base
    template every synthetic participant's gait cycle oscillates around."""
    pose = np.zeros((N_JOINTS, 3))
    pose[J["SpineBase"]] = [0, 0.0, 0]
    pose[J["SpineMid"]] = [0, 0.5, 0]
    pose[J["SpineShoulder"]] = [0, 1.0, 0]
    pose[J["Neck"]] = [0, 1.1, 0]
    pose[J["Head"]] = [0, 1.3, 0]
    pose[J["ShoulderLeft"]] = [-0.2, 1.0, 0]
    pose[J["ElbowLeft"]] = [-0.25, 0.7, 0]
    pose[J["WristLeft"]] = [-0.28, 0.4, 0]
    pose[J["HandLeft"]] = [-0.29, 0.35, 0]
    pose[J["HandTipLeft"]] = [-0.30, 0.30, 0]
    pose[J["ThumbLeft"]] = [-0.27, 0.32, 0]
    pose[J["ShoulderRight"]] = [0.2, 1.0, 0]
    pose[J["ElbowRight"]] = [0.25, 0.7, 0]
    pose[J["WristRight"]] = [0.28, 0.4, 0]
    pose[J["HandRight"]] = [0.29, 0.35, 0]
    pose[J["HandTipRight"]] = [0.30, 0.30, 0]
    pose[J["ThumbRight"]] = [0.27, 0.32, 0]
    pose[J["HipLeft"]] = [-0.1, 0.0, 0]
    pose[J["KneeLeft"]] = [-0.1, -0.5, 0]
    pose[J["AnkleLeft"]] = [-0.1, -1.0, 0]
    pose[J["FootLeft"]] = [-0.1, -1.05, 0.1]
    pose[J["HipRight"]] = [0.1, 0.0, 0]
    pose[J["KneeRight"]] = [0.1, -0.5, 0]
    pose[J["AnkleRight"]] = [0.1, -1.0, 0]
    pose[J["FootRight"]] = [0.1, -1.05, 0.1]
    return pose


NEUTRAL_POSE = _neutral_pose()


def simulate_gait_cycle(group: str, rng: np.random.Generator,
                         base_freq_hz: float = 1.0) -> np.ndarray:
    """One participant's single raw gait cycle: (n_frames, N_JOINTS, 3)
    in metres, in the camera/world frame (SpineBase not yet centred, scale
    not yet normalised - that is left to feature_extraction.py).

    group: 'ASD' or 'TD'. ASD sequences carry mildly larger cycle-to-cycle
    jitter and bilateral asymmetry, purely as a synthetic placeholder for
    a real, literature-grounded effect.
    """
    duration_s = rng.uniform(0.9, 1.3)
    n_frames = max(int(round(duration_s * FPS)), 24)
    t = np.linspace(0, 1, n_frames)  # one full gait cycle, phase in [0, 1)

    jitter = 0.015 if group == "TD" else 0.035
    asymmetry = 0.03 if group == "TD" else 0.09

    seq = np.tile(NEUTRAL_POSE, (n_frames, 1, 1))
    forward_speed = rng.uniform(1.1, 1.4)  # m/s, walking speed
    seq[:, :, 2] += (forward_speed * duration_s) * t[:, None]  # forward = z

    leg_swing = 0.35 * np.sin(2 * np.pi * base_freq_hz * t)
    arm_swing = 0.25 * np.sin(2 * np.pi * base_freq_hz * t + np.pi)  # antiphase

    left_bias = 1.0
    right_bias = 1.0 + rng.normal(0, asymmetry)  # bilateral asymmetry

    for name, sign, bias, swing in [
        ("KneeLeft", +1, left_bias, leg_swing), ("AnkleLeft", +1, left_bias, leg_swing),
        ("FootLeft", +1, left_bias, leg_swing),
        ("KneeRight", -1, right_bias, leg_swing), ("AnkleRight", -1, right_bias, leg_swing),
        ("FootRight", -1, right_bias, leg_swing),
        ("ElbowLeft", -1, left_bias, arm_swing), ("WristLeft", -1, left_bias, arm_swing),
        ("HandLeft", -1, left_bias, arm_swing), ("HandTipLeft", -1, left_bias, arm_swing),
        ("ElbowRight", +1, right_bias, arm_swing), ("WristRight", +1, right_bias, arm_swing),
        ("HandRight", +1, right_bias, arm_swing), ("HandTipRight", +1, right_bias, arm_swing),
    ]:
        seq[:, J[name], 2] += sign * bias * swing

    # smooth per-cycle jitter (low-frequency random walk, not white noise,
    # so it isn't fully removed by the Savitzky-Golay filter downstream)
    for jn in range(N_JOINTS):
        for c in range(3):
            walk = np.cumsum(rng.normal(0, jitter, n_frames))
            walk -= walk.mean()
            seq[:, jn, c] += walk * 0.05

    # small fixed sensor noise
    seq += rng.normal(0, 0.004, seq.shape)
    return seq


def make_augmented_variant(clean_seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One augmented copy of a clean recording: mild time-rescaling,
    positional jitter and sensor-noise re-draw, mimicking a data-
    augmentation release generated from each original recording."""
    n_frames = clean_seq.shape[0]
    scale = rng.uniform(0.92, 1.08)
    new_n = max(int(round(n_frames * scale)), 20)
    old_idx = np.linspace(0, n_frames - 1, n_frames)
    new_idx = np.linspace(0, n_frames - 1, new_n)
    resampled = np.stack(
        [np.stack([np.interp(new_idx, old_idx, clean_seq[:, j, c])
                    for c in range(3)], axis=-1)
         for j in range(N_JOINTS)], axis=1
    )
    resampled += rng.normal(0, 0.006, resampled.shape)
    return resampled


def build_dataset(n_per_group: int = 50, n_variants: int = 7,
                  seed: int = SEEDS["data_simulation"]):
    """Returns:
    stats_records: list of 100 dicts (participant_id, group, sequence) -
                   the unique, non-augmented set used only for Step 3.6.5.
    train_records: list of 700 dicts (participant_id, group, variant_id,
                   sequence) - the augmented release used for Step
                   3.6.2-3.6.4/3.6.6 model training & evaluation.

    The generator is seeded inside this function, so every call with the
    same arguments returns identical data (previously a module-level RNG
    meant a second call in the same process produced a different dataset).
    """
    rng = np.random.default_rng(seed)
    stats_records, train_records = [], []
    pid = 0
    for group in ("TD", "ASD"):
        for _ in range(n_per_group):
            participant_id = f"P{pid:03d}"
            pid += 1
            p_rng = np.random.default_rng(rng.integers(0, 2**32 - 1))
            base_freq = 1.0 + p_rng.normal(0, 0.05)
            clean = simulate_gait_cycle(group, p_rng, base_freq_hz=base_freq)
            stats_records.append({"participant_id": participant_id, "group": group,
                                   "sequence": clean})
            for v in range(n_variants):
                variant = make_augmented_variant(clean, p_rng)
                train_records.append({"participant_id": participant_id, "group": group,
                                       "variant_id": v, "sequence": variant})
    return stats_records, train_records


# ---------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------
def _metadata_table(records: list[dict], include_variant: bool) -> "pd.DataFrame":
    import pandas as pd
    rows = []
    for r in records:
        row = {"participant_id": r["participant_id"], "group": r["group"]}
        if include_variant:
            row["variant_id"] = r["variant_id"]
        row["n_frames"] = r["sequence"].shape[0]
        rows.append(row)
    return pd.DataFrame(rows)


def _frames_table(records: list[dict], include_variant: bool) -> "pd.DataFrame":
    """One row per (recording, frame); columns <Joint>_X/_Y/_Z for all 25
    joints - the same column-naming convention real_data_loader.py reads,
    so this export doubles as a human-readable way to inspect the exact
    numbers every downstream module consumes."""
    import pandas as pd
    joint_cols = [f"{joint}_{axis}" for joint in JOINT_NAMES for axis in "XYZ"]
    chunks = []
    for r in records:
        seq = r["sequence"]  # (n_frames, N_JOINTS, 3)
        n_frames = seq.shape[0]
        flat = seq.reshape(n_frames, -1)  # (n_frames, N_JOINTS*3), X/Y/Z per joint in order
        meta = {"participant_id": r["participant_id"], "group": r["group"]}
        if include_variant:
            meta["variant_id"] = r["variant_id"]
        df = pd.DataFrame(flat, columns=joint_cols)
        for i, (k, v) in enumerate(meta.items()):
            df.insert(i, k, v)
        df.insert(len(meta), "frame_index", np.arange(n_frames))
        chunks.append(df)
    return pd.concat(chunks, ignore_index=True)


def _style_workbook(path: str) -> None:
    """Light formatting pass: bold Arial headers, a frozen header row, and
    readable column widths - no formulas involved, so no recalculation step
    is needed."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    # Body cells keep openpyxl's default (Calibri) - re-fonting every cell
    # of the large per-frame sheets (tens of thousands of rows) would be
    # slow for no visible benefit; only the header row needs styling plus
    # a sensible column width, both O(n_columns) rather than O(n_cells).
    wb = load_workbook(path)
    header_font = Font(name="Arial", bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="305496", end_color="305496", fill_type="solid")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        header_cells = next(ws.iter_rows(min_row=1, max_row=1))
        for col_idx, cell in enumerate(header_cells, start=1):
            cell.font = header_font
            cell.fill = header_fill
            width = max(12, min(len(str(cell.value or "")) + 4, 22))
            ws.column_dimensions[get_column_letter(col_idx)].width = width
    wb.save(path)


def export_dataset_to_excel(stats_records: list[dict], train_records: list[dict],
                             output_path: str = "asd_gait_dataset.xlsx",
                             include_frames: bool = True) -> str:
    """Writes the full dataset to a single .xlsx workbook:

      Stats_Metadata  - one row per non-augmented participant (100 rows)
      Train_Metadata  - one row per augmented recording (700 rows)
      Stats_Frames    - one row per (participant, frame): frame_index +
                        <Joint>_X/_Y/_Z for all 25 joints (only if
                        include_frames=True; this sheet is large)
      Train_Frames    - same, for the augmented release

    Set include_frames=False for a quick metadata-only export (e.g. to
    just eyeball group balance and recording lengths) - the two metadata
    sheets are always written since they're small.

    Returns the output path for convenience.
    """
    import pandas as pd

    stats_meta_df = _metadata_table(stats_records, include_variant=False)
    train_meta_df = _metadata_table(train_records, include_variant=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        stats_meta_df.to_excel(writer, sheet_name="Stats_Metadata", index=False)
        train_meta_df.to_excel(writer, sheet_name="Train_Metadata", index=False)
        if include_frames:
            _frames_table(stats_records, include_variant=False).to_excel(
                writer, sheet_name="Stats_Frames", index=False)
            _frames_table(train_records, include_variant=True).to_excel(
                writer, sheet_name="Train_Frames", index=False)

    _style_workbook(output_path)
    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excel", nargs="?", const="asd_gait_dataset.xlsx", default=None,
                         help="also export the dataset to this .xlsx path "
                              "(default: asd_gait_dataset.xlsx if flag given with no value)")
    parser.add_argument("--no-frames", action="store_true",
                         help="with --excel, skip the large per-frame sheets "
                              "and only write the two metadata sheets")
    args = parser.parse_args()

    stats_records, train_records = build_dataset()
    print(f"stats set: {len(stats_records)} participants "
          f"({sum(r['group'] == 'ASD' for r in stats_records)} ASD)")
    print(f"augmented release: {len(train_records)} recordings "
          f"({len(set(r['participant_id'] for r in train_records))} unique participants "
          f"x 7 variants)")

    if args.excel:
        path = export_dataset_to_excel(stats_records, train_records, args.excel,
                                        include_frames=not args.no_frames)
        print(f"\nExcel export written to {path}")
