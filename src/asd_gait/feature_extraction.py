"""Step 3.6.1 - Feature extraction.

Fixed order per recording: skeleton-size normalisation -> noise reduction
(Savitzky-Golay) -> temporal normalisation (cubic spline to 100 frames).
From the normalised sequence, derive 56 hand-crafted features (7
spatiotemporal/velocity-acceleration parameters, 32 joint-angle
statistics, 17 bilateral-symmetry DTW distances, measured after
reflecting the right side onto the left) for the classical models,
and separately keep the normalised 100-frame coordinate sequence itself
for the exploratory recurrent/graph models, which skip the hand-crafted
step entirely.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline

from asd_gait.config import (
    J, N_JOINTS, FPS, BILATERAL_JOINT_PAIRS, BILATERAL_ANGLE_DEFS,
    MIDLINE_ALIASES, N_FRAMES_NORM, SG_WINDOW, SG_POLYORDER,
    SPATIOTEMPORAL_NAMES,
)

# ---------------------------------------------------------------------
# DTW - exact dynamic programming, vectorised over anti-diagonals.
#
# Earlier versions used the approximate `fastdtw` package when it was
# installed and an exact pure-Python loop when it was not, so the 17
# symmetry features changed depending on the machine. There is now one
# exact implementation everywhere. Cells on the same anti-diagonal
# (i + j = const) do not depend on each other, so each diagonal is filled
# in a single numpy step: about 200 steps for two 100-frame sequences.
# ---------------------------------------------------------------------
def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    n, m = len(a), len(b)
    local = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)  # (n, m)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for k in range(2, n + m + 1):
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        best_prev = np.minimum(np.minimum(cost[i - 1, j], cost[i, j - 1]), cost[i - 1, j - 1])
        cost[i, j] = local[i - 1, j - 1] + best_prev
    return float(cost[n, m])


# ---------------------------------------------------------------------
# Step 1a: skeleton-size normalisation
# ---------------------------------------------------------------------
def normalise_skeleton_size(seq: np.ndarray) -> np.ndarray:
    """Divide every joint coordinate by the SpineBase-SpineShoulder
    distance, taken as the median over all frames. (Using the first frame
    alone meant a single badly tracked Kinect frame would mis-scale the
    whole recording.)"""
    trunk = np.linalg.norm(seq[:, J["SpineBase"], :] - seq[:, J["SpineShoulder"], :], axis=1)
    scale = float(np.median(trunk))
    scale = scale if scale > 1e-8 else 1.0
    return seq / scale


# ---------------------------------------------------------------------
# Step 1b: noise reduction (Savitzky-Golay, window 11, polyorder 3)
# ---------------------------------------------------------------------
def _sg_filter(arr: np.ndarray) -> np.ndarray:
    """Apply Savitzky-Golay smoothing along axis 0 to an (n_frames, ...)
    array. Falls back to a shorter odd window if the sequence is too
    short for window=11 (rare edge case with very brief cycles)."""
    n_frames = arr.shape[0]
    window = SG_WINDOW
    if n_frames <= window:
        window = n_frames - 1 if (n_frames - 1) % 2 == 1 else n_frames - 2
        window = max(window, SG_POLYORDER + 2)
    return savgol_filter(arr, window_length=window, polyorder=SG_POLYORDER, axis=0)


def reduce_noise_coords(seq: np.ndarray) -> np.ndarray:
    return _sg_filter(seq)


def reduce_noise_angles(angles: np.ndarray) -> np.ndarray:
    return _sg_filter(angles)


# ---------------------------------------------------------------------
# joint-angle computation (needed both pre- and post- temporal norm)
# ---------------------------------------------------------------------
def _resolve(name: str) -> str:
    return MIDLINE_ALIASES.get(name, name)


def compute_bilateral_angles(seq: np.ndarray) -> np.ndarray:
    """(n_frames, 16) array: for each of the 8 BILATERAL_ANGLE_DEFS, the
    left-side angle then the right-side angle (radians), in definition
    order -> columns [L0, R0, L1, R1, ..., L7, R7]."""
    n_frames = seq.shape[0]
    out = np.zeros((n_frames, 16))
    for i, (_, left_triplet, right_triplet) in enumerate(BILATERAL_ANGLE_DEFS):
        for side, triplet in enumerate((left_triplet, right_triplet)):
            a_name, v_name, c_name = (_resolve(n) for n in triplet)
            a = seq[:, J[a_name], :]
            v = seq[:, J[v_name], :]
            c = seq[:, J[c_name], :]
            v1 = a - v
            v2 = c - v
            v1n = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8)
            v2n = v2 / (np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8)
            cos_t = np.clip(np.sum(v1n * v2n, axis=1), -1.0, 1.0)
            out[:, 2 * i + side] = np.arccos(cos_t)
    return out


# ---------------------------------------------------------------------
# Step 1c: temporal normalisation (cubic spline -> 100 frames)
# ---------------------------------------------------------------------
def temporal_normalise(arr: np.ndarray, n_out: int = N_FRAMES_NORM) -> np.ndarray:
    n_in = arr.shape[0]
    x_old = np.linspace(0, 1, n_in)
    x_new = np.linspace(0, 1, n_out)
    flat = arr.reshape(n_in, -1)
    spline = CubicSpline(x_old, flat, axis=0)
    return spline(x_new).reshape((n_out,) + arr.shape[1:])


# ---------------------------------------------------------------------
# Derived feature groups
# ---------------------------------------------------------------------
def spatiotemporal_features(scaled_seq: np.ndarray, gact_s: float) -> np.ndarray:
    """7 features, computed on the scale-normalised (but not yet
    temporally-resampled) trajectory, so real displacement/timing
    information is preserved."""
    ankle_l = scaled_seq[:, J["AnkleLeft"], :]
    ankle_r = scaled_seq[:, J["AnkleRight"], :]
    spine = scaled_seq[:, J["SpineBase"], :]

    stride_length = float(np.linalg.norm(spine[-1] - spine[0]))
    cadence = 120.0 / gact_s  # steps/min, 2 steps per gait cycle
    gait_speed = stride_length / gact_s
    step_width = float(np.mean(np.abs(ankle_l[:, 0] - ankle_r[:, 0])))

    # crude stance/swing proxy: a foot counts as "in stance" while its
    # vertical position is within the bottom 25% of its own range
    def stance_pct(ankle):
        y = ankle[:, 1]
        thresh = y.min() + 0.25 * (y.max() - y.min() + 1e-8)
        return float(np.mean(y <= thresh))

    stance_pct_mean = float(np.mean([stance_pct(ankle_l), stance_pct(ankle_r)]))
    swing_pct_mean = 1.0 - stance_pct_mean

    return np.array([
        gact_s, cadence, stride_length, step_width, gait_speed,
        stance_pct_mean, swing_pct_mean,
    ])


def joint_angle_statistics(angles_norm: np.ndarray) -> np.ndarray:
    """32 features: {range, SD} for each of the 16 individual bilateral
    angle signals (8 definitions x left/right)."""
    feats = []
    for k in range(16):
        col = angles_norm[:, k]
        feats.append(col.max() - col.min())
        feats.append(col.std())
    return np.array(feats)


# ---------------------------------------------------------------------
# body-centred frame (used by the bilateral symmetry features)
# ---------------------------------------------------------------------
def _unit(vec: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    """Row-wise unit vectors of an (n_frames, 3) array; rows too short to
    have a direction (badly tracked frames) fall back to `fallback`."""
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    ok = norm > 1e-8
    return np.where(ok, vec / np.where(ok, norm, 1.0), np.asarray(fallback, dtype=float))


def body_frame(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame body frame of an (n_frames, N_JOINTS, 3) sequence, as
    (origin, lateral, vertical, anterior) arrays of shape (n_frames, 3).

      origin   - SpineBase.
      vertical - SpineBase -> SpineShoulder, the trunk axis.
      lateral  - the trunk's transverse axis, pointing left -> right: the
                 shoulder line AND the hip line summed, then orthogonalised
                 against `vertical`. Summing the two is steadier than either
                 alone, and it keeps every bilateral pair informative: taken
                 from the shoulder line only, the shoulder pair's own
                 anterior coordinate would be zero by construction.
      anterior - vertical x lateral.

    Expressing a joint in this frame makes the symmetry features
    independent of where the child stood and which way they faced -
    which raw camera coordinates are not."""
    origin = seq[:, J["SpineBase"], :]
    vertical = _unit(seq[:, J["SpineShoulder"], :] - origin, fallback=(0.0, 1.0, 0.0))
    lateral = ((seq[:, J["ShoulderRight"], :] - seq[:, J["ShoulderLeft"], :])
               + (seq[:, J["HipRight"], :] - seq[:, J["HipLeft"], :]))
    lateral = lateral - np.sum(lateral * vertical, axis=1, keepdims=True) * vertical
    lateral = _unit(lateral, fallback=(1.0, 0.0, 0.0))
    anterior = np.cross(vertical, lateral)
    return origin, lateral, vertical, anterior


def in_body_frame(seq: np.ndarray, joint: str, frame: tuple, mirror: bool = False) -> np.ndarray:
    """One joint's trajectory as (n_frames, 3) body-frame coordinates
    [lateral, vertical, anterior], given the output of body_frame().

    mirror=True negates the lateral coordinate, i.e. reflects the joint
    across the child's own sagittal plane - which is what turns a
    left/right comparison into a symmetry measure."""
    origin, lateral, vertical, anterior = frame
    delta = seq[:, J[joint], :] - origin
    lat = np.sum(delta * lateral, axis=1)
    return np.stack([-lat if mirror else lat,
                     np.sum(delta * vertical, axis=1),
                     np.sum(delta * anterior, axis=1)], axis=1)


def bilateral_symmetry_features(coords_norm: np.ndarray, angles_norm: np.ndarray) -> np.ndarray:
    """17 features: for each of the 9 bilateral joint pairs, the DTW
    distance between the left trajectory and the MIRRORED right
    trajectory, both in body-frame coordinates; then, for each of the 8
    bilateral angle pairs, the DTW distance between the left and right
    angle signals (1D angles need no frame - they are already
    side-independent).

    Mirroring the right side across the sagittal plane is what makes
    these symmetry measures: a perfectly mirror-symmetric recording
    scores 0, so the feature reflects only how unlike the two sides move.
    DTW absorbs the remaining temporal offset between the sides (normal
    gait is antiphase).

    Taking the DTW distance between the RAW left and right coordinates
    instead - as this function did until the symmetry features were
    rebuilt - does not measure symmetry at all. The two joints sit on
    opposite sides of the body, so the distance is dominated by the fixed
    gap between them: on the Kinect dataset the old features correlated
    0.988-0.9999 with that gap, which made them body-proportion measures
    (and camera-orientation dependent). Caches, manifests and deployment
    bundles built before this change are not comparable - see
    CACHE_VERSION in feature_cache.py."""
    frame = body_frame(coords_norm)
    feats = []
    for left_name, right_name in BILATERAL_JOINT_PAIRS:
        l_traj = in_body_frame(coords_norm, left_name, frame)
        r_traj = in_body_frame(coords_norm, right_name, frame, mirror=True)
        feats.append(_dtw_distance(l_traj, r_traj))
    for i in range(8):
        l_ang = angles_norm[:, 2 * i]
        r_ang = angles_norm[:, 2 * i + 1]
        feats.append(_dtw_distance(l_ang.reshape(-1, 1), r_ang.reshape(-1, 1)))
    return np.array(feats)


FEATURE_NAMES = (
    list(SPATIOTEMPORAL_NAMES)
    + [f"{name}_{side}_{stat}"
       for name, _, _ in BILATERAL_ANGLE_DEFS
       for side in ("L", "R")
       for stat in ("range", "sd")]
    + [f"symmetry_joint_{l}_{r}" for l, r in BILATERAL_JOINT_PAIRS]
    + [f"symmetry_angle_{name}" for name, _, _ in BILATERAL_ANGLE_DEFS]
)
assert len(FEATURE_NAMES) == 56


def extract(raw_seq: np.ndarray, fps: int = FPS) -> dict:
    """Runs the full Step 3.6.1 pipeline on one raw gait-cycle recording.

    Returns a dict with:
      'features'       : (56,) hand-crafted feature vector, classical models
      'sequence_norm'  : (100, N_JOINTS, 3) normalised sequence, deep models
      'gact_s'         : gait cycle time in seconds (pre-resampling)
    """
    gact_s = raw_seq.shape[0] / fps

    # fixed order: skeleton-size normalisation -> noise reduction -> temporal normalisation
    scaled = normalise_skeleton_size(raw_seq)
    coords_denoised = reduce_noise_coords(scaled)
    angles_raw = compute_bilateral_angles(coords_denoised)
    angles_denoised = reduce_noise_angles(angles_raw)

    spatiotemporal = spatiotemporal_features(coords_denoised, gact_s)

    coords_norm = temporal_normalise(coords_denoised, N_FRAMES_NORM)
    angles_norm = temporal_normalise(angles_denoised, N_FRAMES_NORM)

    angle_stats = joint_angle_statistics(angles_norm)
    symmetry = bilateral_symmetry_features(coords_norm, angles_norm)

    features = np.concatenate([spatiotemporal, angle_stats, symmetry])
    return {"features": features, "sequence_norm": coords_norm, "gact_s": gact_s}


if __name__ == "__main__":
    from asd_gait.data_simulation import build_dataset
    stats_records, _ = build_dataset()
    out = extract(stats_records[0]["sequence"])
    print("feature vector shape:", out["features"].shape)
    print("normalised sequence shape:", out["sequence_norm"].shape)
    print("first 5 feature names/values:")
    for name, val in list(zip(FEATURE_NAMES, out["features"]))[:5]:
        print(f"  {name}: {val:.4f}")
