"""Shape, determinism and DTW checks for Step 3.6.1 feature extraction."""
import numpy as np

from asd_gait.config import N_FRAMES_NORM, N_JOINTS, N_FEATURES_TOTAL, J
from asd_gait.data_simulation import simulate_gait_cycle, build_dataset
from asd_gait.feature_extraction import extract, FEATURE_NAMES, _dtw_distance, normalise_skeleton_size
from asd_gait.feature_extraction import (bilateral_symmetry_features, body_frame,
                                        in_body_frame, reduce_noise_coords,
                                        temporal_normalise)
from asd_gait.config import BILATERAL_JOINT_PAIRS


def _reference_dtw(a, b):
    """Textbook O(n*m) DTW, used only to check the vectorised version."""
    a = a.reshape(len(a), -1); b = b.reshape(len(b), -1)
    n, m = len(a), len(b)
    c = np.full((n + 1, m + 1), np.inf); c[0, 0] = 0
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            c[i, k] = np.linalg.norm(a[i - 1] - b[k - 1]) + min(c[i - 1, k], c[i, k - 1], c[i - 1, k - 1])
    return c[n, m]


def test_feature_names_length_matches_config():
    assert len(FEATURE_NAMES) == N_FEATURES_TOTAL == 56
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_extract_output_shapes():
    out = extract(simulate_gait_cycle("TD", np.random.default_rng(42)))
    assert out["features"].shape == (56,)
    assert out["sequence_norm"].shape == (N_FRAMES_NORM, N_JOINTS, 3)
    assert out["gact_s"] > 0
    assert np.isfinite(out["features"]).all()


def test_extract_is_deterministic_for_a_fixed_sequence():
    raw = simulate_gait_cycle("ASD", np.random.default_rng(7))
    np.testing.assert_array_equal(extract(raw)["features"], extract(raw)["features"])


def test_dtw_matches_reference_implementation():
    rng = np.random.default_rng(3)
    for n, m, d in [(5, 9, 1), (20, 17, 3), (31, 31, 2)]:
        a, b = rng.normal(size=(n, d)), rng.normal(size=(m, d))
        assert np.isclose(_dtw_distance(a, b), _reference_dtw(a, b))
    x = rng.normal(size=(25, 3))
    assert _dtw_distance(x, x) == 0.0


def test_one_bad_frame_does_not_change_the_skeleton_scale():
    seq = simulate_gait_cycle("TD", np.random.default_rng(5))
    glitched = seq.copy()
    glitched[0, J["SpineShoulder"]] += 5.0  # a wildly mistracked first frame
    np.testing.assert_allclose(normalise_skeleton_size(seq)[1:],
                               normalise_skeleton_size(glitched)[1:], rtol=0.05)


def test_synthetic_dataset_is_reproducible_across_calls():
    a, _ = build_dataset(n_per_group=2, n_variants=1)
    b, _ = build_dataset(n_per_group=2, n_variants=1)
    for ra, rb in zip(a, b):
        np.testing.assert_array_equal(ra["sequence"], rb["sequence"])


# ---------------------------------------------------------------------
# bilateral symmetry features
#
# These guard a bug the symmetry features used to have: the DTW distance
# was taken between the RAW left and right coordinates, which sit on
# opposite sides of the body, so the value was dominated by the fixed gap
# between the two joints rather than by any difference in how they moved
# (on the Kinect dataset the old features correlated 0.988-0.9999 with
# that gap). The features are now measured in the body frame with the
# right side reflected onto the left, so they are zero for a
# mirror-symmetric recording and unaffected by how wide the child is.
# ---------------------------------------------------------------------
_MIDLINE_HEIGHTS = {"SpineBase": 0.0, "SpineMid": 0.25, "SpineShoulder": 0.45,
                    "Neck": 0.55, "Head": 0.70}
# base joint name -> (half-width factor, height)
_SIDE_JOINTS = {"Shoulder": (1.0, 0.45), "Elbow": (1.0, 0.20), "Wrist": (1.0, 0.00),
                "Hand": (1.0, -0.05), "HandTip": (1.0, -0.10), "Thumb": (0.9, -0.04),
                "Hip": (0.5, 0.00), "Knee": (0.5, -0.45), "Ankle": (0.5, -0.90),
                "Foot": (0.5, -0.95)}
# Shoulder and Hip define the body frame, so they always swing symmetrically:
# a one-sided swing there would be trunk rotation, which the frame follows by
# design. The limb asymmetry is carried by the distal joints.
_FRAME_JOINTS = ("Shoulder", "Hip")


def _walker(width=0.2, right_amp=1.0, n_frames=60, swing=0.12):
    """A toy skeleton standing upright and swinging every limb forward and
    back. With right_amp == 1.0 it is exactly mirror-symmetric; raising
    right_amp makes the right side swing further than the left, which is
    an asymmetry of MOVEMENT and nothing else. `width` only changes how
    far apart the two sides are."""
    seq = np.zeros((n_frames, N_JOINTS, 3))
    phase = np.sin(np.linspace(0.0, 2 * np.pi, n_frames))
    for name, height in _MIDLINE_HEIGHTS.items():
        seq[:, J[name], 1] = height
    for base, (half_width, height) in _SIDE_JOINTS.items():
        amp_right = 1.0 if base in _FRAME_JOINTS else right_amp
        for side, sign, amp in (("Left", -1.0, 1.0), ("Right", 1.0, amp_right)):
            joint = J[base + side]
            seq[:, joint, 0] = sign * half_width * width
            seq[:, joint, 1] = height
            seq[:, joint, 2] = amp * swing * phase
    return seq


# the pairs whose two sides move differently once right_amp != 1, and the
# frame-defining pairs, which stay symmetric whatever right_amp is
_MOVING_PAIRS = [i for i, (left, _) in enumerate(BILATERAL_JOINT_PAIRS)
                 if left.removesuffix("Left") not in _FRAME_JOINTS]
_FRAME_PAIRS = [i for i in range(len(BILATERAL_JOINT_PAIRS)) if i not in _MOVING_PAIRS]


def _symmetry_joint_features(seq):
    """The 9 symmetry_joint_* features of a raw sequence, along the same
    coordinate path extract() uses. The angle block is irrelevant here, so
    it is passed in as zeros."""
    coords = temporal_normalise(reduce_noise_coords(normalise_skeleton_size(seq)), N_FRAMES_NORM)
    return bilateral_symmetry_features(coords, np.zeros((N_FRAMES_NORM, 16)))[:9]


def test_body_frame_axes_follow_the_trunk():
    origin, lateral, vertical, anterior = body_frame(_walker())
    np.testing.assert_allclose(origin, 0.0, atol=1e-12)
    np.testing.assert_allclose(vertical, np.broadcast_to([0.0, 1.0, 0.0], vertical.shape),
                               atol=1e-9)
    np.testing.assert_allclose(lateral, np.broadcast_to([1.0, 0.0, 0.0], lateral.shape),
                               atol=1e-9)
    # right-handed: vertical x lateral
    np.testing.assert_allclose(anterior, np.cross(vertical, lateral), atol=1e-12)


def test_in_body_frame_mirror_negates_only_the_lateral_coordinate():
    seq = _walker(right_amp=1.4)
    frame = body_frame(seq)
    plain = in_body_frame(seq, "ElbowRight", frame)
    mirrored = in_body_frame(seq, "ElbowRight", frame, mirror=True)
    np.testing.assert_allclose(mirrored[:, 0], -plain[:, 0], atol=1e-12)
    np.testing.assert_allclose(mirrored[:, 1:], plain[:, 1:], atol=1e-12)


def test_mirror_symmetric_recording_has_zero_joint_symmetry():
    feats = _symmetry_joint_features(_walker())
    assert len(feats) == len(BILATERAL_JOINT_PAIRS)
    assert np.all(feats < 1e-8), dict(zip(BILATERAL_JOINT_PAIRS, feats))


def test_joint_symmetry_ignores_how_wide_the_child_is():
    """The regression guard: widening the body without changing how it
    moves must not move these features. The old raw-coordinate version
    scaled almost perfectly with this width."""
    narrow = _symmetry_joint_features(_walker(width=0.2, right_amp=1.6))
    wide = _symmetry_joint_features(_walker(width=0.5, right_amp=1.6))
    np.testing.assert_allclose(narrow, wide, rtol=1e-6, atol=1e-9)


def test_joint_symmetry_is_invariant_to_where_the_child_stood_and_faced():
    seq = _walker(right_amp=1.6)
    angle = 0.7
    yaw = np.array([[np.cos(angle), 0.0, np.sin(angle)],
                    [0.0, 1.0, 0.0],
                    [-np.sin(angle), 0.0, np.cos(angle)]])
    moved = seq @ yaw.T + np.array([1.3, -0.4, 2.0])
    np.testing.assert_allclose(_symmetry_joint_features(seq),
                               _symmetry_joint_features(moved), rtol=1e-6, atol=1e-9)


def test_joint_symmetry_detects_a_one_sided_swing():
    symmetric = _symmetry_joint_features(_walker())
    one_sided = _symmetry_joint_features(_walker(right_amp=1.8))
    report = dict(zip(BILATERAL_JOINT_PAIRS, one_sided))
    assert np.all(one_sided[_MOVING_PAIRS] > 1e-3), report
    assert np.all(one_sided[_MOVING_PAIRS] > symmetric[_MOVING_PAIRS]), report
    # the pairs that still move symmetrically stay at zero
    assert np.all(one_sided[_FRAME_PAIRS] < 1e-8), report
    # a bigger asymmetry has to score higher than a smaller one
    milder = _symmetry_joint_features(_walker(right_amp=1.3))
    assert np.all(one_sided[_MOVING_PAIRS] > milder[_MOVING_PAIRS])
