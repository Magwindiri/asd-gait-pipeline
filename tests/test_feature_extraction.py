"""Shape, determinism and DTW checks for Step 3.6.1 feature extraction."""
import numpy as np

from asd_gait.config import N_FRAMES_NORM, N_JOINTS, N_FEATURES_TOTAL, J
from asd_gait.data_simulation import simulate_gait_cycle, build_dataset
from asd_gait.feature_extraction import extract, FEATURE_NAMES, _dtw_distance, normalise_skeleton_size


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
