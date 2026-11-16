"""config.py is the single source of truth for feature counts and
thresholds; these tests pin down the invariants the rest of the pipeline
assumes without re-checking."""
from asd_gait import config


def test_feature_counts_add_up():
    assert config.N_SPATIOTEMPORAL == 7
    assert config.N_ANGLE_STATS == 32
    assert config.N_SYMMETRY == 17
    assert config.N_FEATURES_TOTAL == 56
    assert config.N_FEATURES_TOTAL == (
        config.N_SPATIOTEMPORAL + config.N_ANGLE_STATS + config.N_SYMMETRY
    )


def test_bilateral_definitions_counts():
    assert len(config.BILATERAL_JOINT_PAIRS) == 9
    assert len(config.BILATERAL_ANGLE_DEFS) == 8


def test_thresholds_present_and_in_range():
    for key in ("sensitivity", "specificity", "auc_roc"):
        assert key in config.THRESHOLDS
        assert 0.0 <= config.THRESHOLDS[key] <= 1.0


def test_cv_fold_counts():
    assert config.OUTER_K == 5
    assert config.INNER_K == 4


def test_select_k_grid_is_valid_for_56_features():
    # every k candidate must be <= N_FEATURES_TOTAL or the literal "all"
    for k in config.SELECT_K_GRID["select__k"]:
        assert k == "all" or (isinstance(k, int) and 0 < k <= config.N_FEATURES_TOTAL)


def test_classical_grids_cover_all_four_models():
    for name in ("LogisticRegression", "SVM-RBF", "RandomForest", "XGBoost"):
        assert name in config.CLASSICAL_GRIDS
        assert len(config.CLASSICAL_GRIDS[name]) > 0
