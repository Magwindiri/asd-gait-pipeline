"""Shared constants: Kinect v2 skeleton layout, bilateral pairs, hyperparameter
grids, and decision thresholds used throughout the pipeline."""

FPS = 30

# Kinect v2 skeleton (25 joints)
JOINT_NAMES = [
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight",
]
J = {name: i for i, name in enumerate(JOINT_NAMES)}
N_JOINTS = len(JOINT_NAMES)

# 9 bilateral joint pairs -> 9 DTW symmetry features
BILATERAL_JOINT_PAIRS = [
    ("ShoulderLeft", "ShoulderRight"),
    ("ElbowLeft", "ElbowRight"),
    ("WristLeft", "WristRight"),
    ("HandLeft", "HandRight"),
    ("HandTipLeft", "HandTipRight"),
    ("HipLeft", "HipRight"),
    ("KneeLeft", "KneeRight"),
    ("AnkleLeft", "AnkleRight"),
    ("FootLeft", "FootRight"),
]
assert len(BILATERAL_JOINT_PAIRS) == 9

# 8 bilateral joint-angle definitions (a, vertex, c) per side -> 8 DTW
# symmetry features, and 16 individual angle signals (32 range/SD stats)
BILATERAL_ANGLE_DEFS = [
    ("ShoulderFlexion", ("SpineShoulder_L", "ShoulderLeft", "ElbowLeft"),
                          ("SpineShoulder_R", "ShoulderRight", "ElbowRight")),
    ("ElbowFlexion",     ("ShoulderLeft", "ElbowLeft", "WristLeft"),
                          ("ShoulderRight", "ElbowRight", "WristRight")),
    ("WristFlexion",     ("ElbowLeft", "WristLeft", "HandLeft"),
                          ("ElbowRight", "WristRight", "HandRight")),
    ("HipFlexion",       ("SpineBase_L", "HipLeft", "KneeLeft"),
                          ("SpineBase_R", "HipRight", "KneeRight")),
    ("KneeFlexion",      ("HipLeft", "KneeLeft", "AnkleLeft"),
                          ("HipRight", "KneeRight", "AnkleRight")),
    ("AnkleDorsiflexion",("KneeLeft", "AnkleLeft", "FootLeft"),
                          ("KneeRight", "AnkleRight", "FootRight")),
    ("HipAbduction",     ("SpineBase_L", "HipLeft", "AnkleLeft"),
                          ("SpineBase_R", "HipRight", "AnkleRight")),
    ("ShoulderAbduction",("SpineShoulder_L", "ShoulderLeft", "WristLeft"),
                          ("SpineShoulder_R", "ShoulderRight", "WristRight")),
]
assert len(BILATERAL_ANGLE_DEFS) == 8
# "SpineBase_L"/"SpineBase_R" and "SpineShoulder_L/_R" are aliases resolved to
# the single midline SpineBase/SpineShoulder joint at feature-extraction time
# (there is one physical spine, referenced from both sides as the proximal
# landmark for hip/shoulder angles).
MIDLINE_ALIASES = {
    "SpineBase_L": "SpineBase", "SpineBase_R": "SpineBase",
    "SpineShoulder_L": "SpineShoulder", "SpineShoulder_R": "SpineShoulder",
}

N_SPATIOTEMPORAL = 7
N_ANGLE_STATS = 32          # 16 individual angle signals x {range, SD}
N_SYMMETRY = 9 + 8          # = 17
N_FEATURES_TOTAL = N_SPATIOTEMPORAL + N_ANGLE_STATS + N_SYMMETRY  # = 56

SPATIOTEMPORAL_NAMES = [
    "gait_cycle_time_s", "cadence_steps_per_min", "stride_length",
    "step_width", "gait_speed", "stance_time_pct", "swing_time_pct",
]

N_FRAMES_NORM = 100          # temporal normalisation target (Step 3.6.1)
SG_WINDOW, SG_POLYORDER = 11, 3

# Step 3.6.2 - hyperparameter grids (small, per the spec)
CLASSICAL_GRIDS = {
    "LogisticRegression": {"clf__C": [0.1, 1.0, 10.0]},
    "SVM-RBF": {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]},
    "RandomForest": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 6]},
    "XGBoost": {"clf__n_estimators": [200, 400], "clf__max_depth": [3, 6]},
}
# How many of the 56 features SelectKBest keeps is as consequential a
# choice as any clf__* hyperparameter above, so it is tuned by the same
# inner CV rather than fixed - merged into every model's grid in
# classical_models.build_model_and_grid(). "all" disables the filter.
SELECT_K_GRID = {"select__k": [10, 20, 30, "all"]}
DEEP_GRIDS = {
    "LSTM": {"hidden_size": [32, 64], "lr": [1e-3]},
    "GRU": {"hidden_size": [32, 64], "lr": [1e-3]},
    "ST-GCN": {"hidden_channels": [16, 32], "lr": [1e-3]},
}

OUTER_K, INNER_K = 5, 4

# Random seeds - every stochastic step reads its seed from here, and the
# full set is written into run_manifest.json so a run can be reproduced.
SEEDS = {
    "data_simulation": 2026,   # synthetic participants and their variants
    "outer_cv": 0,             # outer StratifiedGroupKFold shuffle
    "inner_cv_base": 0,        # inner CV seed = inner_cv_base + outer fold index
    "final_model_cv": 0,       # CV used to pick the final model on all data
    "model": 0,                # random_state of RF / XGBoost / gradient boosting
    "bootstrap_stats": 7,      # Section 3.6.5 effect-size bootstrap
    "bootstrap_eval": 11,      # participant-level bootstrap of Section 3.6.6 metrics
    "torch": 0,                # exploratory deep models
}

# Step 3.6.6 deployment thresholds
THRESHOLDS = {"sensitivity": 0.80, "specificity": 0.80, "auc_roc": 0.80}

# Probability cut-off that turns a predicted P(ASD) into a class label.
DECISION_THRESHOLD = 0.5

# Unit of evaluation for every Section 3.6.6 metric. The model only ever
# TRAINS on augmented recordings, but it is SCORED on the held-out
# children's original (non-augmented) recordings - one prediction per
# child - because an original recording is what the model would receive
# in use. Alternatives, reported alongside in run_manifest.json:
#   "variant_mean" - mean P(ASD) over a held-out child's 7 variants
#   "recording"    - every augmented recording scored separately (the
#                    previous behaviour; inflates n sevenfold)
EVALUATION_UNIT = "original"
EVALUATION_UNITS = ("original", "variant_mean", "recording")

# How the threshold check is decided. Metrics are computed on the pooled
# out-of-fold, participant-level predictions (100 children) with a
# participant bootstrap 95% CI. "point" passes a metric if its pooled
# estimate >= the threshold; "ci_lower" requires the lower CI bound to
# clear it (stricter).
THRESHOLD_BASIS = "point"
EVAL_BOOTSTRAP_N = 2000

# XGBoost is one of the four classifiers named in the thesis. If the
# package is missing the pipeline stops rather than silently substituting
# another model; set True only for a quick smoke test, and the substitute
# is then labelled as such in every report and in run_manifest.json.
ALLOW_XGBOOST_FALLBACK = False

# Exploratory deep models: fixed training budget (no early stopping).
DEEP_EPOCHS = 25
DEEP_BATCH_SIZE = 16

# Step 3.6.5 statistics
FDR_Q = 0.05
BOOTSTRAP_N = 2000
COHENS_D_MODERATE = 0.5      # conventional small/medium/large = .2/.5/.8
RANK_BISERIAL_MODERATE = 0.30  # conventional small/medium/large = .1/.3/.5
ALPHA_NORMALITY = 0.05

# Two of the 56 features are exact functions of another feature, so
# testing them would add duplicate tests to the Benjamini-Hochberg family:
#   swing_time_pct        = 1 - stance_time_pct
#   cadence_steps_per_min = 120 / gait_cycle_time_s
# Section 3.6.5 therefore tests 54 features and reports these two as
# "derived" (their verdict is that of the feature they are derived from).
# The classifiers still receive all 56.
STATS_DERIVED_FEATURES = {
    "swing_time_pct": "stance_time_pct",
    "cadence_steps_per_min": "gait_cycle_time_s",
}
