"""Correctness checks for Section 3.6.5's statistical building blocks."""
import numpy as np
from scipy import stats

from asd_gait.config import STATS_DERIVED_FEATURES
from asd_gait.feature_extraction import FEATURE_NAMES
from asd_gait.stats_tests import (benjamini_hochberg, cohens_d, rank_biserial_from_u,
                         run_group_difference_tests, DERIVED_LABEL, H0_LABEL, H1_LABEL)


def test_benjamini_hochberg_matches_hand_calculation():
    pvals = np.array([0.01, 0.04, 0.03, 0.005, 0.20])
    adjusted = benjamini_hochberg(pvals, q=0.05)
    # hand calculation: sorted p = .005 .01 .03 .04 .20 -> p*n/rank = .025 .025 .05 .05 .20
    np.testing.assert_allclose(adjusted, [0.025, 0.05, 0.05, 0.025, 0.20])


def test_cohens_d_zero_for_identical_distributions():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert cohens_d(a, a.copy()) == 0.0


def test_effect_sizes_share_one_sign_convention():
    # ASD (first sample) clearly higher -> both effect sizes positive
    asd = np.array([5.0, 6.0, 7.0, 8.0])
    td = np.array([1.0, 2.0, 3.0, 4.0])
    u = stats.mannwhitneyu(asd, td, alternative="two-sided").statistic
    assert cohens_d(asd, td) > 0
    assert rank_biserial_from_u(u, len(asd), len(td)) == 1.0
    u_rev = stats.mannwhitneyu(td, asd, alternative="two-sided").statistic
    assert rank_biserial_from_u(u_rev, len(td), len(asd)) == -1.0


def test_derived_features_are_not_tested_and_family_has_54():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, len(FEATURE_NAMES)))
    y = np.array(["ASD"] * 20 + ["TD"] * 20)
    results = run_group_difference_tests(X, y)
    derived = {r["feature"] for r in results if r["verdict"] == DERIVED_LABEL}
    assert derived == set(STATS_DERIVED_FEATURES)
    tested = [r for r in results if r["verdict"] != DERIVED_LABEL]
    assert len(tested) == 54
    assert {r["verdict"] for r in tested} <= {H0_LABEL, H1_LABEL}


def test_group_difference_report_is_reproducible():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, len(FEATURE_NAMES)))
    X[:15, 0] += 2.0
    y = np.array(["ASD"] * 15 + ["TD"] * 15)
    a = run_group_difference_tests(X, y)
    b = run_group_difference_tests(X, y)
    assert [r.get("effect_ci_low") for r in a] == [r.get("effect_ci_low") for r in b]
