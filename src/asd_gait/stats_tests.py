"""Step 3.6.5 - Statistical tests for group differences (H0 vs H1).

Runs entirely on the 100 unique, non-augmented participants (50 ASD / 50
TD) - one row per child - independently of the classifier pipeline in
classical_models.py. Produces its own, self-contained verdict; it is
never combined with the Step 3.6.6 classifier metrics into a single
number (see run_all.py).
"""
from __future__ import annotations
import numpy as np
from scipy import stats

from asd_gait.config import (FDR_Q, BOOTSTRAP_N, COHENS_D_MODERATE, RANK_BISERIAL_MODERATE,
                    ALPHA_NORMALITY, SEEDS, STATS_DERIVED_FEATURES)
from asd_gait.feature_extraction import FEATURE_NAMES

H1_LABEL = "H1 evidence"
H0_LABEL = "H0 retained"
DERIVED_LABEL = "derived (not tested)"


def benjamini_hochberg(pvals: np.ndarray, q: float = FDR_Q) -> np.ndarray:
    """Standard BH step-up FDR correction. Returns per-test adjusted
    (corrected) p-values; compare to `q` for significance."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adjusted = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity (step-up): adjusted p-values must be non-decreasing
    # from the largest rank down
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty(n)
    out[order] = adjusted
    return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    n1, n2 = len(a), len(b)
    pooled_sd = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if pooled_sd < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_sd)


def rank_biserial_from_u(u_stat: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from the Mann-Whitney U statistic of the
    FIRST sample (scipy's convention: U counts the pairs in which the
    first sample is larger). Positive means the first sample (ASD) tends
    to be larger - the same direction as Cohen's d, so the two effect
    sizes can sit in one table without their signs meaning opposite
    things (previously r was computed as 1 - 2U/(n1*n2), the reverse)."""
    return float((2 * u_stat) / (n1 * n2) - 1)


def bootstrap_ci(a: np.ndarray, b: np.ndarray, effect_fn, n_boot: int = BOOTSTRAP_N,
                  rng: np.random.Generator | None = None) -> tuple[float, float]:
    if rng is None:
        rng = np.random.default_rng(SEEDS["bootstrap_stats"])
    n1, n2 = len(a), len(b)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        a_s = rng.choice(a, size=n1, replace=True)
        b_s = rng.choice(b, size=n2, replace=True)
        boots[i] = effect_fn(a_s, b_s)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def test_one_feature(asd_vals: np.ndarray, td_vals: np.ndarray,
                     rng: np.random.Generator | None = None) -> dict:
    # 1. normality check per group
    sw_asd_p = stats.shapiro(asd_vals).pvalue if len(asd_vals) >= 3 else 0.0
    sw_td_p = stats.shapiro(td_vals).pvalue if len(td_vals) >= 3 else 0.0
    both_normal = (sw_asd_p > ALPHA_NORMALITY) and (sw_td_p > ALPHA_NORMALITY)

    if both_normal:
        test_name = "Welch t-test"
        t_stat, p_val = stats.ttest_ind(asd_vals, td_vals, equal_var=False)
        effect_fn = cohens_d
        effect = cohens_d(asd_vals, td_vals)
        moderate_threshold = COHENS_D_MODERATE
        effect_name = "Cohen's d"
    else:
        test_name = "Mann-Whitney U"
        u_stat, p_val = stats.mannwhitneyu(asd_vals, td_vals, alternative="two-sided")
        n1, n2 = len(asd_vals), len(td_vals)
        effect = rank_biserial_from_u(u_stat, n1, n2)

        def effect_fn(a, b):
            u, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
            return rank_biserial_from_u(u, len(a), len(b))

        moderate_threshold = RANK_BISERIAL_MODERATE
        effect_name = "rank-biserial r"

    ci_lo, ci_hi = bootstrap_ci(asd_vals, td_vals, effect_fn, rng=rng)

    return {
        "shapiro_p_asd": sw_asd_p, "shapiro_p_td": sw_td_p, "both_normal": both_normal,
        "test_name": test_name, "p_value": float(p_val),
        "effect_name": effect_name, "effect_size": effect,
        "effect_ci_low": ci_lo, "effect_ci_high": ci_hi,
        "moderate_threshold": moderate_threshold,
    }


def run_group_difference_tests(X: np.ndarray, y: np.ndarray) -> list[dict]:
    """X: (100, 56) feature matrix from the non-augmented participant set.
    y: (100,) array of 'ASD'/'TD' labels.

    54 features are tested. The two in config.STATS_DERIVED_FEATURES are
    exact functions of another feature, so they are left out of the
    Benjamini-Hochberg family (testing them would only duplicate a test)
    and are reported with the label DERIVED_LABEL plus the feature they
    follow. One seeded bootstrap generator is shared across features, so
    the whole report is reproducible."""
    asd_mask, td_mask = (y == "ASD"), (y == "TD")
    rng = np.random.default_rng(SEEDS["bootstrap_stats"])
    tested, derived = [], []
    for j, name in enumerate(FEATURE_NAMES):
        if name in STATS_DERIVED_FEATURES:
            derived.append({"feature": name, "derived_from": STATS_DERIVED_FEATURES[name],
                            "verdict": DERIVED_LABEL})
            continue
        res = test_one_feature(X[asd_mask, j], X[td_mask, j], rng=rng)
        res["feature"] = name
        tested.append(res)

    pvals = np.array([r["p_value"] for r in tested])
    corrected = benjamini_hochberg(pvals, q=FDR_Q)
    for r, p_adj in zip(tested, corrected):
        r["p_value_fdr"] = float(p_adj)
        sig = r["p_value_fdr"] <= FDR_Q
        moderate_or_larger = abs(r["effect_size"]) >= r["moderate_threshold"]
        ci_excludes_zero = not (r["effect_ci_low"] <= 0 <= r["effect_ci_high"])
        r["verdict"] = H1_LABEL if (sig and moderate_or_larger and ci_excludes_zero) else H0_LABEL
    return tested + derived


def summarise(results: list[dict]) -> str:
    tested = [r for r in results if r["verdict"] != DERIVED_LABEL]
    derived = [r for r in results if r["verdict"] == DERIVED_LABEL]
    n_h1 = sum(r["verdict"] == H1_LABEL for r in tested)
    lines = [f"{n_h1} / {len(tested)} tested features show H1 evidence "
             f"(corrected p <= {FDR_Q}, |effect size| >= moderate threshold, CI excludes 0); "
             f"H0 is retained for the other {len(tested) - n_h1}."]
    if derived:
        lines.append("Not tested (exact functions of another feature): " + ", ".join(
            f"{r['feature']} (follows {r['derived_from']})" for r in derived))
    if n_h1:
        lines.append("Effect sizes are signed so that a positive value means ASD > TD.")
        for r in sorted(tested, key=lambda r: r["p_value_fdr"]):
            if r["verdict"] == H1_LABEL:
                lines.append(
                    f"  - {r['feature']}: {r['test_name']}, p_fdr={r['p_value_fdr']:.4g}, "
                    f"{r['effect_name']}={r['effect_size']:.3f} "
                    f"[{r['effect_ci_low']:.3f}, {r['effect_ci_high']:.3f}]"
                )
    return "\n".join(lines)


if __name__ == "__main__":
    from asd_gait.feature_cache import load_stats_cache
    X, _, y, _, source = load_stats_cache()
    print(f"data source: {source}")
    results = run_group_difference_tests(X, y)
    print(summarise(results))
