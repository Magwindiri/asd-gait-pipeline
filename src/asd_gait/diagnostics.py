"""Checks on the augmented release that should be read before trusting
the Section 3.6.6 numbers. Results are printed by run_all.py and stored
in run_manifest.json under "augmentation_diagnostics".

1. within_participant_share - for each feature, the share of its total
   variance that comes from differences between one child's own variants.
   Near 0 means the variants are close to copies of each other, so the
   700 recordings carry little more information than the 100 children.

2. original_vs_variants_shift - for each feature, how far a child's
   original recording sits from the mean of that child's variants, in
   units of the feature's standard deviation (median over children). Large
   values mean the augmented recordings the models train on look
   systematically different from the original recordings they are scored
   on and would receive in use.
"""
from __future__ import annotations
import numpy as np

from asd_gait.feature_extraction import FEATURE_NAMES


def augmentation_report(X_train: np.ndarray, pid_train: np.ndarray,
                        X_orig: np.ndarray | None = None,
                        pid_orig: np.ndarray | None = None) -> dict:
    ids = list(dict.fromkeys(pid_train))
    rows = {p: np.flatnonzero(pid_train == p) for p in ids}
    total_var = X_train.var(axis=0)
    within_var = np.mean([X_train[rows[p]].var(axis=0) for p in ids], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total_var > 0, within_var / total_var, np.nan)

    report = {
        "within_participant_share": {
            "median": float(np.nanmedian(share)),
            "n_features_below_5pct": int(np.sum(share < 0.05)),
            "per_feature": {n: float(v) for n, v in zip(FEATURE_NAMES, share)},
        }
    }

    if X_orig is not None:
        lookup = {p: i for i, p in enumerate(pid_orig)}
        common = [p for p in ids if p in lookup]
        sd = X_train.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        diffs = np.array([(X_orig[lookup[p]] - X_train[rows[p]].mean(axis=0)) / sd for p in common])
        median_shift = np.median(diffs, axis=0)  # signed: + means originals are higher
        order = np.argsort(-np.abs(median_shift))
        report["original_vs_variants_shift"] = {
            "n_participants": len(common),
            "median_abs_shift_sd": float(np.median(np.abs(median_shift))),
            "largest": [{"feature": FEATURE_NAMES[i], "median_shift_sd": float(median_shift[i])}
                        for i in order[:8]],
        }
    return report


def format_report(report: dict) -> str:
    w = report["within_participant_share"]
    lines = [f"Within-child share of feature variance across the 7 variants: median "
             f"{w['median']:.2f}; {w['n_features_below_5pct']} of {len(w['per_feature'])} "
             f"features below 0.05 (near-copies)."]
    s = report.get("original_vs_variants_shift")
    if s:
        lines.append(f"Originals vs. mean of their own variants: median |shift| "
                     f"{s['median_abs_shift_sd']:.2f} SD across features; largest:")
        lines += [f"  {d['feature']}: {d['median_shift_sd']:+.2f} SD" for d in s["largest"][:5]]
    return "\n".join(lines)
