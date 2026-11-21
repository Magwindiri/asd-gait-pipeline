"""Persists what a run of run_all.py decided, so every reported number can
be traced back to its inputs.

  run_manifest.json        - data source, seeds, package versions, the
                             configuration that matters for the results,
                             Section 3.6.5 verdicts, Section 3.6.6 per-fold
                             and pooled metrics (every evaluation unit), each
                             model's pooled out-of-fold predictions in the
                             evaluation unit (for ROC curves), XGBoost's
                             per-round loss history, the final model and its
                             hyperparameters, the threshold check,
                             augmentation diagnostics and, with --deep, the
                             deep models' loss histories.
  deployment_model.joblib  - a bundle: the fitted pipeline plus everything
                             needed to use it correctly (feature names,
                             decision threshold, data source). predict.py
                             reads this bundle.
  deployment_model.meta.json - the bundle's metadata as readable JSON.
"""
from __future__ import annotations
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib
import numpy as np

from asd_gait import config      # replaces `import config`

DEFAULT_MANIFEST_PATH = "run_manifest.json"
DEFAULT_MODEL_PATH = "deployment_model.joblib"
DEFAULT_MODEL_META_PATH = "deployment_model.meta.json"
BUNDLE_FORMAT = 2

_PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "xgboost", "torch")


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def config_snapshot() -> dict:
    keys = ("OUTER_K", "INNER_K", "SEEDS", "CLASSICAL_GRIDS", "SELECT_K_GRID", "DEEP_GRIDS",
            "THRESHOLDS", "DECISION_THRESHOLD", "THRESHOLD_SELECTION",
            "THRESHOLD_J_TOLERANCE",
            "EVALUATION_UNIT", "THRESHOLD_BASIS",
            "EVAL_BOOTSTRAP_N", "FDR_Q", "BOOTSTRAP_N", "COHENS_D_MODERATE",
            "RANK_BISERIAL_MODERATE", "ALPHA_NORMALITY", "STATS_DERIVED_FEATURES",
            "N_FRAMES_NORM", "SG_WINDOW", "SG_POLYORDER", "DEEP_EPOCHS", "DEEP_BATCH_SIZE",
            "ALLOW_XGBOOST_FALLBACK")
    return {k: getattr(config, k) for k in keys}


def _jsonable(obj):
    """Recursively converts numpy types to plain Python for json.dump."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _model_block(res: dict) -> dict:
    block = {
        "evaluation_unit": res["evaluation_unit"],
        "threshold_selection": res.get("threshold_selection", "fixed"),
        "pooled": res["pooled"],
        "fold_summary": {m: {k: v for k, v in vals.items() if k != "per_fold"}
                         for m, vals in res["summary"].items()},
        "folds": [{k: v for k, v in f.items()} for f in res["folds"]],
    }
    # per-fold training curves: XGBoost's per-round loss (classical) and the
    # deep models' per-epoch loss, one {"train_loss", "heldout_loss"} per fold
    if res.get("loss_history"):
        block["loss_history"] = res["loss_history"]
    # the pooled out-of-fold predictions behind "pooled" in the evaluation
    # unit - one row per held-out child - so ROC curves can be drawn and
    # every pooled metric recomputed from the manifest alone
    oof = (res.get("oof") or {}).get(res["evaluation_unit"])
    if oof is not None:
        block["oof_predictions"] = {"unit": res["evaluation_unit"],
                                    **{k: oof[k] for k in ("pid", "y", "score", "threshold")}}
    return block


def _stats_block(stats_results: list[dict]) -> dict:
    """Section 3.6.5 for the manifest.

    The per-feature Shapiro-Wilk p-values are kept, not just the name of
    the test they selected: the method is "Shapiro-Wilk -> Welch t or
    Mann-Whitney U", so a reader has to be able to see which branch each
    feature took and how close the call was. `tests_used` counts the
    branches, which makes it obvious when one of them never ran."""
    from asd_gait.stats_tests import H1_LABEL, DERIVED_LABEL
    tested = [r for r in stats_results if r["verdict"] != DERIVED_LABEL]
    tests_used = {}
    for r in tested:
        tests_used[r["test_name"]] = tests_used.get(r["test_name"], 0) + 1
    return {
        "n_features_tested": len(tested),
        "n_features_h1": sum(r["verdict"] == H1_LABEL for r in tested),
        "effect_size_sign": "positive = ASD > TD",
        "alpha_normality": config.ALPHA_NORMALITY,
        "tests_used": tests_used,
        "n_features_normal_in_both_groups": sum(bool(r.get("both_normal")) for r in tested),
        "features": [{k: r[k] for k in ("feature", "verdict", "test_name", "p_value",
                                         "p_value_fdr", "effect_name", "effect_size",
                                         "effect_ci_low", "effect_ci_high",
                                         "moderate_threshold", "shapiro_p_asd",
                                         "shapiro_p_td", "both_normal", "derived_from")
                      if k in r} for r in stats_results],
    }


def write_manifest(*, data_source: str, stats_results: list[dict], clf_results: dict,
                   final_model: dict, thresh: dict, xgboost_status: dict,
                   augmentation: dict | None = None, deep_results: dict | None = None,
                   path: str | Path = DEFAULT_MANIFEST_PATH) -> dict:
    from asd_gait.classical_models import SELECTED
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": data_source,
        "command": " ".join(sys.argv),
        "package_versions": package_versions(),
        "xgboost_slot": xgboost_status,
        "config": config_snapshot(),
        "section_3_6_5_statistics": _stats_block(stats_results),
        "section_3_6_6_classical_models": {n: _model_block(r) for n, r in clf_results.items()},
        "threshold_check": {
            "applies_to": SELECTED,
            "basis": f"pooled participant-level metrics, {config.THRESHOLD_BASIS}",
            "evaluation_unit": config.EVALUATION_UNIT,
            "result": thresh,
        },
        "final_model": {k: v for k, v in final_model.items() if k != "estimator"},
    }
    if augmentation is not None:
        manifest["augmentation_diagnostics"] = augmentation
    if deep_results:
        manifest["exploratory_deep_models"] = {
            "run": True,
            "models": {n: {**_model_block(r), "loss_history": r["loss_history"]}
                       for n, r in deep_results.items()},
        }
    else:
        # recorded explicitly: an absent key reads as "not applicable", and a
        # reader should not have to infer from a missing section that the
        # LSTM / GRU / ST-GCN comparison simply was not asked for
        manifest["exploratory_deep_models"] = {
            "run": False,
            "models": None,
            "note": "not run: the --deep flag was not given. This is not a result about "
                    "the deep models - they were not evaluated on this run.",
        }
    manifest = _jsonable(manifest)
    Path(path).write_text(json.dumps(manifest, indent=2))
    return manifest


def save_deployment_artifact(final_model: dict, thresh: dict, data_source: str,
                             model_path: str | Path = DEFAULT_MODEL_PATH,
                             meta_path: str | Path = DEFAULT_MODEL_META_PATH) -> dict:
    """Saves the fitted pipeline together with what is needed to use it:
    feature names (the input contract), decision threshold and provenance.

    A model that did not pass the Section 3.6.6 threshold check is still
    written - it is wanted for inspection, and writing nothing would
    leave a passing bundle from an earlier run lying around looking
    current - but its metadata carries deployable=false and the reason,
    and predict.py refuses to score with it unless explicitly overridden.
    The bundle used to be written as deployable whatever the check said,
    which is how a model with a pooled specificity of 0.56 against a
    target of 0.80 came to be saved as the deployment model."""
    from asd_gait.feature_extraction import FEATURE_NAMES
    from asd_gait.feature_cache import CACHE_VERSION
    rejected_because = sorted(k for k, passed in thresh.items() if not passed)
    meta = {
        "bundle_format": BUNDLE_FORMAT,
        "model_name": final_model["name"],
        "best_params": final_model["best_params"],
        "data_source": data_source,
        "trained_on": "all augmented recordings of every participant (not separately evaluated; "
                      "see run_manifest.json SelectedByInnerCV for the procedure's estimate)",
        "threshold_check": thresh,
        "deployable": not rejected_because,
        "rejected_because": rejected_because,
        "decision_threshold": float(final_model.get("decision_threshold",
                                                    config.DECISION_THRESHOLD)),
        "threshold_selection": final_model.get("threshold_selection", "fixed"),
        "feature_names": list(FEATURE_NAMES),
        "feature_extraction_version": CACHE_VERSION,
        "package_versions": package_versions(),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta = _jsonable(meta)
    joblib.dump({"estimator": final_model["estimator"], "meta": meta}, model_path)
    Path(meta_path).write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print("package versions:", package_versions())
    print("This module is exercised by run_all.py; run that for a real manifest.")
