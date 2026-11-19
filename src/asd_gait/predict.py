"""Score new recordings with the saved model.

    python predict.py recording1.csv recording2.csv ...
    python predict.py --model deployment_model.joblib data/new/*.csv

Each CSV is one gait-cycle recording in the per-frame format described in
real_data_loader.py (<Joint>_X/_Y/_Z columns for all 25 Kinect v2 joints).
The recording goes through exactly the same feature extraction as the
training data, then the saved pipeline returns P(ASD) and a label at the
decision threshold stored with the model.

The output supports screening only: a positive result is a prompt for
clinical assessment, not a diagnosis. A model trained on synthetic data
(data_source = "synthetic") must not be used on real children at all.
"""
from __future__ import annotations
import argparse
import sys

import joblib
import numpy as np

from asd_gait.feature_cache import CACHE_VERSION
from asd_gait.feature_extraction import extract, FEATURE_NAMES
from asd_gait.real_data_loader import load_skeleton_sequence

MIN_FRAMES = 15  # below this the Savitzky-Golay filter and spline are unreliable


def load_bundle(path: str, allow_rejected: bool = False) -> dict:
    """Loads a bundle and refuses it unless it is safe to score with.

    A bundle whose metadata says deployable=false failed the Section
    3.6.6 threshold check, so it must not be used on children;
    allow_rejected=True loads it anyway, for inspection only. A bundle
    with no `deployable` field predates the check and is treated the same
    way."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "estimator" not in bundle:
        raise ValueError(f"{path} is not a model bundle written by this version of run_all.py; "
                         f"re-run run_all.py to create one.")
    meta = bundle["meta"]
    if meta["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("The saved model expects a different feature set than this code produces.")
    if meta.get("feature_extraction_version") != CACHE_VERSION:
        raise ValueError("The saved model was trained with a different feature-extraction version; "
                         "re-run run_all.py.")
    if meta.get("deployable") is not True and not allow_rejected:
        failed = ", ".join(meta.get("rejected_because") or ["threshold check not recorded"])
        raise ValueError(
            f"This model is not deployable: it failed the Section 3.6.6 threshold check "
            f"({failed}), so it must not be used to score children. Pass "
            f"--allow-rejected-model to load it for inspection only.")
    return bundle


def predict_sequence(bundle: dict, seq: np.ndarray) -> dict:
    if seq.ndim != 3 or seq.shape[1:] != (25, 3):
        raise ValueError(f"Expected a (frames, 25, 3) sequence, got {seq.shape}.")
    if seq.shape[0] < MIN_FRAMES:
        raise ValueError(f"Recording has {seq.shape[0]} frames; at least {MIN_FRAMES} are needed.")
    if not np.isfinite(seq).all():
        raise ValueError("Recording contains missing or non-numeric joint coordinates.")
    features = extract(seq)["features"].reshape(1, -1)
    est = bundle["estimator"]
    p_asd = float(est.predict_proba(features)[0, list(est.classes_).index(1)])
    threshold = bundle["meta"]["decision_threshold"]
    return {"p_asd": p_asd, "label": "ASD" if p_asd >= threshold else "TD", "threshold": threshold}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="+", help="per-frame skeleton CSV(s)")
    parser.add_argument("--model", default="deployment_model.joblib")
    parser.add_argument("--allow-rejected-model", action="store_true",
                        help="score with a model that failed the threshold check "
                             "(inspection only - never for real children)")
    args = parser.parse_args(argv)

    try:
        bundle = load_bundle(args.model, allow_rejected=args.allow_rejected_model)
    except ValueError as exc:
        print(f"{args.model}: NOT USABLE - {exc}")
        return 1
    meta = bundle["meta"]
    print(f"model: {meta['model_name']}  data source: {meta['data_source']}  "
          f"threshold: {meta['decision_threshold']}")
    if meta["data_source"] == "synthetic":
        print("WARNING: this model was trained on SYNTHETIC data - demonstration only.")
    if meta.get("deployable") is not True:
        print("WARNING: this model FAILED the threshold check "
              f"({', '.join(meta.get('rejected_because') or ['not recorded'])}) - "
              "inspection only, not for use on children.")
    status = 0
    for path in args.csv:
        try:
            out = predict_sequence(bundle, load_skeleton_sequence(path))
            print(f"{path}: P(ASD) = {out['p_asd']:.3f} -> {out['label']}")
        except (ValueError, KeyError) as exc:
            print(f"{path}: NOT SCORED - {exc}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
