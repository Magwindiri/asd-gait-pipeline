"""plot_roc: building the curves from the manifest and writing the PNG."""
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from asd_gait.plot_roc import roc_inputs, main

Y = [0, 0, 0, 1, 1, 1]


def _block(score, sens=0.67, spec=0.67):
    m = lambda v: {"value": v, "ci95_low": v - 0.2, "ci95_high": min(v + 0.2, 1.0)}
    return {
        "evaluation_unit": "original",
        "pooled": {"original": {"auc_roc": m(roc_auc_score(Y, score)),
                                "sensitivity": m(sens), "specificity": m(spec)}},
        "oof_predictions": {"unit": "original", "pid": list("abcdef"), "y": Y,
                            "score": score, "threshold": [0.5] * 6},
    }


def _manifest(deep=None):
    return {
        "section_3_6_6_classical_models": {
            "LogisticRegression": _block([0.1, 0.4, 0.35, 0.8, 0.3, 0.9]),
            "SelectedByInnerCV": _block([0.2, 0.1, 0.3, 0.7, 0.8, 0.6]),
            "RandomForest": {"evaluation_unit": "original", "pooled": {}},  # older manifest
        },
        "exploratory_deep_models": {"run": bool(deep), "models": deep},
    }


def test_one_curve_per_model_with_predictions_and_the_right_family():
    curves = {c["name"]: c for c in roc_inputs(_manifest(deep={"LSTM": _block([.5] * 3 + [.6] * 3)}))}
    assert set(curves) == {"LogisticRegression", "SelectedByInnerCV", "LSTM"}
    assert curves["SelectedByInnerCV"]["family"] == "selected"
    assert curves["LSTM"]["family"] == "deep"
    assert curves["SelectedByInnerCV"]["auc"] == 1.0
    assert curves["LogisticRegression"]["operating_point"] == pytest.approx((0.33, 0.67))


def test_main_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "run_manifest.json"
    path.write_text(json.dumps(_manifest()))
    out = tmp_path / "roc.png"
    main(["--manifest", str(path), "--out", str(out)])
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_manifest_without_predictions_is_refused_with_advice(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "run_manifest.json"
    path.write_text(json.dumps({"section_3_6_6_classical_models": {}}))
    with pytest.raises(SystemExit):
        main(["--manifest", str(path), "--out", str(tmp_path / "x.png")])


def test_the_manifest_keeps_the_predictions_behind_the_pooled_metrics(tmp_path):
    from asd_gait.run_manifest import _model_block
    res = {"evaluation_unit": "original", "pooled": {}, "summary": {}, "folds": [],
           "oof": {"original": {"pid": np.array(["a", "b"]), "y": np.array([0, 1]),
                                "score": np.array([0.2, 0.9]), "threshold": np.array([0.5, 0.5])},
                   "recording": {"pid": [], "y": [], "score": [], "threshold": []}}}
    block = _model_block(res)
    assert block["oof_predictions"]["unit"] == "original"
    np.testing.assert_array_equal(block["oof_predictions"]["score"], [0.2, 0.9])
