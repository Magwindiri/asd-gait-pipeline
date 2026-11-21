"""plot_loss: finding curves in the manifest and writing the PNG."""
import json

import pytest

from asd_gait.plot_loss import load_loss_history, main

HIST = [{"train_loss": [0.69, 0.5, 0.4], "heldout_loss": [0.69, 0.6, 0.62]}] * 2


def _manifest(deep=None):
    return {
        "section_3_6_6_classical_models": {"XGBoost": {"loss_history": HIST},
                                           "RandomForest": {}},
        "exploratory_deep_models": {"run": bool(deep), "models": deep},
    }


def test_finds_xgboost_and_deep_histories_with_the_right_axis():
    m = _manifest(deep={"LSTM": {"loss_history": HIST}})
    assert load_loss_history(m, "XGBoost") == (HIST, "boosting round")
    assert load_loss_history(m, "LSTM") == (HIST, "epoch")


def test_missing_history_names_the_models_that_have_one():
    with pytest.raises(KeyError, match="XGBoost"):
        load_loss_history(_manifest(), "RandomForest")


def test_main_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "run_manifest.json"
    path.write_text(json.dumps(_manifest()))
    out = tmp_path / "loss.png"
    main(["--manifest", str(path), "--out", str(out)])
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
