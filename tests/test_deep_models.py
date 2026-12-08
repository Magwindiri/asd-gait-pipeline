"""Exploratory deep models: same folds and evaluation unit as the
classical models, seeded (reproducible), and a loss history per fold.
Skipped automatically if PyTorch is not installed; the GPU test is skipped
unless PyTorch can see a CUDA GPU.

The CPU tests pass device="cpu" explicitly: with the default "auto" they
would move to the GPU on a machine that has one, where scores are not
bit-identical to the CPU."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from asd_gait.data_simulation import build_dataset  # noqa: E402
from asd_gait.feature_cache import build_feature_caches  # noqa: E402
from asd_gait.deep_models import nested_cv_deep, resolve_device  # noqa: E402

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU visible")


def _data():
    stats_records, train_records = build_dataset(n_per_group=5, n_variants=2)
    (_, S_o, _, pid_o), (_, S, y_str, pid) = build_feature_caches(stats_records, train_records)
    return S, (y_str == "ASD").astype(int), pid, S_o, pid_o


def test_gru_runs_reproducibly_and_logs_losses():
    S, y, pid, S_o, pid_o = _data()
    a = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cpu")
    b = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cpu")
    np.testing.assert_allclose(a["oof"]["original"]["score"], b["oof"]["original"]["score"])
    assert sorted(a["oof"]["original"]["pid"]) == sorted(pid_o)
    assert len(a["loss_history"]) == 5
    assert all(len(h["train_loss"]) == len(h["heldout_loss"]) == 1 for h in a["loss_history"])

    # what the manifest logs about how the model was built and tuned
    assert a["spec"]["epochs"] == 1 and a["spec"]["eligible_for_deployment"] is False
    assert a["spec"]["input_shape"] == [100, 75]
    fold = a["folds"][0]
    for key in ("best_params", "inner_cv_auc_by_params", "seed", "n_parameters",
                "decision_threshold"):
        assert key in fold
    assert fold["best_params"] in [g["params"] for g in fold["inner_cv_auc_by_params"]]
    assert fold["n_parameters"] > 0


def _reloaded_scores(res, name, weights_dir, S_o, pid_o, fold_i=0):
    """Fold `fold_i`'s saved weights, reloaded on the CPU, scored on that
    fold's held-out children; returned with the scores the run recorded."""
    from asd_gait.deep_models import _build_model, _model_input, _predict_proba
    fold = res["folds"][fold_i]
    model = _build_model(name, fold["best_params"], fold["seed"])
    model.load_state_dict(torch.load(weights_dir / f"{name}_fold{fold_i}.pt"))
    rows = [list(pid_o).index(p) for p in fold["heldout_pids"]]
    oof = res["oof"]["original"]
    recorded = [oof["score"][list(oof["pid"]).index(p)] for p in fold["heldout_pids"]]
    return _predict_proba(model, _model_input(name, S_o[rows])), np.array(recorded)


def test_provenance_fold_membership_runtime_and_reloadable_weights(tmp_path):
    import hashlib
    S, y, pid, S_o, pid_o = _data()
    res = nested_cv_deep("LSTM", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1,
                         weights_dir=tmp_path, device="cpu")

    # every child is held out exactly once
    held = [p for f in res["folds"] for p in f["heldout_pids"]]
    assert sorted(held) == sorted(str(p) for p in pid_o)

    assert res["runtime"]["device"] == "cpu"
    assert res["runtime"]["deterministic_algorithms"] is True

    fold = res["folds"][0]
    path = tmp_path / "LSTM_fold0.pt"
    assert fold["weights_path"] == path.as_posix()
    assert fold["weights_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    reloaded, recorded = _reloaded_scores(res, "LSTM", tmp_path, S_o, pid_o)
    np.testing.assert_allclose(reloaded, recorded, rtol=1e-6)


def test_no_weights_are_written_unless_asked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    S, y, pid, S_o, pid_o = _data()
    res = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cpu")
    assert "weights_path" not in res["folds"][0]
    assert not list(tmp_path.iterdir())


def test_every_deep_model_has_a_spec():
    from asd_gait.deep_models import deep_model_spec
    for name in ("LSTM", "GRU", "ST-GCN"):
        spec = deep_model_spec(name)
        assert spec["architecture"] and spec["hyperparameter_grid"]
    assert deep_model_spec("ST-GCN")["input_shape"] == [100, 25, 3]


def test_progress_lines_are_printed_only_when_asked(capsys):
    S, y, pid, S_o, pid_o = _data()
    nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cpu")
    assert capsys.readouterr().out == ""

    nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cpu",
                   verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert "5 outer folds" in lines[0] and "on cpu" in lines[0]
    assert sum(" grid " in line for line in lines) == 5 * 2      # 5 folds x 2 grid settings
    done = [line for line in lines if " done: " in line]
    assert len(done) == 5 and "left]" in done[0] and "left" not in done[-1]
    assert "GRU finished in" in lines[-1]


def test_clock_format():
    from asd_gait.deep_models import _clock
    assert _clock(5) == "0:05" and _clock(125) == "2:05" and _clock(3725) == "1:02:05"


def test_device_resolution():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == ("cuda" if torch.cuda.is_available() else "cpu")
    with pytest.raises(ValueError):
        resolve_device("tpu")
    if not torch.cuda.is_available():
        # asking for the GPU without one is an error, never a silent CPU run
        with pytest.raises(RuntimeError, match="GPU was requested"):
            resolve_device("cuda")


@needs_gpu
def test_gpu_run_matches_cpu_and_its_weights_load_on_the_cpu(tmp_path):
    S, y, pid, S_o, pid_o = _data()
    gpu = nested_cv_deep("ST-GCN", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1,
                         weights_dir=tmp_path, device="cuda")
    cpu = nested_cv_deep("ST-GCN", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1,
                         device="cpu")
    assert gpu["runtime"]["device"] == "cuda" and gpu["runtime"]["gpu_name"]
    assert gpu["runtime"]["cudnn_deterministic"] is True

    # same folds, same children, same initial weights and batch order: only
    # floating-point rounding separates the two devices
    assert [f["heldout_pids"] for f in gpu["folds"]] == [f["heldout_pids"] for f in cpu["folds"]]
    np.testing.assert_allclose(gpu["oof"]["original"]["score"], cpu["oof"]["original"]["score"],
                               atol=1e-3)

    # GPU-trained weights are saved as CPU tensors and reload without a GPU
    reloaded, recorded = _reloaded_scores(gpu, "ST-GCN", tmp_path, S_o, pid_o)
    np.testing.assert_allclose(reloaded, recorded, atol=1e-4)


@needs_gpu
def test_gpu_runs_are_repeatable():
    S, y, pid, S_o, pid_o = _data()
    a = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cuda")
    b = nested_cv_deep("GRU", S, y, pid, S_orig=S_o, pid_orig=pid_o, epochs=1, device="cuda")
    np.testing.assert_allclose(a["oof"]["original"]["score"], b["oof"]["original"]["score"],
                               rtol=1e-6)
