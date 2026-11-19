"""The saved model bundle and predict.py: same feature extraction as
training, input checks, and the decision threshold stored with the model."""
import csv

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from asd_gait.config import JOINT_NAMES
from asd_gait.data_simulation import build_dataset
from asd_gait.feature_cache import build_feature_caches
from asd_gait.run_manifest import save_deployment_artifact
from asd_gait.predict import load_bundle, predict_sequence, main


@pytest.fixture
def bundle_path(tmp_path):
    stats_records, train_records = build_dataset(n_per_group=4, n_variants=1)
    _, (X, _, y, _) = build_feature_caches(stats_records, train_records)
    est = LogisticRegression(max_iter=2000).fit(X, (y == "ASD").astype(int))
    final = {"name": "LogisticRegression", "estimator": est, "best_params": {}}
    path = tmp_path / "model.joblib"
    save_deployment_artifact(final, {"sensitivity_pass": True}, data_source="synthetic",
                             model_path=path, meta_path=tmp_path / "model.meta.json")
    return path, stats_records[0]["sequence"]


def test_bundle_predicts_a_probability_and_label(bundle_path):
    path, seq = bundle_path
    out = predict_sequence(load_bundle(path), seq)
    assert 0.0 <= out["p_asd"] <= 1.0
    assert out["label"] in ("ASD", "TD")


def test_bad_inputs_are_rejected(bundle_path):
    path, seq = bundle_path
    bundle = load_bundle(path)
    with pytest.raises(ValueError):
        predict_sequence(bundle, seq[:5])
    bad = seq.copy(); bad[3, 2, 1] = np.nan
    with pytest.raises(ValueError):
        predict_sequence(bundle, bad)


def test_command_line_scores_a_csv(bundle_path, tmp_path, capsys):
    path, seq = bundle_path
    csv_path = tmp_path / "rec.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"{j}_{a}" for j in JOINT_NAMES for a in "XYZ"])
        w.writerows(seq.reshape(len(seq), -1).tolist())
    assert main([str(csv_path), "--model", str(path)]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "P(ASD)" in out


@pytest.fixture
def rejected_bundle_path(tmp_path):
    """A bundle that failed the Section 3.6.6 threshold check - exactly
    what the pipeline used to save as the deployment model."""
    stats_records, train_records = build_dataset(n_per_group=4, n_variants=1)
    _, (X, _, y, _) = build_feature_caches(stats_records, train_records)
    est = LogisticRegression(max_iter=2000).fit(X, (y == "ASD").astype(int))
    final = {"name": "LogisticRegression", "estimator": est, "best_params": {},
             "decision_threshold": 0.42, "threshold_selection": "youden_inner"}
    path = tmp_path / "rejected.joblib"
    save_deployment_artifact(final, {"sensitivity_pass": True, "specificity_pass": False,
                                     "auc_roc_pass": True},
                             data_source="synthetic", model_path=path,
                             meta_path=tmp_path / "rejected.meta.json")
    return path, stats_records[0]["sequence"]


def test_a_model_that_failed_the_threshold_check_is_refused(rejected_bundle_path):
    path, _ = rejected_bundle_path
    with pytest.raises(ValueError, match="not deployable"):
        load_bundle(path)


def test_a_rejected_model_can_still_be_loaded_for_inspection(rejected_bundle_path):
    path, seq = rejected_bundle_path
    bundle = load_bundle(path, allow_rejected=True)
    assert bundle["meta"]["deployable"] is False
    assert bundle["meta"]["rejected_because"] == ["specificity_pass"]
    assert bundle["meta"]["decision_threshold"] == 0.42
    assert 0.0 <= predict_sequence(bundle, seq)["p_asd"] <= 1.0


def test_the_command_line_refuses_a_rejected_model_without_the_flag(rejected_bundle_path,
                                                                   tmp_path, capsys):
    path, seq = rejected_bundle_path
    csv_path = tmp_path / "rec.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"{j}_{a}" for j in JOINT_NAMES for a in "XYZ"])
        w.writerows(seq.reshape(len(seq), -1).tolist())

    assert main([str(csv_path), "--model", str(path)]) == 1
    assert "NOT USABLE" in capsys.readouterr().out

    assert main([str(csv_path), "--model", str(path), "--allow-rejected-model"]) == 0
    out = capsys.readouterr().out
    assert "FAILED the threshold check" in out and "P(ASD)" in out


def test_a_passing_model_records_that_it_is_deployable(bundle_path):
    path, _ = bundle_path
    assert load_bundle(path)["meta"]["deployable"] is True
