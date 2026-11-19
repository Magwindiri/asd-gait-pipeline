"""Step 3.6.2/3.6.3 - exploratory sequence-based (LSTM, GRU) and
graph-based (ST-GCN) deep models. These skip the Step 3.6.1 hand-crafted
feature vector entirely and consume the normalised (100, 25, 3) skeletal
sequence directly.

They are exploratory comparison only - never eligible for deployment
(Step 3.6.2's deployment rule restricts that choice to the four classical
models) - but they use exactly the same outer folds (cv_splits.py), the
same full inner k=4 tuning loop, and the same evaluation unit (by default
each held-out child's original recording) as the classical models, so
their numbers are directly comparable to the Step 3.6.6 table.

Training uses a fixed budget (config.DEEP_EPOCHS, no early stopping) and
is seeded per fold. For every outer fold the per-epoch training loss and
held-out loss of the refitted model are recorded in the result
("loss_history") so convergence can be plotted. The held-out loss is
monitored only: it never influences training or model choice.

Requires PyTorch (`pip install torch`). If it is not installed, calling
run_deep_model() raises an informative ImportError rather than failing
silently - the rest of the pipeline (classical models + statistics) does
not depend on this module at all.
"""
from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    _HAVE_TORCH = True
except ImportError:
    _HAVE_TORCH = False

from sklearn.metrics import roc_auc_score

from asd_gait.config import (DEEP_GRIDS, N_JOINTS, J, SEEDS, DEEP_EPOCHS, DEEP_BATCH_SIZE,
                    EVALUATION_UNIT, EVALUATION_UNITS)
from asd_gait.cv_splits import outer_splits, checked_inner_splits
from asd_gait.metrics import (summarise_folds, pooled_metrics_with_ci, score_held_out,
                     record_fold, empty_oof)
from asd_gait.config import DECISION_THRESHOLD as DEEP_DECISION_THRESHOLD

torch = torch if _HAVE_TORCH else None


def _require_torch():
    if not _HAVE_TORCH:
        raise ImportError(
            "PyTorch is required for the exploratory LSTM/GRU/ST-GCN models "
            "(`pip install torch`). The classical models and statistical "
            "tests do not require it."
        )


# ---------------------------------------------------------------------
# Sequence models: LSTM / GRU
# ---------------------------------------------------------------------
class SequenceClassifier(nn.Module if _HAVE_TORCH else object):
    def __init__(self, cell: str, input_size: int, hidden_size: int):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn = rnn_cls(input_size=input_size, hidden_size=hidden_size,
                            num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


# ---------------------------------------------------------------------
# Graph model: a compact ST-GCN (spatial graph conv + temporal conv)
# ---------------------------------------------------------------------
def _build_adjacency() -> np.ndarray:
    """Symmetric-normalised skeleton adjacency (self-loops + bones),
    built from the Kinect v2 bone list implied by BILATERAL_JOINT_PAIRS
    and the trunk/limb chain."""
    bones = [
        ("SpineBase", "SpineMid"), ("SpineMid", "SpineShoulder"),
        ("SpineShoulder", "Neck"), ("Neck", "Head"),
        ("SpineShoulder", "ShoulderLeft"), ("ShoulderLeft", "ElbowLeft"),
        ("ElbowLeft", "WristLeft"), ("WristLeft", "HandLeft"),
        ("HandLeft", "HandTipLeft"), ("WristLeft", "ThumbLeft"),
        ("SpineShoulder", "ShoulderRight"), ("ShoulderRight", "ElbowRight"),
        ("ElbowRight", "WristRight"), ("WristRight", "HandRight"),
        ("HandRight", "HandTipRight"), ("WristRight", "ThumbRight"),
        ("SpineBase", "HipLeft"), ("HipLeft", "KneeLeft"),
        ("KneeLeft", "AnkleLeft"), ("AnkleLeft", "FootLeft"),
        ("SpineBase", "HipRight"), ("HipRight", "KneeRight"),
        ("KneeRight", "AnkleRight"), ("AnkleRight", "FootRight"),
    ]
    A = np.eye(N_JOINTS)
    for a, b in bones:
        A[J[a], J[b]] = 1
        A[J[b], J[a]] = 1
    deg = A.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    return D_inv_sqrt @ A @ D_inv_sqrt


ADJACENCY = _build_adjacency()


class STGCNBlock(nn.Module if _HAVE_TORCH else object):
    """One spatial graph conv (fixed skeleton adjacency) + temporal conv."""

    def __init__(self, in_channels: int, out_channels: int, adjacency: np.ndarray):
        super().__init__()
        self.register_buffer("A", torch.tensor(adjacency, dtype=torch.float32))
        self.spatial = nn.Linear(in_channels, out_channels)
        self.temporal = nn.Conv1d(out_channels, out_channels, kernel_size=9,
                                   padding=4)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, T, V, C_in)
        x = torch.einsum("vw,btwc->btvc", self.A, x)
        x = self.spatial(x)                      # (batch, T, V, C_out)
        b, t, v, c = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b * v, c, t)  # (b*v, C_out, T)
        x = self.relu(self.temporal(x))
        x = x.reshape(b, v, c, t).permute(0, 3, 1, 2)   # (b, T, V, C_out)
        return x


class STGCN(nn.Module if _HAVE_TORCH else object):
    def __init__(self, hidden_channels: int = 16):
        super().__init__()
        self.block1 = STGCNBlock(3, hidden_channels, ADJACENCY)
        self.block2 = STGCNBlock(hidden_channels, hidden_channels, ADJACENCY)
        self.head = nn.Linear(hidden_channels, 1)

    def forward(self, x):
        # x: (batch, T, V, 3)
        x = self.block1(x)
        x = self.block2(x)
        pooled = x.mean(dim=(1, 2))  # global average pool over time & joints
        return self.head(pooled).squeeze(-1)


# ---------------------------------------------------------------------
# Shared training / evaluation helpers
# ---------------------------------------------------------------------
def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _train_one(model, X_tr, y_tr, lr: float, epochs: int = DEEP_EPOCHS,
               batch_size: int = DEEP_BATCH_SIZE, seed: int = SEEDS["torch"],
               X_monitor=None, y_monitor=None) -> dict:
    """Trains in place for a fixed number of epochs. Returns the per-epoch
    mean training loss and, if a monitor set is given, the loss on it
    (monitoring only - it does not affect training)."""
    _seed_everything(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                       torch.tensor(y_tr, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    history = {"train_loss": [], "heldout_loss": []}
    for _ in range(epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        history["train_loss"].append(total / n)
        if X_monitor is not None:
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(X_monitor, dtype=torch.float32))
                history["heldout_loss"].append(float(loss_fn(
                    logits, torch.tensor(y_monitor, dtype=torch.float32))))
    return history


def _predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def _build_model(name: str, params: dict, seed: int):
    _seed_everything(seed)  # identical initial weights for a given fold
    if name in ("LSTM", "GRU"):
        return SequenceClassifier(name, input_size=N_JOINTS * 3,
                                  hidden_size=params["hidden_size"])
    if name == "ST-GCN":
        return STGCN(hidden_channels=params["hidden_channels"])
    raise ValueError(name)


def _model_input(name: str, S: np.ndarray) -> np.ndarray:
    """(N, 100, 25, 3) sequences -> the shape each architecture expects."""
    return S.reshape(S.shape[0], S.shape[1], -1) if name in ("LSTM", "GRU") else S


def nested_cv_deep(name: str, S: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   S_orig: np.ndarray | None = None, pid_orig: np.ndarray | None = None,
                   epochs: int = DEEP_EPOCHS, evaluation_unit: str = EVALUATION_UNIT) -> dict:
    """Same outer k=5 / inner k=4 participant-grouped protocol as
    classical_models.nested_cv_classical(). The grid is searched manually
    (GridSearchCV does not take PyTorch modules), averaging AUC-ROC over all
    four inner folds. S_orig/pid_orig: the original recordings' sequences,
    used only to score held-out children."""
    _require_torch()
    import itertools
    if evaluation_unit == "original" and S_orig is None:
        raise ValueError("evaluation_unit='original' needs S_orig/pid_orig.")
    grid = DEEP_GRIDS[name]
    param_combos = [dict(zip(grid.keys(), combo)) for combo in itertools.product(*grid.values())]

    X_all = _model_input(name, S)
    X_orig = _model_input(name, S_orig) if S_orig is not None else None
    res = {"folds": [], "oof": empty_oof(X_orig is not None), "loss_history": []}

    for fold_i, train_idx, test_idx in outer_splits(X_all, y, groups):
        seed = SEEDS["torch"] + fold_i
        X_tr, y_tr, g_tr = X_all[train_idx], y[train_idx], groups[train_idx]
        inner = checked_inner_splits(X_tr, y_tr, g_tr, fold_i)

        mean_auc = {}
        for ci, params in enumerate(param_combos):
            aucs = []
            for it, iv in inner:
                model = _build_model(name, params, seed)
                _train_one(model, X_tr[it], y_tr[it], lr=params["lr"], epochs=epochs, seed=seed)
                aucs.append(roc_auc_score(y_tr[iv], _predict_proba(model, X_tr[iv])))
            mean_auc[ci] = float(np.mean(aucs))
        best_ci = max(mean_auc, key=mean_auc.get)
        best_params = param_combos[best_ci]

        final_model = _build_model(name, best_params, seed)
        history = _train_one(final_model, X_tr, y_tr, lr=best_params["lr"], epochs=epochs,
                             seed=seed, X_monitor=X_all[test_idx], y_monitor=y[test_idx])
        res["loss_history"].append(history)
        scored = score_held_out(lambda Z: _predict_proba(final_model, Z),
                                X_all, groups, test_idx, y, X_orig, pid_orig)
        # these models are an exploratory comparison and are not eligible for
        # deployment, so they keep the fixed cut-off rather than tuning one per
        # fold the way classical_models.py does. The manifest records which
        # threshold each fold used, so the two families stay comparable on AUC
        # and distinguishable on the threshold-dependent metrics.
        record_fold(res, {"best_params": best_params, "inner_cv_auc": mean_auc[best_ci]},
                    scored, evaluation_unit, DEEP_DECISION_THRESHOLD)

    res["summary"] = summarise_folds(res["folds"])
    res["pooled"] = {}
    for unit, d in res["oof"].items():
        res["oof"][unit] = {k: np.asarray(v) for k, v in d.items()}
        d = res["oof"][unit]
        res["pooled"][unit] = pooled_metrics_with_ci(d["y"], d["score"], d["pid"],
                                                     d["threshold"])
    res["evaluation_unit"] = evaluation_unit
    return res


if __name__ == "__main__":
    if not _HAVE_TORCH:
        print("PyTorch not installed - skipping exploratory deep model smoke test.")
    else:
        from asd_gait.feature_cache import load_train_cache, load_stats_cache
        _, S, y_str, pid, source = load_train_cache()
        _, S_orig, _, pid_orig, _ = load_stats_cache()
        y = (y_str == "ASD").astype(int)
        print(f"data source: {source}")
        # quick smoke test (few epochs) - full runs are compute-heavy
        for name in ("LSTM", "GRU", "ST-GCN"):
            res = nested_cv_deep(name, S, y, pid, S_orig=S_orig, pid_orig=pid_orig, epochs=5)
            p = res["pooled"][EVALUATION_UNIT]
            print(name, {k: round(p[k]["value"], 3) for k in ("sensitivity", "specificity", "auc_roc")})
