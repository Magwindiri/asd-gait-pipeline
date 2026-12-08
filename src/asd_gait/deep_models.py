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
monitored only: it never influences training or model choice. Each
result also carries "spec" (deep_model_spec: architecture, input shape,
grid, optimiser, loss, epochs, batch size, seeding, threshold policy), and
each fold records every grid setting's inner-CV AUC, its seed and the
fitted model's parameter count; run_manifest.py writes all of it under
"exploratory_deep_models".

Device: config.DEEP_DEVICE / asd-gait-run --deep-device. "auto" trains
on an NVIDIA GPU when PyTorch can see one, otherwise on the CPU; "cuda"
insists on the GPU. Initial weights and batch order are generated on the
CPU on every device, so a GPU run differs from a CPU run only by
floating-point rounding.

Provenance: deterministic algorithms are enforced (strictly on the CPU;
deterministic cuDNN/cuBLAS on the GPU), and the result carries "runtime"
(deep_runtime: device, GPU name, torch/CUDA/cuDNN versions, thread count,
determinism flags). With weights_dir set, each outer
fold's fitted model is saved as <name>_fold<k>.pt, and its path and
SHA-256 are kept in that fold's record.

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
                    DEEP_DEVICE, EVALUATION_UNIT, EVALUATION_UNITS, OUTER_K, INNER_K)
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


DEVICES = ("auto", "cuda", "cpu")


def resolve_device(preference: str = DEEP_DEVICE) -> str:
    """"auto" -> "cuda" if PyTorch can see an NVIDIA GPU, else "cpu".
    "cuda" without a usable GPU is an error rather than a silent fall back
    to the CPU, so a run that was meant for the GPU never quietly isn't."""
    if preference not in DEVICES:
        raise ValueError(f"deep device must be one of {DEVICES}, got {preference!r}")
    if preference == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if preference == "cuda" and not torch.cuda.is_available():
        if torch.version.cuda is None:
            why = ("the CPU-only PyTorch build is installed - reinstall PyTorch from "
                   "https://pytorch.org/get-started/locally/ with a CUDA index URL")
        else:
            why = (f"PyTorch has CUDA {torch.version.cuda} support but found no NVIDIA GPU "
                   "or driver on this machine (CUDA needs an NVIDIA card; check with "
                   "nvidia-smi). Run on a machine with an NVIDIA GPU, or train on the CPU "
                   "with --deep-device cpu")
        raise RuntimeError(f"A GPU was requested but PyTorch cannot use one "
                           f"(torch {torch.__version__}): {why}.")
    return preference


def enable_determinism(device: str) -> None:
    """Makes reruns on the same device and software reproducible.

    CPU: PyTorch raises an error instead of using a non-deterministic
    kernel, so reruns are bit-identical.
    GPU: cuDNN is pinned to deterministic kernels with autotuning off, and
    cuBLAS gets the fixed workspace it needs to be deterministic. PyTorch
    warns (rather than stops) if an op has no deterministic GPU version.
    Different hardware, drivers or library builds can still differ in the
    last floating-point digits."""
    import os
    if device == "cuda":
        # must be set before the first cuBLAS call to take effect
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(True)


def deep_runtime(device: str = "cpu") -> dict:
    """The runtime facts that decide whether a deep result can be
    reproduced bit-for-bit, for the manifest."""
    import os
    import platform
    out = {
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "torch_num_threads": int(torch.get_num_threads()),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        "processor": platform.processor() or platform.machine(),
    }
    if device == "cuda":
        out.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "note": "seeded per fold on the GPU with deterministic cuDNN/cuBLAS: reruns on "
                    "the same GPU, driver and package versions should give the same scores. "
                    "Scores differ from a CPU run in the last few decimal places.",
        })
    else:
        out["note"] = ("seeded per fold on the CPU with deterministic algorithms: reruns on "
                       "the same machine and package versions give identical scores; other "
                       "hardware may differ in the last floating-point digits.")
    return out


def save_fold_weights(model, weights_dir, name: str, fold_i: int) -> dict:
    """Saves one outer fold's fitted model weights (state_dict) and returns
    their path and SHA-256 for that fold's record. The model is rebuilt
    with _build_model(name, best_params, seed) and the weights loaded
    with model.load_state_dict(torch.load(path)). Weights are always saved
    as CPU tensors, so a GPU run's files load on a machine without a GPU."""
    import hashlib
    from pathlib import Path
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    path = weights_dir / f"{name}_fold{fold_i}.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    return {"weights_path": path.as_posix(),
            "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _train_one(model, X_tr, y_tr, lr: float, epochs: int = DEEP_EPOCHS,
               batch_size: int = DEEP_BATCH_SIZE, seed: int = SEEDS["torch"],
               X_monitor=None, y_monitor=None, device: str = "cpu") -> dict:
    """Trains in place for a fixed number of epochs on `device` (the model
    must already be there). Returns the per-epoch mean training loss and,
    if a monitor set is given, the loss on it (monitoring only - it does
    not affect training)."""
    _seed_everything(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    # the whole training set fits in GPU memory (~700 x 100 x 75 floats), so
    # it is moved once; the shuffling generator stays on the CPU, which keeps
    # the batch order identical on every device
    X_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.arange(len(y_t))), batch_size=batch_size,
                    shuffle=True, generator=gen)
    if X_monitor is not None:
        X_m = torch.tensor(X_monitor, dtype=torch.float32, device=device)
        y_m = torch.tensor(y_monitor, dtype=torch.float32, device=device)
    history = {"train_loss": [], "heldout_loss": []}
    for _ in range(epochs):
        model.train()
        total, n = 0.0, 0
        for (idx,) in dl:
            idx = idx.to(device)
            xb, yb = X_t[idx], y_t[idx]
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
                history["heldout_loss"].append(float(loss_fn(model(X_m), y_m)))
    return history


def _predict_proba(model, X, device: str = "cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32, device=device))
        return torch.sigmoid(logits).cpu().numpy()


def _build_model(name: str, params: dict, seed: int, device: str = "cpu"):
    _seed_everything(seed)  # identical initial weights for a given fold
    # weights are initialised on the CPU and then moved, so a fold starts
    # from the same weights on every device
    if name in ("LSTM", "GRU"):
        model = SequenceClassifier(name, input_size=N_JOINTS * 3,
                                   hidden_size=params["hidden_size"])
    elif name == "ST-GCN":
        model = STGCN(hidden_channels=params["hidden_channels"])
    else:
        raise ValueError(name)
    return model.to(device)


def _model_input(name: str, S: np.ndarray) -> np.ndarray:
    """(N, 100, 25, 3) sequences -> the shape each architecture expects."""
    return S.reshape(S.shape[0], S.shape[1], -1) if name in ("LSTM", "GRU") else S


_ARCHITECTURES = {
    "LSTM": "1-layer LSTM over the 100 frames (75 inputs per frame = 25 joints x 3); "
            "last hidden state -> linear -> 1 logit",
    "GRU": "1-layer GRU over the 100 frames (75 inputs per frame = 25 joints x 3); "
           "last hidden state -> linear -> 1 logit",
    "ST-GCN": "2 blocks of [spatial graph conv on the fixed Kinect v2 skeleton adjacency "
              "(self-loops + 24 bones, symmetric-normalised) + temporal conv (kernel 9) + "
              "ReLU]; global average pool over frames and joints -> linear -> 1 logit",
}


def deep_model_spec(name: str, epochs: int = DEEP_EPOCHS) -> dict:
    """How a deep model was built, trained and evaluated, for the manifest:
    enough to reproduce the run without reading this module."""
    return {
        "family": "sequence" if name in ("LSTM", "GRU") else "graph",
        "architecture": _ARCHITECTURES[name],
        "input": "normalised skeletal sequence (100 frames, 25 joints, 3 coordinates); "
                 "the Step 3.6.1 feature vector is not used",
        "input_shape": [100, N_JOINTS * 3] if name in ("LSTM", "GRU") else [100, N_JOINTS, 3],
        "hyperparameter_grid": DEEP_GRIDS[name],
        "tuning": "manual grid search, mean AUC-ROC over the 4 participant-grouped inner folds",
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "epochs": epochs,
        "batch_size": DEEP_BATCH_SIZE,
        "early_stopping": False,
        "seed": f"SEEDS['torch'] + outer fold index (base {SEEDS['torch']})",
        "decision_threshold": {"policy": "fixed", "value": float(DEEP_DECISION_THRESHOLD)},
        "heldout_loss": "held-out children's augmented recordings; monitoring only",
        "eligible_for_deployment": False,
    }


def _n_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _clock(seconds: float) -> str:
    """Formats seconds as m:ss, or h:mm:ss for an hour or more."""
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class _Progress:
    """Progress lines for nested_cv_deep: a start line, one line per grid
    setting and one per finished fold, with elapsed time and an estimate of
    the time left for this model. Whole lines (no carriage-return
    overwriting), so it reads the same in Git Bash, a plain console or a
    log file. Silent unless enabled."""

    def __init__(self, name: str, enabled: bool, n_folds: int, n_combos: int,
                 n_inner: int, epochs: int, device: str):
        import time
        self.time = time.perf_counter
        self.name, self.enabled, self.n_folds, self.n_combos = name, enabled, n_folds, n_combos
        self.t0 = self.fold_t0 = self.time()
        self._say(f"{name}: {n_folds} outer folds x ({n_combos} grid settings x {n_inner} "
                  f"inner fits + 1 final fit), {epochs} epochs each, on {device}")

    def _say(self, text: str) -> None:
        if self.enabled:
            print(f"  {text}", flush=True)

    def fold_start(self) -> None:
        self.fold_t0 = self.time()

    def grid_done(self, fold_i: int, ci: int, params: dict, mean_auc: float) -> None:
        self._say(f"{self.name} fold {fold_i + 1}/{self.n_folds}  grid {ci + 1}/{self.n_combos} "
                  f"{params}  inner AUC {mean_auc:.3f}  [{_clock(self.time() - self.t0)}]")

    def fold_done(self, fold_i: int, best_params: dict, heldout_auc: float) -> None:
        now = self.time()
        done = fold_i + 1
        left = (now - self.t0) / done * (self.n_folds - done)
        eta = f", ~{_clock(left)} left" if done < self.n_folds else ""
        self._say(f"{self.name} fold {done}/{self.n_folds} done: best {best_params}, held-out "
                  f"AUC {heldout_auc:.3f}  [fold {_clock(now - self.fold_t0)}, "
                  f"total {_clock(now - self.t0)}{eta}]")

    def finished(self) -> None:
        self._say(f"{self.name} finished in {_clock(self.time() - self.t0)}")


def nested_cv_deep(name: str, S: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   S_orig: np.ndarray | None = None, pid_orig: np.ndarray | None = None,
                   epochs: int = DEEP_EPOCHS, evaluation_unit: str = EVALUATION_UNIT,
                   weights_dir=None, device: str = DEEP_DEVICE,
                   verbose: bool = False) -> dict:
    """Same outer k=5 / inner k=4 participant-grouped protocol as
    classical_models.nested_cv_classical(). The grid is searched manually
    (GridSearchCV does not take PyTorch modules), averaging AUC-ROC over all
    four inner folds. S_orig/pid_orig: the original recordings' sequences,
    used only to score held-out children.

    weights_dir: if given, each outer fold's fitted model is saved there as
    <name>_fold<k>.pt, and its path and SHA-256 go into that fold's record.
    device: "auto" (GPU if available), "cuda" or "cpu" - see resolve_device.
    verbose: print progress lines (per grid setting and per fold, with
    elapsed time and time left); run_all.py turns this on."""
    _require_torch()
    import itertools
    device = resolve_device(device)
    enable_determinism(device)
    if evaluation_unit == "original" and S_orig is None:
        raise ValueError("evaluation_unit='original' needs S_orig/pid_orig.")
    grid = DEEP_GRIDS[name]
    param_combos = [dict(zip(grid.keys(), combo)) for combo in itertools.product(*grid.values())]

    X_all = _model_input(name, S)
    X_orig = _model_input(name, S_orig) if S_orig is not None else None
    res = {"folds": [], "oof": empty_oof(X_orig is not None), "loss_history": [],
           "spec": deep_model_spec(name, epochs), "runtime": deep_runtime(device)}
    progress = _Progress(name, verbose, OUTER_K, len(param_combos), INNER_K, epochs, device)

    for fold_i, train_idx, test_idx in outer_splits(X_all, y, groups):
        progress.fold_start()
        seed = SEEDS["torch"] + fold_i
        X_tr, y_tr, g_tr = X_all[train_idx], y[train_idx], groups[train_idx]
        inner = checked_inner_splits(X_tr, y_tr, g_tr, fold_i)

        mean_auc = {}
        for ci, params in enumerate(param_combos):
            aucs = []
            for it, iv in inner:
                model = _build_model(name, params, seed, device)
                _train_one(model, X_tr[it], y_tr[it], lr=params["lr"], epochs=epochs, seed=seed,
                           device=device)
                aucs.append(roc_auc_score(y_tr[iv], _predict_proba(model, X_tr[iv], device)))
            mean_auc[ci] = float(np.mean(aucs))
            progress.grid_done(fold_i, ci, params, mean_auc[ci])
        best_ci = max(mean_auc, key=mean_auc.get)
        best_params = param_combos[best_ci]

        final_model = _build_model(name, best_params, seed, device)
        history = _train_one(final_model, X_tr, y_tr, lr=best_params["lr"], epochs=epochs,
                             seed=seed, X_monitor=X_all[test_idx], y_monitor=y[test_idx],
                             device=device)
        res["loss_history"].append(history)
        scored = score_held_out(lambda Z: _predict_proba(final_model, Z, device),
                                X_all, groups, test_idx, y, X_orig, pid_orig)
        # these models are an exploratory comparison and are not eligible for
        # deployment, so they keep the fixed cut-off rather than tuning one per
        # fold the way classical_models.py does. The manifest records which
        # threshold each fold used, so the two families stay comparable on AUC
        # and distinguishable on the threshold-dependent metrics.
        fold_record = {"best_params": best_params, "inner_cv_auc": mean_auc[best_ci],
                       "inner_cv_auc_by_params": [
                           {"params": p, "mean_auc": mean_auc[ci]}
                           for ci, p in enumerate(param_combos)],
                       "seed": seed, "epochs": epochs,
                       "n_parameters": _n_parameters(final_model),
                       "n_train_recordings": int(len(train_idx)),
                       "n_heldout_children": int(len(np.unique(groups[test_idx])))}
        if weights_dir is not None:
            fold_record.update(save_fold_weights(final_model, weights_dir, name, fold_i))
        record_fold(res, fold_record, scored, evaluation_unit, DEEP_DECISION_THRESHOLD)
        progress.fold_done(fold_i, best_params, res["folds"][-1]["auc_roc"])

    progress.finished()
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
