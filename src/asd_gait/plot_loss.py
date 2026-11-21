"""Plot per-fold training curves stored in run_manifest.json.

    python -m asd_gait.plot_loss                       # XGBoost -> loss_XGBoost.png
    python -m asd_gait.plot_loss --model LSTM          # a deep model (run with --deep)
    python -m asd_gait.plot_loss --show                # also open a window

One colour per outer fold: dashed = training loss, solid = held-out loss.
XGBoost's x-axis is the boosting round, the deep models' the epoch. The
held-out curve is on the held-out children's augmented recordings and is
monitoring only - it played no part in training or model choice.

Needs matplotlib (pip install -e ".[plot]"); nothing else in the pipeline does.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from asd_gait.run_manifest import DEFAULT_MANIFEST_PATH

CLASSICAL_SECTION = "section_3_6_6_classical_models"
DEEP_SECTION = "exploratory_deep_models"


def load_loss_history(manifest: dict, model: str) -> tuple[list[dict], str]:
    """Returns (per-fold histories, x-axis label) for `model`, or raises
    KeyError naming the models that do have a history."""
    classical = manifest.get(CLASSICAL_SECTION) or {}
    deep = (manifest.get(DEEP_SECTION) or {}).get("models") or {}
    if classical.get(model, {}).get("loss_history"):
        return classical[model]["loss_history"], "boosting round"
    if deep.get(model, {}).get("loss_history"):
        return deep[model]["loss_history"], "epoch"
    available = [n for n, r in {**classical, **deep}.items() if r.get("loss_history")]
    raise KeyError(f"No loss_history for {model!r} in the manifest. Models that have one: "
                   f"{available or 'none - re-run asd-gait-run to record them'}.")


def import_pyplot(show: bool, parser: argparse.ArgumentParser):
    """matplotlib.pyplot, on the file-only Agg backend unless a window is
    wanted; exits through `parser` with install advice if it is missing."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")  # no window needed just to save a file
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error('matplotlib is not installed: pip install -e ".[plot]"')
    return plt


def plot_loss_history(histories: list[dict], model: str, xlabel: str, ax=None):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    for i, h in enumerate(histories, 1):
        x = range(1, len(h["train_loss"]) + 1)
        ax.plot(x, h["train_loss"], "--", color=f"C{i - 1}", label=f"fold {i} train")
        ax.plot(x, h["heldout_loss"], "-", color=f"C{i - 1}", label=f"fold {i} held-out")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("log loss")
    ax.set_title(f"{model}: training vs held-out loss per outer fold")
    ax.legend(ncol=2, fontsize="small")
    return ax


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    p.add_argument("--model", default="XGBoost")
    p.add_argument("--out", help="PNG path (default: loss_<model>.png)")
    p.add_argument("--show", action="store_true", help="also open an interactive window")
    args = p.parse_args(argv)

    plt = import_pyplot(args.show, p)
    manifest = json.loads(Path(args.manifest).read_text())
    try:
        histories, xlabel = load_loss_history(manifest, args.model)
    except KeyError as e:
        p.error(e.args[0])

    ax = plot_loss_history(histories, args.model, xlabel)
    out = Path(args.out or f"loss_{args.model}.png")
    ax.figure.tight_layout()
    ax.figure.savefig(out, dpi=150)
    print(f"Wrote {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
