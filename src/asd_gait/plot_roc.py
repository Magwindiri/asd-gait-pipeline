"""ROC curves for every model in run_manifest.json, on one figure.

    python -m asd_gait.plot_roc                 # -> roc_curves.png
    python -m asd_gait.plot_roc --show          # also open a window

Each curve is drawn from the model's pooled out-of-fold predictions in the
evaluation unit (by default one prediction per held-out child, from that
child's original recording) - the same predictions behind the pooled
AUC-ROC in Section 3.6.6, so the AUC in the legend is the reported one,
with its participant-bootstrap 95% CI.

  * the four classical models: thin lines;
  * SelectedByInnerCV (the row the deployment check is applied to): thick
    black. Its scores come from whichever model each outer fold chose, so
    its curve is not any single model's;
  * the deep models, if the run used --deep: dashed.

The marker on each curve is the model's actual operating point - its
pooled sensitivity against 1 - specificity at the thresholds the folds
chose - so the gap between the curve and the dot shows how much the
threshold, rather than the ranking, is costing.

Needs matplotlib (pip install -e ".[plot]"). Manifests written before
oof_predictions were recorded cannot be plotted; re-run asd-gait-run.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

from asd_gait.run_manifest import DEFAULT_MANIFEST_PATH
from asd_gait.plot_loss import CLASSICAL_SECTION, DEEP_SECTION, import_pyplot

SELECTED = "SelectedByInnerCV"


def roc_inputs(manifest: dict) -> list[dict]:
    """One entry per model that has oof_predictions: name, family
    ("classical", "selected" or "deep"), fpr/tpr, AUC (recomputed, and the
    manifest's pooled value with its CI) and the operating point."""
    sections = [("classical", manifest.get(CLASSICAL_SECTION) or {}),
                ("deep", (manifest.get(DEEP_SECTION) or {}).get("models") or {})]
    out = []
    for family, models in sections:
        for name, block in models.items():
            oof = block.get("oof_predictions")
            if not oof:
                continue
            y, score = np.asarray(oof["y"]), np.asarray(oof["score"], dtype=float)
            if len(np.unique(y)) < 2:
                continue  # no ROC without both classes
            fpr, tpr, _ = roc_curve(y, score)
            pooled = block["pooled"][oof["unit"]]
            out.append({
                "name": name,
                "family": "selected" if name == SELECTED else family,
                "unit": oof["unit"],
                "fpr": fpr, "tpr": tpr,
                "auc": float(roc_auc_score(y, score)),
                "auc_reported": pooled["auc_roc"],
                "operating_point": (1.0 - pooled["specificity"]["value"],
                                    pooled["sensitivity"]["value"]),
            })
    return out


def plot_roc_curves(curves: list[dict], ax=None):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=1, label="chance (AUC 0.50)")
    colour = iter(f"C{i}" for i in range(10))
    # SelectedByInnerCV last, so it sits on top
    for c in sorted(curves, key=lambda c: c["family"] == "selected"):
        auc = c["auc_reported"]
        label = (f"{c['name']}  AUC {auc['value']:.2f} "
                 f"[{auc['ci95_low']:.2f}, {auc['ci95_high']:.2f}]")
        if c["family"] == "selected":
            style = {"color": "black", "lw": 2.5, "ls": "-"}
        else:
            style = {"color": next(colour), "lw": 1.3, "ls": "--" if c["family"] == "deep" else "-"}
        ax.step(c["fpr"], c["tpr"], where="post", label=label, **style)
        ax.plot(*c["operating_point"], "o", color=style["color"], ms=7 if c["family"] == "selected" else 5)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("1 - specificity (TD children called ASD)")
    ax.set_ylabel("sensitivity (ASD children called ASD)")
    unit = curves[0]["unit"] if curves else "?"
    ax.set_title(f"ROC, pooled held-out predictions (unit = {unit})\n"
                 "dots = operating point at the chosen thresholds")
    ax.legend(loc="lower right", fontsize="small")
    return ax


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    p.add_argument("--out", default="roc_curves.png", help="PNG path (default: roc_curves.png)")
    p.add_argument("--show", action="store_true", help="also open an interactive window")
    args = p.parse_args(argv)

    plt = import_pyplot(args.show, p)
    curves = roc_inputs(json.loads(Path(args.manifest).read_text()))
    if not curves:
        p.error(f"{args.manifest} has no oof_predictions - it was written before they were "
                "recorded. Re-run asd-gait-run, then plot again.")
    for c in curves:
        # the curve must be the one the reported AUC came from
        if abs(c["auc"] - c["auc_reported"]["value"]) > 1e-6:
            p.error(f"{c['name']}: AUC from oof_predictions ({c['auc']:.4f}) does not match the "
                    f"pooled AUC in the manifest ({c['auc_reported']['value']:.4f}).")

    ax = plot_roc_curves(curves)
    ax.figure.tight_layout()
    ax.figure.savefig(args.out, dpi=150)
    print(f"Wrote {args.out} ({len(curves)} models)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
