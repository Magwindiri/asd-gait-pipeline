"""Orchestrates the full pipeline and prints the two mandated, INDEPENDENT
reports without ever collapsing them into one verdict:

  SECTION 3.6.5 - statistical group-difference test (H0 vs H1), on the
  100 unique, non-augmented participants only.

  SECTION 3.6.6 - classifier performance from nested, participant-grouped
  CV. Models train on augmented recordings only and are scored on the
  held-out children (by default on each child's original recording).

Choose the data explicitly:

  asd-gait-run --source synthetic
  asd-gait-run --source real --stats-metadata data/nonaug/metadata.csv \\
                             --train-metadata data/aug/metadata.csv
  asd-gait-run --source real --nonaug-root data/nonaug --aug-root data/aug
  asd-gait-run --source real     (uses src/asd_gait/data/real/, written by
                                  python -m asd_gait.convert_xlsx_dataset)

Other flags:
  --use-cache   reuse cache_stats.npz / cache_train.npz instead of
                re-extracting features; refused if the cache came from a
                different data source than --source.
  --deep        also run the exploratory LSTM / GRU / ST-GCN comparison
                (needs PyTorch; slow). Each outer fold's fitted weights are
                saved to deep_models/<model>_fold<k>.pt.
  --deep-device auto | cuda | cpu   where --deep trains (default
                config.DEEP_DEVICE = cpu). cuda without an NVIDIA GPU skips
                the deep models and says why in the manifest.

Every run writes run_manifest.json and deployment_model.joblib (+ .meta.json).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

from asd_gait.config import (THRESHOLDS, EVALUATION_UNIT, THRESHOLD_BASIS, DECISION_THRESHOLD,
                             THRESHOLD_SELECTION, DEEP_DEVICE)
from asd_gait.feature_cache import (build_feature_caches, save_caches, load_stats_cache,
                           load_train_cache, caches_exist, load_input_files,
                           load_build_info, feature_provenance)
from asd_gait.real_data_loader import input_file_listing
from asd_gait.stats_tests import run_group_difference_tests, summarise
from asd_gait.classical_models import (nested_cv_classical, fit_final_model, check_thresholds,
                              encode_labels, display_name, xgboost_status, MODEL_NAMES, SELECTED,
                              silence_svc_probability_warning)
from asd_gait.diagnostics import augmentation_report, format_report
from asd_gait.run_manifest import write_manifest, save_deployment_artifact, code_version

RULE = "=" * 78

# used by --source real when no data paths are given (written by convert_xlsx_dataset.py)
DEFAULT_REAL_ROOT = Path(__file__).resolve().parent / "data" / "real"
DEFAULT_STATS_METADATA = DEFAULT_REAL_ROOT / "nonaug" / "metadata.csv"
DEFAULT_TRAIN_METADATA = DEFAULT_REAL_ROOT / "aug" / "metadata.csv"

# --deep: each outer fold's fitted LSTM / GRU / ST-GCN weights, relative to the
# current folder (overwritten by the next --deep run, like run_manifest.json)
DEEP_WEIGHTS_DIR = Path("deep_models")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the full ASD gait pipeline.")
    p.add_argument("--source", choices=("synthetic", "real"), required=True,
                   help="which data to run on (required, so a run is never ambiguous)")
    p.add_argument("--stats-metadata", help="real data: metadata CSV of the 100 original recordings")
    p.add_argument("--train-metadata", help="real data: metadata CSV of the 700 augmented recordings")
    p.add_argument("--nonaug-root", help="real data, alternative: folder of <id>_<ASD|TD>.csv")
    p.add_argument("--aug-root", help="real data, alternative: folder of <id>_<ASD|TD>_v<n>.csv")
    p.add_argument("--use-cache", action="store_true")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--deep-device", choices=("auto", "cuda", "cpu"), default=DEEP_DEVICE,
                   help="where --deep trains: auto = GPU if PyTorch sees one, else CPU "
                        f"(default from config.DEEP_DEVICE: {DEEP_DEVICE})")
    args = p.parse_args(argv)
    if args.source == "real":
        csv_mode = bool(args.stats_metadata and args.train_metadata)
        dir_mode = bool(args.nonaug_root and args.aug_root)
        if not (csv_mode or dir_mode):
            # fall back to the output of convert_xlsx_dataset.py
            if DEFAULT_STATS_METADATA.exists() and DEFAULT_TRAIN_METADATA.exists():
                args.stats_metadata = str(DEFAULT_STATS_METADATA)
                args.train_metadata = str(DEFAULT_TRAIN_METADATA)
            elif not args.use_cache:
                p.error("--source real needs --stats-metadata and --train-metadata, "
                        "or --nonaug-root and --aug-root (or --use-cache with a real-data cache). "
                        f"No default dataset found at {DEFAULT_STATS_METADATA.parent.parent}; create it with: "
                        'python -m asd_gait.convert_xlsx_dataset --dataset-root "<path to Dataset>"')
    return args


def describe_source(args) -> str:
    if args.source == "synthetic":
        return "synthetic"
    if args.stats_metadata:
        return f"real: {args.stats_metadata} + {args.train_metadata}"
    return f"real: {args.nonaug_root} + {args.aug_root}"


def load_records(args):
    if args.source == "synthetic":
        from asd_gait.data_simulation import build_dataset
        return build_dataset()
    if args.stats_metadata:
        from asd_gait.real_data_loader import build_dataset_from_files
        return build_dataset_from_files(args.stats_metadata, args.train_metadata)
    from asd_gait.real_data_loader import build_dataset_from_folder_convention
    return build_dataset_from_folder_convention(args.nonaug_root, args.aug_root)


def get_features(args):
    if args.use_cache and caches_exist():
        X_s, S_s, y_s, pid_s, src_s = load_stats_cache()
        X_t, S_t, y_t, pid_t, src_t = load_train_cache()
        if src_s != src_t:
            sys.exit(f"Cache files disagree about their data source ({src_s!r} vs {src_t!r}); rebuild them.")
        if src_s.split(":")[0] != args.source:
            sys.exit(f"--source {args.source} was requested but the cache holds {src_s!r} data. "
                     f"Run without --use-cache to rebuild it.")
        print(f"Loaded cached features (data source: {src_s}).")
        stats, train = (X_s, S_s, y_s, pid_s), (X_t, S_t, y_t, pid_t)
        info = load_build_info()
        if info and info.get("code_version", {}).get("git_commit") != code_version().get("git_commit"):
            print(f"Note: the cache was built by commit {info['code_version'].get('git_commit')}, "
                  "not the current one; run_manifest.json records both.")
        return (stats, train, src_s, load_input_files(),
                feature_provenance(stats, train, from_cache=True, info=info))

    source = describe_source(args)
    stats_records, train_records = load_records(args)
    print(f"Running Step 3.6.1 feature extraction ({len(stats_records)} original + "
          f"{len(train_records)} augmented recordings)...")
    # which file each recording came from, logged at the point of loading
    # (None for synthetic data, which is generated in memory)
    input_files = input_file_listing(stats_records, train_records)
    stats, train = build_feature_caches(stats_records, train_records)
    info = save_caches(stats, train, data_source=source, input_files=input_files)
    print("Wrote cache_stats.npz / cache_train.npz (reuse with --use-cache).")
    return (stats, train, source, input_files,
            feature_provenance(stats, train, from_cache=False, info=info))


def print_banner(source: str) -> None:
    print(RULE)
    if source == "synthetic":
        print("DATA SOURCE: SYNTHETIC - demonstration only; nothing below is a finding.")
    else:
        print(f"DATA SOURCE: {source}")
    print(RULE)


def print_section_365(X_stats, y_stats):
    print("\n" + RULE)
    print("SECTION 3.6.5 - STATISTICAL TEST OF GROUP DIFFERENCES (H0 vs H1)")
    print("Original recordings only (one per child); Shapiro-Wilk -> Welch t / Mann-Whitney U")
    print("-> Benjamini-Hochberg FDR (q=0.05); effect size with bootstrap 95% CI (2000 resamples).")
    print(RULE)
    results = run_group_difference_tests(X_stats, y_stats)
    print(summarise(results))
    return results


def _fmt(m: dict) -> str:
    return f"{m['value']:.3f} [{m['ci95_low']:.3f}, {m['ci95_high']:.3f}]"


def print_section_366(X_train, y_train_str, pid_train, X_orig, pid_orig):
    print("\n" + RULE)
    print("SECTION 3.6.6 - CLASSIFIER PERFORMANCE (independent of Section 3.6.5)")
    print(f"Train: augmented recordings of training children. Score: held-out children, "
          f"unit = '{EVALUATION_UNIT}'.")
    print("Nested participant-grouped CV, outer k=5 / inner k=4; metrics pooled over all "
          "held-out children with a participant bootstrap 95% CI.")
    print(RULE)
    y_train = encode_labels(y_train_str)
    results = nested_cv_classical(X_train, y_train, pid_train, X_orig=X_orig, pid_orig=pid_orig)

    for name in list(MODEL_NAMES) + [SELECTED]:
        res = results[name]
        p = res["pooled"][EVALUATION_UNIT]
        label = display_name(name) if name != SELECTED else (
            f"{SELECTED} (algorithm chosen inside each outer fold: "
            f"{[f['chosen_model'] for f in res['folds']]})")
        print(f"\n{label}   n = {p['n_participants']} children")
        for metric in ("accuracy", "sensitivity", "specificity", "precision", "f1", "auc_roc"):
            print(f"  {metric:12s}: {_fmt(p[metric])}")

    sel = results[SELECTED]["pooled"]
    print(f"\nSame {SELECTED} pipeline, other evaluation units (for comparison):")
    for unit, p in sel.items():
        print(f"  {unit:13s} n_rows={p['n_rows']:4d}  sens {_fmt(p['sensitivity'])}  "
              f"spec {_fmt(p['specificity'])}  AUC {_fmt(p['auc_roc'])}")

    thresh = check_thresholds(sel[EVALUATION_UNIT])
    per_fold = [round(f["decision_threshold"], 3) for f in results[SELECTED]["folds"]]
    print(f"\nDecision threshold: {THRESHOLD_SELECTION}"
          + (f" (fixed at {DECISION_THRESHOLD})" if THRESHOLD_SELECTION == "fixed"
             else f"; chosen per outer fold from training children only: {per_fold}"))
    print(f"Threshold check ({SELECTED}, pooled, basis = {THRESHOLD_BASIS}; "
          f"targets {THRESHOLDS}):")
    for k, v in thresh.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print("Logistic Regression (interpretable baseline): AUC-ROC "
          f"{_fmt(results['LogisticRegression']['pooled'][EVALUATION_UNIT]['auc_roc'])}")

    final = fit_final_model(X_train, y_train, pid_train, X_orig=X_orig, pid_orig=pid_orig)
    print(f"\nFinal model: {display_name(final['name'])} with {final['best_params']}, chosen by "
          "the same inner-CV rule on all children and refitted on all augmented recordings; "
          f"decision threshold P(ASD) >= {final['decision_threshold']:.3f} "
          f"({final['threshold_selection']}). "
          f"Its expected performance is the {SELECTED} estimate above; the refitted model "
          "itself is not separately evaluated.")
    return results, final, thresh


def main(argv=None):
    args = parse_args(argv)
    note = silence_svc_probability_warning()
    stats, train, source, input_files, features = get_features(args)
    X_stats, S_stats, y_stats, pid_stats = stats
    X_train, S_train, y_train_str, pid_train = train

    print_banner(source)
    print(f"\nNote: {note}")
    aug = augmentation_report(X_train, pid_train, X_stats, pid_stats)
    print("\nAugmentation diagnostics:\n" + format_report(aug))

    stats_results = print_section_365(X_stats, y_stats)
    clf_results, final, thresh = print_section_366(X_train, y_train_str, pid_train,
                                                   X_stats, pid_stats)

    deep_results, deep_error = None, None
    if args.deep:
        from asd_gait.deep_models import nested_cv_deep, resolve_device, _HAVE_TORCH
        print("\n" + RULE)
        print("EXPLORATORY COMPARISON ONLY - LSTM / GRU / ST-GCN (not eligible for deployment)")
        print(RULE)
        # the classical results are complete by now: if the deep models cannot
        # run, record why in the manifest instead of crashing before it is written
        device = None
        if not _HAVE_TORCH:
            deep_error = 'PyTorch is not installed (pip install -e ".[deep]")'
        else:
            try:
                device = resolve_device(args.deep_device)
            except RuntimeError as exc:  # --deep-device cuda, but no usable GPU
                deep_error = str(exc)
        if deep_error:
            print(f"\nSkipped: {deep_error}")
        if device is not None:
            if device == "cuda":
                import torch
                print(f"\nTraining on the GPU: {torch.cuda.get_device_name(0)}")
            else:
                print("\nTraining on the CPU"
                      + (" (no GPU visible to PyTorch)" if args.deep_device == "auto" else ""))
            y_train = encode_labels(y_train_str)
            deep_results = {}
            for name in ("LSTM", "GRU", "ST-GCN"):
                res = nested_cv_deep(name, S_train, y_train, pid_train,
                                     S_orig=S_stats, pid_orig=pid_stats,
                                     weights_dir=DEEP_WEIGHTS_DIR, device=device,
                                     verbose=True)
                deep_results[name] = res
                p = res["pooled"][EVALUATION_UNIT]
                print(f"\n{name}   n = {p['n_participants']} children")
                for metric in ("sensitivity", "specificity", "auc_roc"):
                    print(f"  {metric:12s}: {_fmt(p[metric])}")

    write_manifest(data_source=source, stats_results=stats_results, clf_results=clf_results,
                   final_model=final, thresh=thresh, xgboost_status=xgboost_status(),
                   augmentation=aug, deep_results=deep_results, deep_error=deep_error,
                   input_files=input_files, features=features)
    model_meta = save_deployment_artifact(final, thresh, data_source=source)
    print("\nWrote run_manifest.json, deployment_model.joblib and deployment_model.meta.json.")
    if deep_results:
        print(f"Wrote the deep models' per-fold weights to {DEEP_WEIGHTS_DIR}/.")
    if not model_meta["deployable"]:
        print("WARNING: the threshold check FAILED ("
              + ", ".join(model_meta["rejected_because"])
              + "). The saved bundle is marked deployable=false and predict.py will refuse "
                "it; --allow-rejected-model loads it for inspection only.")
    print("Done. Section 3.6.5 and Section 3.6.6 are reported independently - neither is "
          "combined into a single verdict.")


if __name__ == "__main__":
    main()
