# asd-gait-pipeline

Classifies autistic (ASD) and typically developing (TD) children from 3D skeletal gait recordings captured with a Kinect v2 (25 joints, 30 fps).

The pipeline produces two separate results. They are never combined into a single verdict:

- **Section 3.6.5: statistical group differences.** Each gait feature is tested for an ASD vs TD difference using the 100 original recordings (50 ASD, 50 TD).
- **Section 3.6.6: classifier performance.** Four classical models are evaluated with nested cross-validation grouped by participant. They train on the augmented recordings and are scored on each held-out child's original recording.

> **Screening only.** A positive prediction is a prompt for clinical assessment, not a diagnosis. Never use a model trained on synthetic data on real children.

## Running the project step by step

Run every command from the project root in Git Bash (Windows) or a terminal (macOS/Linux). The cache files and outputs are written to the current folder.

### Step 1: Create the virtual environment

You need Python 3.10 or newer.

```bash
cd /c/projects/asd-gait-pipeline
python -m venv venv
```

### Step 2: Activate it

Do this in every new terminal before running anything else:

```bash
source venv/Scripts/activate      # Windows (Git Bash)
source venv/bin/activate          # macOS/Linux
```

If you skip this, `asd-gait-run` is not found and `python -m asd_gait...` fails with `No module named 'asd_gait'`.

### Step 3: Install the package

```bash
pip install -e ".[boost,excel,dev,plot,fast]"     # classical models, dataset conversion, tests, plots
pip install -e ".[deep]"                          # optional: LSTM, GRU and ST-GCN (--deep)
```

The extras are listed in [Optional extras](#optional-extras).

### Step 4: Check the installation

```bash
pytest                                # full test suite, about 4 minutes
asd-gait-run --source synthetic       # whole pipeline on synthetic data; no dataset needed
```

Both should finish without errors. The synthetic run overwrites the output files; Step 7 replaces them with real results.

### Step 5: Convert the dataset (once)

The raw dataset is `Dataset.zip` in the project root (`asd-gait-pipeline/Dataset.zip`, about 930 MB). It unzips to a `Dataset/` folder:

```
Dataset/
  Typical/<id>/...            TD children's .xlsx recordings
  Autism/...                  ASD children's .xlsx recordings
  Final dataset.xlsx
```

`Dataset.zip` is stored with [Git LFS](https://git-lfs.com/). In a fresh clone without Git LFS it is only a small pointer file, so download the real file first:

```bash
git lfs install
git lfs pull --include="Dataset.zip"
```

The converted CSVs are already in the repository under `src/asd_gait/data/real/`, so you can skip this step and go to Step 6. Run it only to rebuild the CSVs from the raw data:

```bash
unzip -q Dataset.zip                                              # creates ./Dataset
python -m asd_gait.convert_xlsx_dataset --dataset-root Dataset
```

If the dataset is stored somewhere else, point `--dataset-root` at the folder that contains `Typical/` and `Autism/`, for example `--dataset-root "D:/path/to/Dataset"`.

The conversion writes the CSVs to `src/asd_gait/data/real/`:

```
nonaug/<pid>.csv, nonaug/metadata.csv     100 original recordings
aug/<pid>_v<k>.csv, aug/metadata.csv      700 augmented recordings (7 per child)
```

### Step 6: Commit your code

The manifest records the git commit that produced each run. Commit first so a run you report has `"dirty": false`:

```bash
git status
git add <changed source files> && git commit
```

### Step 7: Run the pipeline on the real data

Choose one:

```bash
asd-gait-run --source real                      # statistics + classical models
asd-gait-run --source real --deep               # also the exploratory LSTM, GRU and ST-GCN
asd-gait-run --source real --use-cache --deep   # reuse the extracted features from an earlier run
```

- The first real run extracts features and writes `cache_stats.npz` and `cache_train.npz`. Later runs can reuse them with `--use-cache`.
- To force a fresh feature extraction, delete the caches first: `rm -f cache_stats.npz cache_train.npz`.
- `--deep` on the CPU adds about two hours on this project's machine: LSTM about 6 minutes, GRU about 40 minutes and ST-GCN about 65 minutes. Progress lines with an estimated finish time are printed for each fold.
- To stop a run, press `Ctrl+C`. Nothing is written to `run_manifest.json` until the run finishes.

### Step 8: Check and save the results

```bash
python -c "import json; m=json.load(open('run_manifest.json')); print(m['command']); print(m['code_version']['dirty']); print(m['exploratory_deep_models']['run'])"
```

This prints the command that was run, whether the code had uncommitted changes, and whether the deep models ran.

**Every run overwrites `run_manifest.json`, `deployment_model.*` and, with `--deep`, `deep_models/`.** A run without `--deep` replaces earlier deep results with "not run". Copy a run you want to keep before starting the next one:

```bash
mkdir -p runs
cp run_manifest.json "runs/run_manifest_$(date +%Y%m%d_%H%M%S).json"
```

### Step 9: Plot the results

```bash
python -m asd_gait.plot_roc                   # ROC curves for every model -> roc_curves.png
python -m asd_gait.plot_loss                  # XGBoost loss per boosting round -> loss_XGBoost.png
python -m asd_gait.plot_loss --model LSTM     # a deep model's loss per epoch (needs a --deep run)
```

### Step 10: Commit the outputs

```bash
git add run_manifest.json deployment_model.joblib deployment_model.meta.json cache_stats.npz cache_train.npz
git commit -m "Run outputs: --source real --deep"
```

### Step 11: Score new recordings (optional)

```bash
asd-gait-predict recording1.csv recording2.csv
```

This works only if the model passed the deployment check. See [Scoring new recordings](#scoring-new-recordings).

## Installation reference

### Optional extras

| Extra   | Installs           | Needed for                                                    |
|---------|--------------------|---------------------------------------------------------------|
| `boost` | xgboost            | The XGBoost model. Required for a full run.                   |
| `excel` | pandas, openpyxl   | Converting the `.xlsx` dataset                                |
| `plot`  | matplotlib         | Plotting training curves (`python -m asd_gait.plot_loss`)     |
| `dev`   | pytest             | Running the tests                                             |
| `fast`  | fastdtw            | 10–50x faster calculation of the left/right symmetry features |
| `deep`  | torch              | The exploratory LSTM, GRU and ST-GCN models (`--deep`). For GPU training, see [Training the deep models on a GPU](#training-the-deep-models-on-a-gpu) |

### Data in another location

If no paths are given, `asd-gait-run --source real` reads the converted data from Step 5. To use data stored somewhere else, pass the paths explicitly:

```bash
asd-gait-run --source real --stats-metadata path/nonaug/metadata.csv \
                           --train-metadata path/aug/metadata.csv
asd-gait-run --source real --nonaug-root path/nonaug --aug-root path/aug
```

### `asd-gait-run` options

| Flag            | Effect                                                                                                                      |
|-----------------|-----------------------------------------------------------------------------------------------------------------------------|
| `--source`      | `real` or `synthetic`. Required.                                                                                            |
| `--use-cache`   | Reuses `cache_stats.npz` and `cache_train.npz` instead of extracting the features again. Refused if the cache came from a different data source. |
| `--deep`        | Also runs the exploratory deep models. Needs the `deep` extra and is slow.                                                  |
| `--deep-device` | `cpu` (default), `cuda` or `auto`. See [Training the deep models on a GPU](#training-the-deep-models-on-a-gpu).              |

## Outputs

Each run writes:

| File                               | Contents                                                                                       |
|------------------------------------|------------------------------------------------------------------------------------------------|
| `run_manifest.json`                | All metrics, the configuration, random seeds and package versions, so the run can be reproduced. `code_version` gives the git commit and whether there were uncommitted changes (`dirty`). Under `input_files`, every recording file the run read, with its role (`original` or `augmented`), participant ID, group, variant, path, SHA-256 hash and frame count. Under `features`, the arrays the models actually used: whether they were loaded from the cache, when and by which commit the cache was built, and SHA-256 hashes of the normalised sequences (deep models), the 56 features (classical models), the labels and the participant IDs. Each fold lists its held-out children (`heldout_pids`) |
| `deployment_model.joblib`          | The final fitted model and its decision threshold                                              |
| `deployment_model.meta.json`       | Model metadata, including the `deployable` flag                                                |
| `cache_stats.npz`, `cache_train.npz` | Extracted features, reused by `--use-cache`                                                  |
| `deep_models/<model>_fold<k>.pt`   | With `--deep` only: each outer fold's fitted LSTM, GRU and ST-GCN weights                      |

Commit your code before a run you will report. A manifest with `"dirty": true` was produced by code that differs from the recorded commit; `modified_files` lists the files that differed.

With `--use-cache`, the features may have been extracted by older code than the code running the models. `features.built_by_code_version` records the commit that built the cache, and the console prints a note when it differs from the current commit. Caches built before this was recorded say so in `features.note`; rebuild them without `--use-cache` to record it. Two runs whose `features.sets` hashes match trained on identical inputs.

### The deployment check

The selected model counts as **deployable** only if its pooled sensitivity, specificity and AUC-ROC are all at least **0.80**. These targets are set by `THRESHOLDS` in `config.py`.

If any of the three falls short, the run still completes, but the model is saved with `deployable=false` and `asd-gait-predict` will refuse to use it.

### Training the deep models on a GPU

With `--deep`, the LSTM, GRU and ST-GCN models train on the CPU by default. On a machine with an NVIDIA GPU they can train on the GPU instead. The console prints the device, and the manifest records it under `exploratory_deep_models.runtime`.

| Flag                         | Effect                                                         |
|------------------------------|----------------------------------------------------------------|
| `--deep-device cpu`          | The default (`DEEP_DEVICE` in `config.py`). CPU only, even when a GPU is present. Fully deterministic |
| `--deep-device cuda`         | NVIDIA GPU only. If PyTorch cannot see a GPU, the deep models are skipped and the manifest says why |
| `--deep-device auto`         | GPU if available, otherwise CPU                                |

On Windows, `pip install -e ".[deep]"` installs the CPU-only build of PyTorch. To use the GPU, install a CUDA build. Copy the exact command for your setup from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/); it looks like this:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"   # expect: True 12.8
```

GPU and CPU runs start from the same initial weights and process batches in the same order, but their scores differ in the last few decimal places. Report the results of one device and say which one it was.

## Scoring new recordings

```bash
asd-gait-predict recording1.csv recording2.csv
asd-gait-predict --model deployment_model.joblib data/new/*.csv
```

Each CSV holds one gait-cycle recording, with one row per frame and `<Joint>_X`, `<Joint>_Y`, `<Joint>_Z` columns for all 25 joints. The output for each recording is P(ASD) and a label based on the decision threshold saved with the model.

To load a model that failed the deployment check, for inspection only, add `--allow-rejected-model`.

## Method summary

**Features (Step 3.6.1).** Each recording is smoothed (Savitzky-Golay filter) and resampled to 100 frames. 56 features are then extracted:

- 7 spatiotemporal features: cycle time, cadence, stride length, step width, speed, and stance and swing percentages.
- 32 joint-angle statistics: the range and SD of 16 angle signals.
- 17 left/right symmetry features: DTW distances for 9 joint pairs and 8 joint angles.

**Statistical tests (Section 3.6.5).** For each feature:

- Groups are checked for normality with Shapiro-Wilk.
- If both groups are normal, a Welch t-test is used with Cohen's d as the effect size. Otherwise a Mann-Whitney U test is used with rank-biserial r.
- p-values are corrected for multiple comparisons with Benjamini-Hochberg (q = 0.05).
- Effect sizes come with bootstrap 95% CIs.

**Classifiers (Sections 3.6.2 to 3.6.6).**

- **Models:** Logistic Regression, SVM (RBF kernel), Random Forest and XGBoost. Each pipeline removes constant features, standardises, then keeps the top features by ANOVA F-score. How many features to keep is tuned along with each model's hyperparameters.
- **Cross-validation:** nested and grouped by participant, so no child is in both training and test data. There are 5 outer folds for estimating performance and 4 inner folds for tuning, choosing the algorithm and choosing the decision threshold.
- **Decision threshold:** chosen to maximise Youden's J using training children only.
- **Reported result:** the `SelectedByInnerCV` row. In each fold, the best algorithm is chosen by inner-CV AUC, so this row estimates the performance of the whole procedure.
- **Pooled metrics:** results for all 100 held-out children are pooled, with 95% CIs from a bootstrap that resamples children.
- **ROC curves:** `python -m asd_gait.plot_roc` draws one ROC curve per model from the same pooled held-out predictions, which are saved in `run_manifest.json` as `oof_predictions`. Each curve's AUC is therefore the reported pooled AUC.
  - `SelectedByInnerCV` is drawn in thick black. Its predictions come from whichever model each fold chose, so its curve is not any single model's.
  - The deep models appear as dashed lines when the run used `--deep`.
  - The dot on each curve marks the model's actual sensitivity and 1 − specificity at the thresholds the folds chose. A dot well below its curve means the threshold, not the model's ability to separate the groups, is costing performance.
- **Loss curves:** `python -m asd_gait.plot_loss` plots XGBoost's log loss after each boosting round, with one colour per outer fold. Dashed lines are training loss on the fold's training recordings; solid lines are held-out loss on the held-out children's augmented recordings. The curves are saved in `run_manifest.json` as `loss_history`.
  - Each round's loss is calculated from the already-fitted model's first k trees, so recording it never changes training, tuning or model choice. The held-out curve is for monitoring only.
  - With `--model LSTM`, `GRU` or `ST-GCN`, it plots a deep model's loss per epoch instead (needs a `--deep` run).
  - Logistic Regression, SVM-RBF and Random Forest have no loss curve, because they are not trained in rounds.
  - A held-out curve that reaches its lowest point and then rises while the training curve keeps falling is a sign of overfitting.

**Exploratory deep models (`--deep`).** LSTM, GRU and ST-GCN read the normalised skeleton sequence directly instead of the 56 features. They use the same outer and inner folds and the same evaluation unit as the classical models, but keep a fixed 0.5 decision threshold and are never considered for deployment, so compare them on AUC-ROC. `run_manifest.json` records them under `exploratory_deep_models`:

- Each model's `spec`: architecture, input shape, hyperparameter grid, optimiser, loss, epochs, batch size, seeding and threshold policy.
- The same per-fold and pooled metrics, `oof_predictions` and `loss_history` as the classical models.
- For each fold, every grid setting's inner-CV AUC, plus the seed and the fitted model's parameter count.
- For each fold, the path and SHA-256 hash of its saved weights in `deep_models/`. To check a reported score, rebuild the model from the fold's `best_params` and `seed`, load the weights and score that fold's `heldout_pids`.
- `runtime`: the device (`cpu` or `cuda`), and for a GPU run the GPU name and the CUDA and cuDNN versions. It also records the torch version, thread count and determinism settings. Deterministic algorithms are always enforced, so a rerun on the same hardware with the same packages gives the same scores. Other hardware can differ in the last floating-point digits.

If `--deep` is given without PyTorch installed, the run still completes and the manifest records why the deep models were not run.

All settings are in [`src/asd_gait/config.py`](src/asd_gait/config.py): hyperparameter grids, random seeds, thresholds and the evaluation unit.

## Project layout

```
src/asd_gait/
  config.py                 settings, grids, seeds, thresholds
  convert_xlsx_dataset.py   .xlsx dataset -> CSV + metadata
  real_data_loader.py       loads CSV recordings
  data_simulation.py        synthetic dataset
  feature_extraction.py     56 gait features (Step 3.6.1)
  feature_cache.py          saving and loading feature caches
  stats_tests.py            Section 3.6.5 group-difference tests
  cv_splits.py              participant-grouped CV splits with overlap checks
  classical_models.py       the four models, nested CV and final model
  deep_models.py            exploratory LSTM, GRU and ST-GCN
  metrics.py                metrics, threshold choice and bootstrap CIs
  plot_loss.py              plots training curves from run_manifest.json
  plot_roc.py               plots ROC curves for all models from run_manifest.json
  diagnostics.py            data diagnostics
  run_manifest.py           run_manifest.json and the deployment bundle
  run_all.py                runs the full pipeline (asd-gait-run)
  predict.py                scores new recordings (asd-gait-predict)
tests/                      pytest suite
```

## Running parts of the pipeline

```bash
python -m asd_gait.feature_cache    # build a synthetic feature cache only
python -m asd_gait.stats_tests      # Section 3.6.5 tests on an existing cache_stats.npz
python -m asd_gait.plot_loss        # XGBoost loss per boosting round -> loss_XGBoost.png
python -m asd_gait.plot_loss --model LSTM --show   # a deep model's curves (needs a --deep run)
python -m asd_gait.plot_roc         # ROC curves for every model -> roc_curves.png
```

Both plot scripts read `run_manifest.json` and need the `plot` extra (`pip install -e ".[plot]"`). In the ROC plot, the dot on each curve is the model's actual sensitivity and specificity at the thresholds the folds chose.

Always use `python -m asd_gait.<module>`, not `python <file>.py`. Running a file directly breaks the package imports.

## Tests

```bash
pytest                              # full suite (about 4 minutes)
pytest tests/test_metrics.py        # one file
pytest -k threshold -x              # tests matching "threshold"; stop at the first failure
```

The deep-model tests are skipped unless the `deep` extra is installed.
