# DVC Regression Model — Step-by-Step Guide

> **Goal:** Build a simple Ridge regression pipeline using **DVC (Data Version Control)** and understand exactly how DVC tracks datasets, code, parameters, and metrics at every stage.

---

## Table of Contents
1. [What is DVC and Why Use It?](#1-what-is-dvc-and-why-use-it)
2. [Project Structure](#2-project-structure)
3. [Environment Setup](#3-environment-setup)
4. [Step 1 — Initialise Git + DVC](#step-1--initialise-git--dvc)
5. [Step 2 — Define Parameters (`params.yaml`)](#step-2--define-parameters-paramsyaml)
6. [Step 3 — Write Pipeline Stages (`src/`)](#step-3--write-pipeline-stages-src)
7. [Step 4 — Declare the Pipeline (`dvc.yaml`)](#step-4--declare-the-pipeline-dvcyaml)
8. [Step 5 — Run the Pipeline (`dvc repro`)](#step-5--run-the-pipeline-dvc-repro)
9. [How DVC Tracks Datasets — Deep Dive](#how-dvc-tracks-datasets--deep-dive)
10. [Step 6 — View Metrics](#step-6--view-metrics)
11. [Step 7 — Experiment: Change a Parameter](#step-7--experiment-change-a-parameter)
12. [Step 8 — Compare Experiments](#step-8--compare-experiments)
13. [Pipeline DAG](#pipeline-dag)
14. [Key DVC Commands Reference](#key-dvc-commands-reference)

---

## 1. What is DVC and Why Use It?

**DVC** (Data Version Control) sits on top of Git and fills the gap Git cannot handle alone:

| Problem with plain Git | DVC solution |
|---|---|
| Large data files bloat the repo | DVC stores data externally; only a tiny `.dvc` pointer file is committed |
| No way to reproduce a model run | `dvc repro` re-runs only the changed stages |
| Hard to compare experiment results | `dvc metrics diff` shows metric changes between git commits |
| Pipeline steps are not documented | `dvc.yaml` is a self-documenting, version-controlled pipeline definition |

**Core idea:** Git tracks *code + metadata*; DVC tracks *data + models + metrics*.

---

## 2. Project Structure

```
DVC/
├── .dvc/                   ← DVC internal config (committed to git)
│   └── config
├── .dvcignore              ← like .gitignore but for DVC cache
├── .gitignore              ← excludes large data/model files from git
│
├── src/
│   ├── generate_data.py    ← Stage 1: create synthetic dataset
│   ├── preprocess.py       ← Stage 2: scale + split data
│   ├── train.py            ← Stage 3: train Ridge regression
│   └── evaluate.py         ← Stage 4: compute metrics + plot
│
├── data/
│   ├── raw/
│   │   └── dataset.csv     ← tracked by DVC (not git)
│   └── processed/
│       ├── train.csv       ← tracked by DVC
│       └── test.csv        ← tracked by DVC
│
├── models/
│   └── model.pkl           ← tracked by DVC
│
├── metrics/
│   ├── metrics.json        ← tracked by git (small, human-readable)
│   └── residuals_plot.png  ← tracked by DVC
│
├── dvc.yaml                ← pipeline definition (committed to git)
├── dvc.lock                ← pipeline state snapshot (committed to git)
└── params.yaml             ← hyperparameters (committed to git)
```

---

## 3. Environment Setup

```bash
# 1. Install dependencies
pip install dvc scikit-learn pandas numpy matplotlib

# 2. Verify
python --version        # Python 3.11+
dvc --version           # 3.x
git --version           # 2.x
```

---

## Step 1 — Initialise Git + DVC

```bash
# Inside your project folder:
git init
git config user.email "you@example.com"
git config user.name  "Your Name"

dvc init
```

**What happens?**
- `git init` creates the `.git/` folder — Git now watches this directory.
- `dvc init` creates `.dvc/` with DVC's internal config and a `.dvcignore` file.
- Both commands must be run in the **same folder**.

After `dvc init` you will see:
```
Initialized DVC repository.
```

---

## Step 2 — Define Parameters (`params.yaml`)

```yaml
# params.yaml
generate:
  n_samples: 500
  noise: 0.3
  random_state: 42

train:
  test_size: 0.2
  random_state: 42
  alpha: 0.1           # Ridge regularisation strength
```

**Why a separate params file?**  
DVC can detect when a parameter changes and automatically invalidate (and re-run) only the affected stages.  
You change `alpha: 0.1` → only the `train` and `evaluate` stages re-run. `generate` and `preprocess` are skipped.

---

## Step 3 — Write Pipeline Stages (`src/`)

Each Python script handles one responsibility:

### `src/generate_data.py` — Stage: `generate`
- Reads `params.yaml` → `generate.*`
- Creates a 500-row synthetic regression dataset with 5 features using `sklearn.datasets.make_regression`
- Saves to **`data/raw/dataset.csv`**

### `src/preprocess.py` — Stage: `preprocess`
- Reads **`data/raw/dataset.csv`**
- Applies `StandardScaler` (mean=0, std=1) to all feature columns
- Splits into 80 % train / 20 % test
- Saves **`data/processed/train.csv`** and **`data/processed/test.csv`**

### `src/train.py` — Stage: `train`
- Reads **`data/processed/train.csv`**
- Trains `sklearn.linear_model.Ridge(alpha=0.1)`
- Serialises model to **`models/model.pkl`** via `pickle`

### `src/evaluate.py` — Stage: `evaluate`
- Loads **`models/model.pkl`** and **`data/processed/test.csv`**
- Computes MAE, RMSE, R²
- Writes **`metrics/metrics.json`**
- Saves a residuals scatter + histogram plot to **`metrics/residuals_plot.png`**

---

## Step 4 — Declare the Pipeline (`dvc.yaml`)

```yaml
stages:
  generate:
    cmd: python src/generate_data.py   # shell command to run
    deps:
      - src/generate_data.py           # code dependency
    params:
      - generate.n_samples             # parameter dependencies
      - generate.noise
      - generate.random_state
    outs:
      - data/raw/dataset.csv           # output tracked by DVC cache

  preprocess:
    cmd: python src/preprocess.py
    deps:
      - src/preprocess.py
      - data/raw/dataset.csv           # depends on previous stage output
    params:
      - train.test_size
      - train.random_state
    outs:
      - data/processed/train.csv
      - data/processed/test.csv

  train:
    cmd: python src/train.py
    deps:
      - src/train.py
      - data/processed/train.csv
    params:
      - train.alpha
      - train.random_state
    outs:
      - models/model.pkl

  evaluate:
    cmd: python src/evaluate.py
    deps:
      - src/evaluate.py
      - models/model.pkl
      - data/processed/test.csv
    metrics:
      - metrics/metrics.json:
          cache: false                 # small file: keep in git
    plots:
      - metrics/residuals_plot.png:
          cache: false
```

**Key `dvc.yaml` keywords:**

| Keyword | Meaning |
|---|---|
| `cmd` | Shell command DVC will execute for this stage |
| `deps` | Files/dirs that, if changed, trigger a re-run |
| `params` | Keys in `params.yaml` that trigger a re-run when changed |
| `outs` | Files DVC caches and tracks (excluded from git) |
| `metrics` | Output files DVC compares across experiments |
| `plots` | Output files DVC can render as plots |

---

## Step 5 — Run the Pipeline (`dvc repro`)

```bash
dvc repro
```

`dvc repro` reads `dvc.yaml`, builds a DAG (Directed Acyclic Graph) of stages, and runs only the stages whose dependencies have changed.

**First run — all four stages execute:**
```
Running stage 'generate':
> python src/generate_data.py
[generate_data] Saved 500 rows → data/raw/dataset.csv

Running stage 'preprocess':
> python src/preprocess.py
[preprocess] Train: 400 rows | Test: 100 rows

Running stage 'train':
> python src/train.py
[train] Training Ridge(alpha=0.1) on 400 samples …
[train] Model saved → models/model.pkl

Running stage 'evaluate':
> python src/evaluate.py
[evaluate] MAE=25.2107  RMSE=30.9322  R²=0.9240
```

**Second run (no changes) — nothing runs:**
```bash
dvc repro
# Stage 'generate' didn't change, skipping
# Stage 'preprocess' didn't change, skipping
# Stage 'train' didn't change, skipping
# Stage 'evaluate' didn't change, skipping
# Data and pipelines are up to date.
```

---

## How DVC Tracks Datasets — Deep Dive

This is the most important concept. Here is exactly what DVC does:

### 1. Content Hashing
When a stage produces an output (e.g., `data/raw/dataset.csv`), DVC computes a **MD5 hash** of its contents:
```
e.g.  a3f2c1d8b4e9...  (32-character hex string)
```

### 2. The DVC Cache
DVC copies the file into its **local cache** at `.dvc/cache/`:
```
.dvc/cache/
└── files/
    └── md5/
        └── a3/
            └── f2c1d8b4e9...   ← the actual file content stored by hash
```
The cache uses the first 2 characters as a subdirectory to avoid millions of files in one folder.

### 3. `dvc.lock` — The Pipeline Snapshot
After each `dvc repro`, DVC writes `dvc.lock`. This file records **the exact hash of every dependency and output**:

```yaml
# dvc.lock (auto-generated, committed to git)
stages:
  generate:
    cmd: python src/generate_data.py
    deps:
    - path: src/generate_data.py
      md5: 9f3a...                 # hash of the script
    params:
      params.yaml:
        generate.n_samples: 500
        generate.noise: 0.3
    outs:
    - path: data/raw/dataset.csv
      md5: a3f2c1d8b4e9...        # hash of the CSV ← THIS is dataset tracking
      size: 38742
      nfiles: null
```

**Git commits `dvc.lock`** → every git commit captures the exact state of every data file.

### 4. Smart Cache Restore
When you `git checkout` an older commit, `dvc.lock` changes to the old hashes. Running `dvc checkout` then restores the *exact* old data files from cache — without re-running any code.

```bash
git checkout HEAD~1          # go back one commit
dvc checkout                 # restore old data/models from cache
```

### 5. What Git Stores vs What DVC Stores

```
Git tracks (small, text):          DVC tracks (large, binary):
─────────────────────────          ────────────────────────────
dvc.yaml          ← pipeline       data/raw/dataset.csv
dvc.lock          ← hashes         data/processed/train.csv
params.yaml       ← params         data/processed/test.csv
src/*.py          ← code           models/model.pkl
metrics/metrics.json               metrics/residuals_plot.png
```

---

## Step 6 — View Metrics

```bash
dvc metrics show
```
```
Path                  mae      r2     rmse
metrics\metrics.json  25.2107  0.924  30.9322
```

Commit this baseline:
```bash
git add dvc.lock metrics/metrics.json
git commit -m "Baseline: Ridge alpha=0.1, R²=0.924"
```

---

## Step 7 — Experiment: Change a Parameter

Edit `params.yaml` — lower `alpha` to reduce regularisation:

```yaml
train:
  alpha: 0.01     # was 0.1
```

Run only the affected stages:
```bash
dvc repro
```
DVC detects that `alpha` changed → skips `generate` and `preprocess` → re-runs `train` and `evaluate` only.

Commit the new experiment:
```bash
git add dvc.lock params.yaml metrics/metrics.json
git commit -m "Experiment: Ridge alpha=0.01"
```

---

## Step 8 — Compare Experiments

```bash
# Compare metrics between current and previous commit
dvc metrics diff HEAD~1

# See which params changed
dvc params diff HEAD~1
```

Example output:
```
Path                  Metric    HEAD~1    HEAD    Change
metrics/metrics.json  r2        0.924     0.931   0.007
metrics/metrics.json  rmse      30.932    29.510  -1.422
```

```bash
# Visualise the full pipeline graph
dvc dag
```
```
     +----------+
     | generate |
     +----------+
           *
    +------------+
    | preprocess |
    +------------+
      **       **
   **             **
  *                 *
+-------+      +----------+
| train |------| evaluate |
+-------+      +----------+
```

---

## Pipeline DAG

```
generate  →  preprocess  →  train  →  evaluate
(CSV)         (CSV×2)       (.pkl)    (metrics.json)
```

Each arrow represents a **data dependency**. DVC tracks whether the file at each arrow has changed (via MD5 hash) to decide what to re-run.

---

## Key DVC Commands Reference

| Command | What it does |
|---|---|
| `dvc init` | Initialise DVC in a git repo |
| `dvc repro` | Re-run all changed pipeline stages |
| `dvc status` | Show which stages are out of date |
| `dvc dag` | Print the pipeline DAG |
| `dvc metrics show` | Display current metric values |
| `dvc metrics diff [ref]` | Compare metrics vs a git ref |
| `dvc params diff [ref]` | Compare params vs a git ref |
| `dvc checkout` | Restore data files to match current `dvc.lock` |
| `dvc add <file>` | Manually track a file with DVC (outside a pipeline) |
| `dvc push` | Upload cached data to remote storage (S3, GCS, etc.) |
| `dvc pull` | Download cached data from remote storage |
| `dvc gc -w` | Garbage-collect cache entries not in current workspace |

---

## Summary: How Everything Connects

```
params.yaml  ──►  src/*.py  ──►  dvc.yaml  ──►  dvc repro
    │                                               │
    └── parameter hashes ──►  dvc.lock  ◄── output hashes
                                  │
                            git commit
                                  │
                    reproducible experiment snapshot
```

- **`params.yaml`** stores what you want to experiment with.
- **`dvc.yaml`** stores how stages connect.
- **`dvc.lock`** stores the exact state of all files at the time of a run.
- **Git** stores `dvc.lock`, so every commit = a fully reproducible experiment.
- **DVC cache** stores the actual large files by content hash.
