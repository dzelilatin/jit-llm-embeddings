# Semantic code embeddings for just-in-time defect prediction: a classifier-level study

Code and results for the paper *Semantic Code Embeddings for Just-in-Time Defect Prediction: A Classifier-Level Study*.

Eleven classifiers are trained on three feature configurations of the JIT-Defects4J benchmark under a chronological split:

| Configuration | Features | Dimensions |
|---|---|---|
| A | 14 change metrics | 14 |
| B | frozen CodeBERT embedding of the diff | 768 |
| C | A and B concatenated | 782 |

Every classifier is evaluated at library defaults and, for four of them (LightGBM, XGBoost, Logistic Regression, MLP), after Optuna tuning on the validation split.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The pinned versions (numpy 1.26.4, torch 2.2.2, transformers 4.40.2) are required together; torch 2.2.2 does not work with numpy 2.x. Python 3.9 to 3.12 works.
`src/stats.py`, `src/summary_table.py` and `src/figures.py` only need pandas, numpy, scipy and matplotlib.

## Data

The benchmark is not included. Place the pickle files of the JITFine replication package (Ni et al., 2022) in `data/jitfine/`:

```
changes_train.pkl   changes_valid.pkl   changes_test.pkl
features_train.pkl  features_valid.pkl  features_test.pkl
```

## Pipeline

Run from the repository root.

```bash
# 1. CodeBERT embeddings (cached in cache/); use --device cuda or cpu elsewhere
python src/embed.py --device mps

# 2. Check the cache before training
python src/check_cache.py

# 3. Train all classifiers at default hyperparameters (3 seeds)
python src/train.py --backbone codebert

# 4. Tune with Optuna on the validation split (20 trials per classifier and configuration)
python src/tune.py --trials 20

# 5. Train with the tuned parameters from results/best_params.json
python src/train.py --tuned --skip SVC

# 6. Statistics, summary tables, figures
python src/stats.py
python src/stats.py --clf LightGBM
python src/summary_table.py
python src/figures.py
```

`train.py` appends to its CSV files and skips cells that already exist, so an interrupted run can be resumed. `src/check_split.py` verifies the temporal integrity of the published split, and `src/check_split_random.py` simulates random splits with the same per-project sizes as a reference (about 99.8% of test commits would predate the training maximum, against 2.9% for the published split). Both only read the data.

SVC and Gradient Boosting were not tuned because a single fit on the 768- and 782-dimensional configurations takes several minutes. In the tuned regime, `stats.py` and `summary_table.py` use the default result for any cell without a tuned result.

## Results

| File | Content |
|---|---|
| `results/results.csv` | default regime, one row per classifier, configuration and seed |
| `results/results_tuned.csv` | tuned regime |
| `results/per_project.csv`, `per_project_tuned.csv` | the same, split by project on the test set |
| `results/best_params.json` | tuned hyperparameters and their validation F1 |
| `results/stats_table.tex`, `stats_table_LightGBM.tex` | Wilcoxon tests (exact p, Holm-Bonferroni correction, Cliff's delta) |
| `results/best_models.csv` | best classifier per configuration with F1, AUC, G-Mean, precision, recall, MCC. Selected by AUC-ROC, whereas the paper's tables select by F1 (see Notes) |
| `results/all_models_mean.csv` | mean over seeds for every classifier, configuration and regime |
| `results/fig_f1_*.pdf` | F1 per classifier and configuration |

## Notes

- The commit message is not embedded. Added and removed lines are sorted lexicographically because the benchmark stores them as unordered sets.
- Embeddings are extracted once with the frozen encoder; no fine-tuning.
- The decision threshold is 0.5 throughout.
- `results/best_models.csv` selects the best classifier per configuration by AUC-ROC, while the paper's tables (best classifier per configuration) select by F1. The committed file therefore differs from the paper's tables; `all_models_mean.csv` contains the numbers for both selections. Running `python src/summary_table.py` selects by F1 (its default) and overwrites `best_models.csv`; use `--by auc_roc` to reproduce the committed file.
- The thesis that extends this study to a second benchmark has a proof of concept on Apache Camel in [thesis-jit-poc](https://github.com/dzelilatin/thesis-jit-poc).
