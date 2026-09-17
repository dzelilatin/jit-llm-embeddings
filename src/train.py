"""
Train 11 classifiers × 3 feature configs × 3 seeds on JIT-Fine data.

Feature configs
  A  metrics-only  (14d)  — 14 JIT metrics, z-scored on train only
  B  embeddings-only (768d) — CodeBERT / GraphCodeBERT [CLS] vectors
  C  hybrid (782d)          — concat(A, B), same scalers

Classifiers
  LogReg, GaussianNB, DecisionTree, KNN, SVC(rbf),
  RandomForest, AdaBoost, GradientBoosting, XGBoost, LightGBM, MLP

Class imbalance
  class_weight='balanced' where the sklearn API supports it.
  GaussianNB / AdaBoost / GradientBoosting: compute_sample_weight('balanced').
  XGBoost: scale_pos_weight = n_neg / n_pos.
  LightGBM: class_weight='balanced'.
  KNN / MLP: no weight support in sklearn.

Outputs (appended, so a crashed run can resume)
  results/results.csv      — one row per (clf, config, backbone, seed)
  results/per_project.csv  — same, split by project on the test set
                             (Wilcoxon needs per-project scores)
  A (backbone, config, clf, seed) cell already present in the results CSV
  is skipped on the next run — a crash or interrupt doesn't mean starting over.

Usage
  # full run after embeddings are cached:
  python src/train.py --backbone codebert

  # smoke test (LogReg + XGBoost, limit-200 cache):
  python src/train.py --smoke
  # (first create limit-200 cache if needed:
  #  python src/embed.py --limit 200 --device cpu)

  # both backbones:
  python src/train.py --backbone codebert graphcodebert

  # tuned final run, skipping a slow/untuned classifier:
  python src/train.py --tuned --skip SVC
"""

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_NP_REQUIRED = "1.26.4"
if np.__version__ != _NP_REQUIRED:
    sys.exit(
        f"numpy {np.__version__} loaded but {_NP_REQUIRED} required "
        f"(torch 2.2.2 breaks on numpy 2.x).\n"
        f"Fix: pip install numpy=={_NP_REQUIRED}"
    )

import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).parent))
from load_data import JIT_METRICS, SPLITS, load_features

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CACHE_DIR   = Path(__file__).parent.parent / "cache"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RESULTS_CSV     = RESULTS_DIR / "results.csv"
PER_PROJECT_CSV = RESULTS_DIR / "per_project.csv"

# Smoke runs go to separate files and are never mixed with real results
SMOKE_RESULTS_CSV     = RESULTS_DIR / "smoke_results.csv"
SMOKE_PER_PROJECT_CSV = RESULTS_DIR / "smoke_per_project.csv"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BACKBONES  = ["codebert", "graphcodebert"]
CONFIGS    = ["A_metrics", "B_embeddings", "C_hybrid"]
SEEDS      = [42, 123, 456]
EMB_DIM    = 768
SMOKE_CLFS = ["LogReg", "XGBoost"]

# Classifiers that require sample_weight in .fit() for imbalance handling
# (they don't accept class_weight= in their constructor)
_FIT_SAMPLE_WEIGHT = {"GaussianNB", "AdaBoost", "GradientBoosting"}

# ---------------------------------------------------------------------------
# Cache path helper — mirrors embed.cache_paths; inlined to avoid torch import
# ---------------------------------------------------------------------------

def _cache_paths(backbone: str, split: str, limit: int | None) -> tuple[Path, Path]:
    suffix = f"_limit{limit}" if limit is not None else ""
    emb    = CACHE_DIR / f"{backbone}_{split}{suffix}.npy"
    hashes = CACHE_DIR / f"{backbone}_{split}{suffix}_hashes.npy"
    return emb, hashes

# ---------------------------------------------------------------------------
# Data loading and feature construction
# ---------------------------------------------------------------------------

def load_split(split: str, backbone: str, limit: int | None) -> pd.DataFrame:
    """
    Load features and embeddings for one split, join on commit_hash.

    Returns a DataFrame with JIT_METRICS, emb_0..emb_767, label, project,
    commit_hash — all guaranteed aligned.

    Full run (limit=None): asserts every commit in the split has an embedding.
    Limit run:             asserts every embedding hash matched a feature row
                           (i.e., the cache is internally consistent).
    """
    feat_df = load_features(split)

    emb_path, hash_path = _cache_paths(backbone, split, limit)
    if not emb_path.exists():
        hint = f"python src/embed.py --model microsoft/{backbone}-base --device mps"
        if limit is not None:
            hint += f" --limit {limit}"
        raise FileNotFoundError(
            f"Embedding cache not found: {emb_path}\n  Run: {hint}"
        )

    emb_arr  = np.load(emb_path)                     # (N, 768) float32
    hash_arr = np.load(hash_path)                     # (N,)     U40

    emb_cols = [f"emb_{i}" for i in range(EMB_DIM)]
    emb_df = pd.DataFrame(emb_arr, columns=emb_cols)
    emb_df["commit_hash"] = hash_arr

    merged = feat_df.merge(emb_df, on="commit_hash", how="inner")

    # ---- Assertions ----
    if limit is None:
        # Full run: no commits may be dropped
        assert len(merged) == len(feat_df), (
            f"[{split}] Row count changed after merge: {len(merged)} != {len(feat_df)}. "
            "Some commit_hashes are missing from the full embedding cache."
        )
    else:
        # Limit run: every embedding hash must match a feature row
        assert len(merged) == len(emb_arr), (
            f"[{split}] {len(emb_arr) - len(merged)} embedding hashes not found "
            f"in features — cache may be from a different dataset version."
        )

    metric_nans = merged[JIT_METRICS].isna().sum().sum()
    assert metric_nans == 0, \
        f"[{split}] {metric_nans} NaN values in JIT metrics after merge"
    emb_nans = merged[emb_cols].isna().sum().sum()
    assert emb_nans == 0, \
        f"[{split}] {emb_nans} NaN values in embedding columns after merge"
    assert set(merged["commit_hash"].tolist()) == set(hash_arr.tolist()), \
        f"[{split}] commit_hash set mismatch between features and embedding cache"

    return merged


def get_Xy(df: pd.DataFrame, config: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix and label vector for a given config."""
    y = df["label"].values.astype(np.int32)
    if config == "A_metrics":
        X = df[JIT_METRICS].values.astype(np.float32)
    elif config == "B_embeddings":
        X = df[[f"emb_{i}" for i in range(EMB_DIM)]].values.astype(np.float32)
    elif config == "C_hybrid":
        Xm = df[JIT_METRICS].values.astype(np.float32)
        Xe = df[[f"emb_{i}" for i in range(EMB_DIM)]].values.astype(np.float32)
        X  = np.concatenate([Xm, Xe], axis=1)
    else:
        raise ValueError(f"Unknown config: {config}")
    return X, y

# ---------------------------------------------------------------------------
# Classifier factory
# ---------------------------------------------------------------------------

def make_classifiers(seed: int, pos_weight: float) -> dict:
    """
    Instantiate all 11 classifiers with the given seed.
    pos_weight = n_neg / n_pos, used by XGBoost and LightGBM.
    NOTE: SVC on configs B/C (768-782d, 16K rows) is slow — expect 30-60 min.
    """
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            verbosity=0,
            random_state=seed,
        )
    except ImportError as e:
        raise ImportError("pip install xgboost") from e

    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
    except ImportError as e:
        raise ImportError("pip install lightgbm") from e

    return {
        "LogReg": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed),
        "GaussianNB": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "SVC": SVC(
            kernel="rbf", class_weight="balanced",
            probability=True, random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            n_jobs=-1, random_state=seed),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=seed),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, random_state=seed),
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256, 64), max_iter=200, random_state=seed),
    }


def _fit(clf_name: str, clf, X: np.ndarray, y: np.ndarray) -> None:
    """Fit with sample_weight for classifiers that don't take class_weight=."""
    if clf_name in _FIT_SAMPLE_WEIGHT:
        sw = compute_sample_weight("balanced", y)
        clf.fit(X, y, sample_weight=sw)
    else:
        clf.fit(X, y)

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    except ValueError:
        tn = fp = fn = tp = 0

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall of positive class
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # recall of negative class

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")

    return {
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   auc,
        "gmean":     float(np.sqrt(sens * spec)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "mcc":       float(matthews_corrcoef(y_true, y_pred)),
    }


def _predict(clf, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, y_prob) — handles classifiers without predict_proba."""
    y_pred = clf.predict(X)
    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(X)[:, 1]
    else:
        # SVC without probability=True — shouldn't happen here, but be safe
        df_raw = clf.decision_function(X)
        lo, hi = df_raw.min(), df_raw.max()
        y_prob = (df_raw - lo) / (hi - lo + 1e-12)
    return y_pred, y_prob

# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

RESULT_FIELDS = [
    "backbone", "config", "clf", "seed",
    "f1", "auc_roc", "gmean", "precision", "recall", "mcc", "train_time",
]

PER_PROJECT_FIELDS = [
    "backbone", "config", "clf", "seed", "project",
    "n_total", "n_buggy",
    "f1", "auc_roc", "gmean", "precision", "recall", "mcc",
]

# Smoke variants: smoke=True + test_split_type prepended
SMOKE_RESULT_FIELDS      = ["smoke", "test_split_type"] + RESULT_FIELDS
SMOKE_PER_PROJECT_FIELDS = ["smoke", "test_split_type"] + PER_PROJECT_FIELDS

TUNED_RESULTS_CSV     = RESULTS_DIR / "results_tuned.csv"
TUNED_PER_PROJECT_CSV = RESULTS_DIR / "per_project_tuned.csv"


def _load_tuned_params(path: Path) -> dict:
    """Load best_params.json. Returns {} with a warning if absent."""
    if not path.exists():
        print(f"  WARNING: --tuned specified but {path} not found. Using defaults.")
        return {}
    with open(path) as f:
        data = json.load(f)
    tuned = [k for k in data if k != "untuned_defaults"]
    print(f"  Loaded tuned params for: {tuned}")
    return data


def _apply_tuned_params(clf, clf_name: str, config: str, tuned_params: dict) -> None:
    """Apply stored kwargs from best_params.json via set_params. No-op if absent."""
    entry = tuned_params.get(clf_name, {}).get(config, {})
    if not entry:
        return
    kwargs = dict(entry["kwargs"])
    if clf_name == "MLP" and "hidden_layer_sizes" in kwargs:
        kwargs["hidden_layer_sizes"] = tuple(kwargs["hidden_layer_sizes"])
    clf.set_params(**kwargs)


def _append_csv(path: Path, fields: list[str], row: dict) -> None:
    write_header = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _existing_cells(path: Path) -> set[tuple[str, str, str, int]]:
    """
    (backbone, config, clf, seed) cells already recorded in a results CSV.
    Used to resume a crashed/interrupted run without redoing finished cells.
    """
    if not path.exists():
        return set()
    cells = set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                cells.add((row["backbone"], row["config"], row["clf"], int(row["seed"])))
            except (KeyError, ValueError):
                continue
    return cells

# ---------------------------------------------------------------------------
# Smoke-mode helpers
# ---------------------------------------------------------------------------

def _detect_smoke_limit(backbone: str) -> int | None:
    """
    Scan cache/ for limit-N embedding files for this backbone.
    Returns the largest N whose train cache (both .npy and _hashes.npy) exists,
    or None if nothing is found.
    """
    import re
    pat = re.compile(rf"^{re.escape(backbone)}_train_limit(\d+)\.npy$")
    best: int | None = None
    for f in CACHE_DIR.glob(f"{backbone}_train_limit*.npy"):
        if "_hashes" in f.name:
            continue
        m = pat.match(f.name)
        if not m:
            continue
        hashes_file = CACHE_DIR / f"{backbone}_train_limit{m.group(1)}_hashes.npy"
        if hashes_file.exists():
            n = int(m.group(1))
            if best is None or n > best:
                best = n
    return best


_SMOKE_BANNER = """
*** SMOKE MODE — pseudo-test split from TRAIN cache. Pipeline validation
    only. These numbers must never be reported in the paper. ***
"""


def _load_smoke_data(
    backbone: str, limit: int
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Load data for smoke mode.  Returns (train_df, test_df, mode_label).
    MUST only be called when --smoke is active.

    If a test-split cache exists for the same limit, use it (cleaner smoke).
    Otherwise fall back to a random 80/20 split within the train cache, with
    a loud banner warning that these numbers must never be reported.
    """
    train_df = load_split("train", backbone, limit)
    print(f"  train   {len(train_df):>5} rows  buggy={int(train_df['label'].sum())}")

    test_emb_path, _ = _cache_paths(backbone, "test", limit)
    if test_emb_path.exists():
        test_df = load_split("test", backbone, limit)
        print(f"  test    {len(test_df):>5} rows  buggy={int(test_df['label'].sum())}")
        return train_df, test_df, "limit-test"

    # No test cache — random 80/20 split within the train cache
    print(_SMOKE_BANNER)
    shuffled = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    n_tr = int(len(shuffled) * 0.8)
    tr   = shuffled.iloc[:n_tr].reset_index(drop=True)
    te   = shuffled.iloc[n_tr:].reset_index(drop=True)
    print(f"  random 80/20: train={len(tr)}  pseudo-test={len(te)}  "
          f"pseudo-test buggy={int(te['label'].sum())}")
    return tr, te, "train-80/20"

# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run(
    backbone: str,
    clf_names: list[str],
    limit: int | None,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_label: str = "test",
    is_smoke: bool = False,
    is_tuned: bool = False,
    tuned_params: dict | None = None,
) -> None:
    # Route output files — smoke, tuned, and default results must never mix
    if is_smoke:
        res_csv     = SMOKE_RESULTS_CSV
        proj_csv    = SMOKE_PER_PROJECT_CSV
        res_fields  = SMOKE_RESULT_FIELDS
        proj_fields = SMOKE_PER_PROJECT_FIELDS
    elif is_tuned:
        res_csv     = TUNED_RESULTS_CSV
        proj_csv    = TUNED_PER_PROJECT_CSV
        res_fields  = RESULT_FIELDS
        proj_fields = PER_PROJECT_FIELDS
    else:
        res_csv     = RESULTS_CSV
        proj_csv    = PER_PROJECT_CSV
        res_fields  = RESULT_FIELDS
        proj_fields = PER_PROJECT_FIELDS

    n_neg = int((train_df["label"] == 0).sum())
    n_pos = int((train_df["label"] == 1).sum())
    pos_weight = n_neg / n_pos
    output_label = (
        "smoke_results.csv" if is_smoke else
        "results_tuned.csv" if is_tuned else
        "results.csv"
    )
    print(f"  pos_weight={pos_weight:.2f}  test_label='{test_label}'  "
          f"output={output_label}\n")

    projects_test = test_df["project"].values

    done = _existing_cells(res_csv)
    if done:
        print(f"  Resuming: {len(done)} cell(s) already in {res_csv.name}, will be skipped.\n")

    for config in CONFIGS:
        print(f"--- Config {config} ---")

        X_train_raw, y_train = get_Xy(train_df, config)
        X_test_raw,  y_test  = get_Xy(test_df,  config)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test  = scaler.transform(X_test_raw)

        print(f"  X_train {X_train.shape}  X_test {X_test.shape}")

        for clf_name in clf_names:
            for seed in SEEDS:
                if (backbone, config, clf_name, seed) in done:
                    print(f"  {clf_name:20s} seed={seed} ... skipped (already in {res_csv.name})")
                    continue

                clfs = make_classifiers(seed, pos_weight)
                clf  = clfs[clf_name]
                if is_tuned and tuned_params:
                    _apply_tuned_params(clf, clf_name, config, tuned_params)

                print(f"  {clf_name:20s} seed={seed} ... ", end="", flush=True)
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _fit(clf_name, clf, X_train, y_train)
                train_time = time.time() - t0

                y_pred, y_prob = _predict(clf, X_test)
                m = _metrics(y_test, y_pred, y_prob)

                print(f"f1={m['f1']:.3f}  auc={m['auc_roc']:.3f}  "
                      f"gmean={m['gmean']:.3f}  time={train_time:.1f}s")

                base_row = {
                    "backbone": backbone, "config": config,
                    "clf": clf_name, "seed": seed,
                }
                if is_smoke:
                    base_row["smoke"] = True
                    base_row["test_split_type"] = test_label

                _append_csv(res_csv, res_fields, {
                    **base_row, "train_time": round(train_time, 3), **m,
                })

                for proj in np.unique(projects_test):
                    mask = projects_test == proj
                    yt, yp, ypr = y_test[mask], y_pred[mask], y_prob[mask]
                    if yt.sum() == 0:
                        continue
                    pm = _metrics(yt, yp, ypr)
                    _append_csv(proj_csv, proj_fields, {
                        **base_row,
                        "project": proj,
                        "n_total": int(mask.sum()),
                        "n_buggy": int(yt.sum()),
                        **pm,
                    })

        print()

    print(f"Results  -> {res_csv}")
    print(f"Per-proj -> {proj_csv}")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone", nargs="+", default=["codebert"],
        metavar="BACKBONE",
        help=f"Embedding backbone(s). Choices: {BACKBONES}. Default: codebert",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help=f"Run only {SMOKE_CLFS} on a limit cache (auto-detected or --smoke-limit N).",
    )
    parser.add_argument(
        "--smoke-limit", type=int, default=None, metavar="N",
        help="Which limit-N cache to use for --smoke. "
             "Default: auto-detect the largest available.",
    )
    parser.add_argument(
        "--tuned", action="store_true",
        help="Load results/best_params.json and apply tuned hyperparameters. "
             "Outputs to results_tuned.csv and per_project_tuned.csv. "
             "Never overwrites results.csv or per_project.csv.",
    )
    parser.add_argument(
        "--skip", nargs="+", default=[], metavar="CLF",
        help="Classifier name(s) to skip entirely (e.g. --skip SVC). "
             "Skipped classifiers are simply absent from the output CSVs.",
    )
    args = parser.parse_args()

    for b in args.backbone:
        if b not in BACKBONES:
            parser.error(f"Unknown backbone '{b}'. Choose from: {BACKBONES}")

    all_clf_names = list(make_classifiers(42, 1.0).keys())
    for c in args.skip:
        if c not in all_clf_names:
            parser.error(f"Unknown classifier '{c}' in --skip. Choose from: {all_clf_names}")

    if args.smoke:
        clf_names = [c for c in SMOKE_CLFS if c not in args.skip]
        for backbone in args.backbone:
            limit = args.smoke_limit or _detect_smoke_limit(backbone)
            if limit is None:
                parser.error(
                    f"No limit cache found for backbone '{backbone}' in {CACHE_DIR}.\n"
                    f"  Run: python src/embed.py --model microsoft/{backbone}-base "
                    f"--device mps --limit 200"
                )
            print(f"\n{'='*60}")
            print(f"SMOKE  backbone={backbone}  limit={limit}  clfs={clf_names}")
            print(f"{'='*60}")
            print("Loading data ...")
            train_df, test_df, test_label = _load_smoke_data(backbone, limit)
            run(backbone, clf_names, limit, train_df, test_df, test_label,
                is_smoke=True)
    else:
        tuned_params: dict | None = None
        if args.tuned:
            tuned_params = _load_tuned_params(RESULTS_DIR / "best_params.json")

        clf_names = [c for c in all_clf_names if c not in args.skip]
        for backbone in args.backbone:
            run_label = "TUNED RUN" if args.tuned else "FULL RUN"
            print(f"\n{'='*60}")
            print(f"{run_label}  backbone={backbone}")
            print(f"{'='*60}")
            print("Loading data ...")
            splits: dict[str, pd.DataFrame] = {}
            for split in SPLITS:
                # FileNotFoundError here is fatal — never fall back silently
                splits[split] = load_split(split, backbone, limit=None)
                print(f"  {split:6s}  {len(splits[split]):>6} rows  "
                      f"buggy={int(splits[split]['label'].sum())}")
            run(backbone, clf_names, None,
                splits["train"], splits["test"], "test",
                is_smoke=False, is_tuned=args.tuned, tuned_params=tuned_params)


if __name__ == "__main__":
    main()
