"""
Hyperparameter tuning with Optuna for train.py classifiers.

PROTOCOL
- Train on TRAIN split, evaluate on VALID split only.
- TEST split must never be loaded here. Asserted.
- StandardScaler fit on TRAIN only, applied (not re-fit) to VALID.
- Objective: validation F1 (positive class).
- TPESampler seed 42 for reproducibility.
- Class-imbalance handling mirrors train.py exactly — not tuned.
- Final reported numbers always come from train.py: TRAIN → TEST.
  VALID is used only here for selecting hyperparameters.

Usage
  # smoke check (3 trials, LightGBM, all configs):
  python src/tune.py --clf LightGBM --trials 3

  # phase 1 — fast classifiers (~2h):
  python src/tune.py

  # phase 2 — overnight:
  python src/tune.py --clf GradientBoosting --trials 25
"""

import argparse
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import optuna
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(Path(__file__).parent))
from train import (
    CONFIGS,
    RESULTS_DIR,
    _FIT_SAMPLE_WEIGHT,
    get_Xy,
    load_split,
)

TUNABLE_CLFS = {"LightGBM", "XGBoost", "LogReg", "MLP", "GradientBoosting"}
DEFAULT_CLF_LIST = ["LightGBM", "XGBoost", "LogReg", "MLP"]
ALL_CLFS = [
    "LogReg", "GaussianNB", "DecisionTree", "KNN", "SVC",
    "RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "MLP",
]

SEED = 42
BEST_PARAMS_PATH = RESULTS_DIR / "best_params.json"


# ---------------------------------------------------------------------------
# Data loading — TEST split is always forbidden here
# ---------------------------------------------------------------------------

def _safe_load_split(split: str, backbone: str):
    assert split != "test", (
        "TEST split must never be loaded in tune.py. "
        "Hyperparameter selection uses VALID only; "
        "TEST is reserved for final evaluation in train.py."
    )
    return load_split(split, backbone, limit=None)


# ---------------------------------------------------------------------------
# Classifier factory — one per Optuna trial
# ---------------------------------------------------------------------------

def _make_trial_clf(clf_name: str, trial: optuna.Trial, pos_weight: float):
    """Instantiate a classifier with trial-suggested params. Imbalance handling is fixed."""
    if clf_name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 500),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            num_leaves=trial.suggest_int("num_leaves", 15, 255),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            class_weight="balanced",
            random_state=SEED, verbose=-1, n_jobs=-1,
        )

    if clf_name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 500),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            scale_pos_weight=pos_weight,
            eval_metric="logloss", verbosity=0, random_state=SEED,
        )

    if clf_name == "GradientBoosting":
        return GradientBoostingClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 300),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
            random_state=SEED,
        )

    if clf_name == "LogReg":
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        return LogisticRegression(
            C=trial.suggest_float("C", 1e-4, 1e3, log=True),
            penalty=penalty,
            solver="liblinear" if penalty == "l1" else "lbfgs",
            class_weight="balanced", max_iter=1000, random_state=SEED,
        )

    if clf_name == "MLP":
        n_layers = trial.suggest_int("n_layers", 1, 3)
        layer_size = trial.suggest_int("layer_size", 32, 512)
        return MLPClassifier(
            hidden_layer_sizes=tuple([layer_size] * n_layers),
            alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            max_iter=300, random_state=SEED,
        )

    raise ValueError(f"Unknown classifier for tuning: {clf_name}")


def _fit(clf_name: str, clf, X: np.ndarray, y: np.ndarray) -> None:
    """Mirrors train._fit exactly: compute_sample_weight for classifiers that need it."""
    if clf_name in _FIT_SAMPLE_WEIGHT:
        sw = compute_sample_weight("balanced", y)
        clf.fit(X, y, sample_weight=sw)
    else:
        clf.fit(X, y)


# ---------------------------------------------------------------------------
# Convert Optuna best_params → constructor kwargs for JSON storage
# ---------------------------------------------------------------------------

def _optuna_to_kwargs(clf_name: str, optuna_params: dict) -> dict:
    """Translate raw Optuna param names to classifier constructor kwargs."""
    p = optuna_params
    if clf_name == "LightGBM":
        return {k: p[k] for k in (
            "n_estimators", "learning_rate", "max_depth", "num_leaves",
            "min_child_samples", "subsample", "colsample_bytree",
        )}
    if clf_name == "XGBoost":
        return {k: p[k] for k in (
            "n_estimators", "learning_rate", "max_depth",
            "min_child_weight", "subsample", "colsample_bytree",
        )}
    if clf_name == "GradientBoosting":
        return {k: p[k] for k in (
            "n_estimators", "learning_rate", "max_depth",
            "min_samples_leaf", "subsample", "max_features",
        )}
    if clf_name == "LogReg":
        penalty = p["penalty"]
        return {
            "C": p["C"],
            "penalty": penalty,
            "solver": "liblinear" if penalty == "l1" else "lbfgs",
        }
    if clf_name == "MLP":
        return {
            "hidden_layer_sizes": [p["layer_size"]] * p["n_layers"],
            "alpha": p["alpha"],
            "learning_rate_init": p["learning_rate_init"],
        }
    raise ValueError(f"Unknown classifier: {clf_name}")


# ---------------------------------------------------------------------------
# Core tuning loop
# ---------------------------------------------------------------------------

def _tune_one(
    clf_name: str, config: str,
    X_train: np.ndarray, y_train: np.ndarray,
    X_valid: np.ndarray, y_valid: np.ndarray,
    pos_weight: float, n_trials: int,
) -> tuple[dict, float]:
    """Run an Optuna study for one (clf_name, config). Returns (kwargs, best_val_f1)."""
    t0 = time.time()

    def objective(trial: optuna.Trial) -> float:
        clf = _make_trial_clf(clf_name, trial, pos_weight)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _fit(clf_name, clf, X_train, y_train)
        y_pred = clf.predict(X_valid)
        return float(f1_score(y_valid, y_pred, zero_division=0))

    def progress_cb(study: optuna.Study, trial: optuna.Trial) -> None:
        elapsed = time.time() - t0
        print(
            f"    trial {trial.number + 1:>3}/{n_trials}"
            f"  f1={trial.value:.4f}"
            f"  best={study.best_value:.4f}"
            f"  elapsed={elapsed:.0f}s"
        )

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, callbacks=[progress_cb])

    kwargs = _optuna_to_kwargs(clf_name, study.best_params)
    return kwargs, study.best_value


# ---------------------------------------------------------------------------
# best_params.json — merge across runs
# ---------------------------------------------------------------------------

def _load_best_params() -> dict:
    if BEST_PARAMS_PATH.exists():
        with open(BEST_PARAMS_PATH) as f:
            return json.load(f)
    return {}


def _save_best_params(data: dict) -> None:
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter tuning. TRAIN→VALID only. TEST never loaded."
    )
    parser.add_argument(
        "--clf", nargs="+", default=DEFAULT_CLF_LIST, metavar="CLF",
        help=f"Classifiers to tune. Valid: {sorted(TUNABLE_CLFS)}. "
             f"Default: {DEFAULT_CLF_LIST}",
    )
    parser.add_argument(
        "--trials", type=int, default=40, metavar="N",
        help="Optuna budget per (clf, config). Default: 40",
    )
    parser.add_argument(
        "--config", nargs="+", default=list(CONFIGS), metavar="CONFIG",
        help=f"Feature configs to tune. Choices: {list(CONFIGS)}. Default: all",
    )
    parser.add_argument(
        "--backbone", default="codebert", metavar="BACKBONE",
        help="Embedding backbone. Default: codebert",
    )
    args = parser.parse_args()

    invalid_clfs = [c for c in args.clf if c not in TUNABLE_CLFS]
    if invalid_clfs:
        parser.error(
            f"Not tunable or unknown: {invalid_clfs}. "
            f"Valid choices: {sorted(TUNABLE_CLFS)}"
        )
    invalid_cfgs = [c for c in args.config if c not in CONFIGS]
    if invalid_cfgs:
        parser.error(f"Unknown config(s): {invalid_cfgs}. Choices: {list(CONFIGS)}")

    print("Loading data (TEST split is never touched in this script) ...")
    train_df = _safe_load_split("train", args.backbone)
    print(f"  train  {len(train_df):>6} rows  buggy={int(train_df['label'].sum())}")
    valid_df = _safe_load_split("valid", args.backbone)
    print(f"  valid  {len(valid_df):>6} rows  buggy={int(valid_df['label'].sum())}")

    n_neg = int((train_df["label"] == 0).sum())
    n_pos = int((train_df["label"] == 1).sum())
    pos_weight = n_neg / n_pos
    print(f"  pos_weight={pos_weight:.2f}\n")

    best_params = _load_best_params()
    if best_params:
        already_tuned = [k for k in best_params if k != "untuned_defaults"]
        print(f"Loaded existing best_params.json — will merge. Already tuned: {already_tuned}\n")

    today = date.today().isoformat()
    untuned = [c for c in ALL_CLFS if c not in TUNABLE_CLFS]
    best_params["untuned_defaults"] = {
        "classifiers": untuned,
        "note": "Not tuned; train.py library defaults apply.",
    }

    for config in args.config:
        print(f"\n{'='*60}")
        print(f"Config {config}")
        print(f"{'='*60}")

        X_train_raw, y_train = get_Xy(train_df, config)
        X_valid_raw, y_valid = get_Xy(valid_df, config)

        # Scaler fit on TRAIN only — transform applied to both
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_valid = scaler.transform(X_valid_raw)

        print(f"  X_train {X_train.shape}  X_valid {X_valid.shape}")

        for clf_name in args.clf:
            print(f"\n  [{clf_name}]  {args.trials} trials ...")
            kwargs, best_f1 = _tune_one(
                clf_name, config,
                X_train, y_train, X_valid, y_valid,
                pos_weight, args.trials,
            )

            best_params.setdefault(clf_name, {})[config] = {
                "kwargs": kwargs,
                "val_f1": round(best_f1, 6),
                "n_trials": args.trials,
                "date": today,
            }
            print(f"  => val_f1={best_f1:.4f}  kwargs={kwargs}")
            _save_best_params(best_params)
            print(f"  Saved -> {BEST_PARAMS_PATH}")

    print(f"\nDone.")
    print(f"  Tuned this run  : {args.clf}")
    print(f"  Untuned (defaults): {untuned}")


if __name__ == "__main__":
    main()
