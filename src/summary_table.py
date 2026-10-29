"""
Best model per feature configuration, with the full metric set.

For each regime (default, tuned) and each config (A, B, C) the classifier with
the highest mean F1 (over seeds) is selected, and its mean test-set F1,
AUC-ROC, G-Mean, Precision, Recall and MCC are reported. Classifiers that were
not tuned in a given cell keep their default result in the tuned regime
(e.g. SVC on B and C), the same convention as in stats.py.

Outputs
    results/best_models.csv       one row per (regime, config)
    results/all_models_mean.csv   mean over seeds for every (regime, config, clf)

Usage:
    python src/summary_table.py
    python src/summary_table.py --by auc_roc      # select by AUC instead of F1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

RESULTS_DIR       = Path(__file__).parent.parent / "results"
RESULTS_CSV       = RESULTS_DIR / "results.csv"
RESULTS_TUNED_CSV = RESULTS_DIR / "results_tuned.csv"

METRICS = ["f1", "auc_roc", "gmean", "precision", "recall", "mcc"]
CONFIG_ORDER = ["A_metrics", "B_embeddings", "C_hybrid"]


def seed_means(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["backbone", "config", "clf"], as_index=False)[METRICS].mean()


def main(select_by: str) -> None:
    for path in (RESULTS_CSV, RESULTS_TUNED_CSV):
        if not path.exists():
            sys.exit(f"Missing {path}")

    default = seed_means(pd.read_csv(RESULTS_CSV))
    tuned   = seed_means(pd.read_csv(RESULTS_TUNED_CSV))

    # Untuned cells keep their default result in the tuned regime.
    key = ["backbone", "config", "clf"]
    missing = default.merge(tuned[key], on=key, how="left", indicator=True)
    carried = missing[missing["_merge"] == "left_only"].drop(columns="_merge")
    tuned = pd.concat([tuned, carried], ignore_index=True)

    default["regime"] = "default"
    tuned["regime"]   = "tuned"
    both = pd.concat([default, tuned], ignore_index=True)
    both.to_csv(RESULTS_DIR / "all_models_mean.csv", index=False, float_format="%.4f")

    best = (
        both.sort_values(select_by, ascending=False)
        .groupby(["backbone", "regime", "config"], as_index=False)
        .head(1)
    )
    best["config"] = pd.Categorical(best["config"], CONFIG_ORDER, ordered=True)
    best = best.sort_values(["backbone", "regime", "config"])
    cols = ["backbone", "regime", "config", "clf"] + METRICS
    best = best[cols]
    best.to_csv(RESULTS_DIR / "best_models.csv", index=False, float_format="%.4f")

    print(f"\nBest classifier per configuration (selected by mean {select_by}):\n")
    print(best.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {RESULTS_DIR / 'best_models.csv'}\n-> {RESULTS_DIR / 'all_models_mean.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--by", default="f1", choices=METRICS)
    main(parser.parse_args().by)
