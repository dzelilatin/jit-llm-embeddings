"""
Publication figures: mean F1 per classifier, 3 bars per group (configs A/B/C).

Two files are produced:
  fig_f1_by_config.pdf    — single panel, default hyperparameters (3.5 × 2.6 in)
  fig_f1_both_regimes.pdf — two panels side by side, default vs tuned (7.16 × 2.8 in)

For the tuned panel, SVC in B_embeddings and C_hybrid falls back to default values
because SVC was not included in the hyperparameter search for those configs.

x-axis  : 11 classifiers, sorted descending by tuned hybrid (C) F1
bars    : one per config — A metrics (blue), B embeddings (orange), C hybrid (red)
legend  : 3 entries, shared across panels
labels  : rotated 45°, right-aligned, fontsize 6
no title: caption goes in the LaTeX source

Usage:
    python src/figures.py
    python src/figures.py --backbone codebert
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR       = Path(__file__).parent.parent / "results"
RESULTS_CSV       = RESULTS_DIR / "results.csv"
RESULTS_TUNED_CSV = RESULTS_DIR / "results_tuned.csv"
FIG_PATH          = RESULTS_DIR / "fig_f1_by_config.pdf"
FIG_BOTH_PATH     = RESULTS_DIR / "fig_f1_both_regimes.pdf"

CLF_ORDER = [
    "LogReg", "GaussianNB", "DecisionTree", "KNN", "SVC",
    "RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "MLP",
]
CLF_SHORT = {
    "LogReg":           "LR",
    "GaussianNB":       "NB",
    "DecisionTree":     "DT",
    "KNN":              "KNN",
    "SVC":              "SVC",
    "RandomForest":     "RF",
    "AdaBoost":         "Ada",
    "GradientBoosting": "GB",
    "XGBoost":          "XGB",
    "LightGBM":         "LGBM",
    "MLP":              "MLP",
}

CONFIGS = ["A_metrics", "B_embeddings", "C_hybrid"]
CONFIG_LABELS = {
    "A_metrics":    "A: metrics",
    "B_embeddings": "B: embeddings",
    "C_hybrid":     "C: hybrid",
}
CONFIG_COLORS = {
    "A_metrics":    "#4477AA",   # blue
    "B_embeddings": "#EE7733",   # orange
    "C_hybrid":     "#CC3311",   # red
}


def _load_agg(csv_path: Path, backbone_filter: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "smoke" in df.columns:
        df = df[df["smoke"].isna() | (df["smoke"] == False)]  # noqa: E712
    if backbone_filter is not None:
        df = df[df["backbone"] == backbone_filter]
    return (
        df.groupby(["config", "clf"])["f1"]
        .mean()
        .unstack("config")
        .reindex(columns=CONFIGS)
    )


def main(backbone_filter: str | None = None) -> None:
    if not RESULTS_CSV.exists():
        sys.exit(
            f"Missing {RESULTS_CSV}\n"
            f"  Run: python src/train.py --backbone codebert"
        )

    df = pd.read_csv(RESULTS_CSV)

    # Drop any smoke rows that might have leaked in
    if "smoke" in df.columns:
        n_before = len(df)
        df = df[df["smoke"].isna() | (df["smoke"] == False)]  # noqa: E712
        if len(df) < n_before:
            print(f"  [warn] dropped {n_before - len(df)} smoke rows")

    if backbone_filter is not None:
        df = df[df["backbone"] == backbone_filter]
        if df.empty:
            sys.exit(f"No rows for backbone='{backbone_filter}' in {RESULTS_CSV}")

    # Mean F1 per (config, clf) — averaged over seeds and backbones
    agg = (
        df.groupby(["config", "clf"])["f1"]
        .mean()
        .unstack("config")          # rows = clf, cols = config
        .reindex(columns=CONFIGS)   # ensure canonical column order
    )

    # Sort classifiers descending by C_hybrid F1; fall back to 0 if missing
    sort_key = agg.get("C_hybrid", pd.Series(0, index=agg.index))
    agg = agg.loc[sort_key.sort_values(ascending=False).index]

    # Keep only classifiers present in data, in canonical CLF_ORDER as tiebreak
    present = [c for c in agg.index if c in CLF_SHORT]
    agg = agg.loc[present]

    if agg.empty:
        sys.exit("No classifier results found in results.csv")

    n_clfs   = len(present)
    n_groups = len(CONFIGS)
    x        = np.arange(n_clfs)

    bar_width   = 0.75 / n_groups   # three bars share 75% of each x-unit
    offsets     = np.array([-1, 0, 1]) * bar_width

    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    for j, cfg in enumerate(CONFIGS):
        vals = agg[cfg].fillna(0).values if cfg in agg.columns else np.zeros(n_clfs)
        ax.bar(
            x + offsets[j],
            vals,
            width=bar_width * 0.92,
            color=CONFIG_COLORS[cfg],
            label=CONFIG_LABELS[cfg],
            edgecolor="white",
            linewidth=0.3,
        )

    # x-axis: abbreviated clf names, 45° rotated, right-aligned
    ax.set_xticks(x)
    ax.set_xticklabels(
        [CLF_SHORT[c] for c in present],
        rotation=45, ha="right", fontsize=6,
    )

    ax.set_ylabel("Mean F1", fontsize=7)
    ax.set_ylim(0, min(1.0, agg.values[~np.isnan(agg.values)].max() * 1.18))
    ax.tick_params(axis="y", labelsize=6)
    ax.tick_params(axis="x", length=0)   # suppress x tick marks; labels carry it
    ax.yaxis.grid(True, linewidth=0.4, color="0.88")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(
        fontsize=6,
        loc="upper right",
        framealpha=0.85,
        edgecolor="0.8",
        handlelength=1.0,
        handleheight=0.8,
        borderpad=0.5,
    )

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {FIG_PATH}")
    _print_table(agg)


def make_both_regimes(backbone_filter: str | None = None) -> None:
    for path in (RESULTS_CSV, RESULTS_TUNED_CSV):
        if not path.exists():
            sys.exit(f"Missing {path}")

    agg_def   = _load_agg(RESULTS_CSV, backbone_filter)
    agg_tuned = _load_agg(RESULTS_TUNED_CSV, backbone_filter)

    # SVC was not tuned for B_embeddings / C_hybrid → fill from default
    if "SVC" in agg_def.index:
        if "SVC" not in agg_tuned.index:
            agg_tuned.loc["SVC"] = float("nan")
        for cfg in ("B_embeddings", "C_hybrid"):
            if cfg in agg_def.columns:
                agg_tuned.loc["SVC", cfg] = agg_def.loc["SVC", cfg]

    # x-axis order: sort by tuned C_hybrid F1, restrict to known classifiers
    sort_key  = agg_tuned.get("C_hybrid", pd.Series(0.0, index=agg_tuned.index))
    clf_order = [c for c in sort_key.sort_values(ascending=False).index if c in CLF_SHORT]

    agg_def   = agg_def.reindex(clf_order)
    agg_tuned = agg_tuned.reindex(clf_order)

    n_clfs    = len(clf_order)
    x         = np.arange(n_clfs)
    bar_width  = 0.75 / len(CONFIGS)
    offsets    = np.array([-1, 0, 1]) * bar_width

    # Shared y-axis ceiling across both panels
    all_vals = np.concatenate([
        agg_def.values[~np.isnan(agg_def.values)],
        agg_tuned.values[~np.isnan(agg_tuned.values)],
    ])
    y_max = min(1.0, all_vals.max() * 1.18)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True)

    legend_handles: list = []
    legend_labels:  list = []

    for panel_idx, (ax, agg, title) in enumerate([
        (ax_l, agg_def,   "Default hyperparameters"),
        (ax_r, agg_tuned, "Tuned hyperparameters"),
    ]):
        for j, cfg in enumerate(CONFIGS):
            vals = agg[cfg].fillna(0).values if cfg in agg.columns else np.zeros(n_clfs)
            bars = ax.bar(
                x + offsets[j],
                vals,
                width=bar_width * 0.92,
                color=CONFIG_COLORS[cfg],
                edgecolor="white",
                linewidth=0.3,
            )
            if panel_idx == 0:
                legend_handles.append(bars[0])
                legend_labels.append(CONFIG_LABELS[cfg])

        ax.set_xticks(x)
        ax.set_xticklabels(
            [CLF_SHORT[c] for c in clf_order],
            rotation=45, ha="right", fontsize=6,
        )
        ax.tick_params(axis="y", labelsize=6)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, linewidth=0.4, color="0.88")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=7)

    ax_l.set_ylabel("Mean F1", fontsize=7)
    ax_l.set_ylim(0, y_max)   # sharey=True propagates to ax_r

    # Single shared legend, placed in the right panel
    ax_r.legend(
        legend_handles,
        legend_labels,
        fontsize=6,
        loc="upper right",
        framealpha=0.85,
        edgecolor="0.8",
        handlelength=1.0,
        handleheight=0.8,
        borderpad=0.5,
    )

    fig.tight_layout()
    fig.savefig(FIG_BOTH_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {FIG_BOTH_PATH}")


def _print_table(agg: pd.DataFrame) -> None:
    col_w = 13
    header = f"{'Classifier':20s}" + "".join(
        f"{CONFIG_LABELS[c]:>{col_w}}" for c in CONFIGS
    )
    print("\n" + header)
    print("─" * len(header))
    for clf in agg.index:
        row = f"{clf:20s}"
        for cfg in CONFIGS:
            v = agg.loc[clf, cfg] if cfg in agg.columns else float("nan")
            row += f"{v:>{col_w}.4f}" if not np.isnan(v) else f"{'n/a':>{col_w}}"
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default=None)
    args = parser.parse_args()
    main(backbone_filter=args.backbone)
    make_both_regimes(backbone_filter=args.backbone)
