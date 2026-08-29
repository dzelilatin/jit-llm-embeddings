"""
Statistical comparison of feature configurations on per-project F1.

For each backbone × comparison pair (A vs C, B vs C, A vs B):
  1. Average F1 across seeds and classifiers per project
     (reduces the 21-project × N-clf × 3-seed cube to 21 paired observations)
  2. Wilcoxon signed-rank test (two-sided)
  3. Holm-Bonferroni correction across the full comparison family
  4. Cliff's delta with magnitude labels

Output: results/stats_table.tex  (booktabs LaTeX table)

Usage:
    python src/stats.py
    python src/stats.py --alpha 0.05
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS_DIR     = Path(__file__).parent.parent / "results"
PER_PROJECT_CSV = RESULTS_DIR / "per_project.csv"
STATS_TEX       = RESULTS_DIR / "stats_table.tex"

# Comparison pairs: (config_A, config_B) — A is "left", B is "right"
COMPARISONS = [
    ("A_metrics",    "C_hybrid"),
    ("B_embeddings", "C_hybrid"),
    ("A_metrics",    "B_embeddings"),
]

COMP_LABEL = {
    ("A_metrics",    "C_hybrid"):      r"A vs C",
    ("B_embeddings", "C_hybrid"):      r"B vs C",
    ("A_metrics",    "B_embeddings"):  r"A vs B",
}

# Cliff's delta magnitude thresholds (Romano et al.)
_CLIFF_THRESHOLDS = [(0.147, "negligible"), (0.330, "small"), (0.474, "medium")]


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def cliff_delta(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cliff's delta for two paired samples of equal length.
    d = (# pairs where a_i > b_i  −  # pairs where a_i < b_i) / n
    Range: [−1, 1].  Positive means a tends to be larger.
    """
    n = len(a)
    assert n == len(b) and n > 0
    wins   = np.sum(a > b)
    losses = np.sum(a < b)
    return float(wins - losses) / n


def cliff_magnitude(d: float) -> str:
    abs_d = abs(d)
    for threshold, label in _CLIFF_THRESHOLDS:
        if abs_d < threshold:
            return label
    return "large"


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """
    Holm-Bonferroni step-down procedure.
    Returns adjusted p-values in the same order as the input.
    """
    k = len(p_values)
    order = sorted(range(k), key=lambda i: p_values[i])
    adjusted = [0.0] * k
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (k - rank) * p_values[idx])
        running_max = max(running_max, adj)   # monotonicity
        adjusted[idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(alpha: float = 0.05) -> None:
    if not PER_PROJECT_CSV.exists():
        sys.exit(
            f"Missing {PER_PROJECT_CSV}\n"
            f"  Run: python src/train.py --backbone codebert"
        )

    df = pd.read_csv(PER_PROJECT_CSV)

    # Safety: drop any accidental smoke rows that contain a 'smoke' column
    if "smoke" in df.columns:
        n_before = len(df)
        df = df[df["smoke"].isna() | (df["smoke"] == False)]  # noqa: E712
        dropped = n_before - len(df)
        if dropped:
            print(f"  [warn] dropped {dropped} smoke rows from per_project.csv")

    # Average F1 over seeds, then over classifiers → one value per
    # (backbone, config, project).  This gives 21 paired observations per test.
    per_proj = (
        df.groupby(["backbone", "config", "clf", "project"])["f1"]
        .mean()                                    # average over seeds
        .groupby(level=["backbone", "config", "project"])
        .mean()                                    # average over classifiers
        .reset_index()
    )

    backbones = sorted(per_proj["backbone"].unique())
    raw_rows: list[dict] = []

    for backbone in backbones:
        bdf = per_proj[per_proj["backbone"] == backbone].set_index(
            ["config", "project"]
        )["f1"]

        for cfg_a, cfg_b in COMPARISONS:
            if cfg_a not in bdf.index.get_level_values("config"):
                print(f"  [skip] {backbone}: config '{cfg_a}' not in data")
                continue
            if cfg_b not in bdf.index.get_level_values("config"):
                print(f"  [skip] {backbone}: config '{cfg_b}' not in data")
                continue

            a_series = bdf.loc[cfg_a]
            b_series = bdf.loc[cfg_b]
            common   = a_series.index.intersection(b_series.index)

            if len(common) < 4:
                print(f"  [skip] {backbone} {cfg_a} vs {cfg_b}: "
                      f"only {len(common)} projects — need ≥4 for Wilcoxon")
                continue

            a_arr = a_series.loc[common].values
            b_arr = b_series.loc[common].values
            diff  = a_arr - b_arr

            if np.all(diff == 0):
                print(f"  [skip] {backbone} {cfg_a} vs {cfg_b}: all differences zero")
                continue

            stat, p_val = wilcoxon(a_arr, b_arr, alternative="two-sided")
            d = cliff_delta(a_arr, b_arr)

            raw_rows.append({
                "backbone":   backbone,
                "comp_key":   (cfg_a, cfg_b),
                "comp_label": COMP_LABEL[(cfg_a, cfg_b)],
                "n":          len(common),
                "W":          stat,
                "p":          p_val,
                "d":          d,
                "magnitude":  cliff_magnitude(d),
            })

    if not raw_rows:
        sys.exit("No valid comparisons found — check that per_project.csv has "
                 "results for at least two configs and 4+ projects.")

    # Holm-Bonferroni across the entire family
    adj_p = holm_bonferroni([r["p"] for r in raw_rows])
    for i, row in enumerate(raw_rows):
        row["p_hb"]  = adj_p[i]
        row["sig"]   = row["p_hb"] < alpha

    # Console summary
    print(f"\nStatistical tests  (alpha={alpha}, Holm-Bonferroni corrected)\n")
    header = f"{'Backbone':15s} {'Comp':8s} {'n':>4} {'W':>8} {'p':>8} "           \
             f"{'p_HB':>8} {'Sig':>4} {'delta':>7} {'mag'}"
    print(header)
    print("-" * len(header))
    for r in raw_rows:
        sig_str = "*" if r["sig"] else " "
        print(f"{r['backbone']:15s} {r['comp_label']:8s} {r['n']:>4d} "
              f"{r['W']:>8.1f} {r['p']:>8.4f} {r['p_hb']:>8.4f} "
              f"{sig_str:>4} {r['d']:>+7.3f} {r['magnitude']}")

    # LaTeX table
    _write_latex(raw_rows, alpha)
    print(f"\nLaTeX table → {STATS_TEX}")


def _fmt_p(p: float) -> str:
    """Format p-value: scientific below 0.001, otherwise 3 decimal places."""
    if p < 0.001:
        return f"${p:.2e}$".replace("e-0", r"{\times}10^{-").replace("e-", r"{\times}10^{-") + "}"
    return f"{p:.3f}"


def _write_latex(rows: list[dict], alpha: float) -> None:
    sig_sym  = r"\checkmark"
    nsig_sym = r"--"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Wilcoxon signed-rank tests on per-project F\textsubscript{1} "
        r"(two-sided, Holm--Bonferroni corrected, $\alpha=" + f"{alpha}" + r"$). "
        r"F\textsubscript{1} averaged over seeds and classifiers per project. "
        r"Cliff's $\delta$: n\,=\,negligible ($<$0.147), s\,=\,small, "
        r"m\,=\,medium, l\,=\,large ($\geq$0.474).}",
        r"\label{tab:wilcoxon}",
        r"\begin{tabular}{llrrrrcc}",
        r"\toprule",
        r"Backbone & Comp. & $n$ & $W$ & $p$ & $p_\text{HB}$ "
        r"& Sig. & $\delta$ (mag.) \\",
        r"\midrule",
    ]

    prev_backbone = None
    for r in rows:
        if r["backbone"] != prev_backbone and prev_backbone is not None:
            lines.append(r"\midrule")
        prev_backbone = r["backbone"]

        sig_cell  = sig_sym if r["sig"] else nsig_sym
        mag_short = r["magnitude"][0]   # n / s / m / l
        delta_str = f"${r['d']:+.3f}$ ({mag_short})"
        backbone_cell = r["backbone"] if r == rows[0] or r["backbone"] != rows[rows.index(r)-1]["backbone"] else ""

        lines.append(
            f"{r['backbone']} & {r['comp_label']} & {r['n']} & "
            f"{r['W']:.1f} & {_fmt_p(r['p'])} & {_fmt_p(r['p_hb'])} & "
            f"{sig_cell} & {delta_str} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    STATS_TEX.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    main(alpha=args.alpha)
