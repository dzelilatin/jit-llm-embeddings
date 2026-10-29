"""
Statistical comparison of feature configurations on per-project F1.

For each backbone x regime x comparison pair (A vs C, B vs C, A vs B):
  1. Average F1 across seeds and classifiers per project
     (reduces the 21-project x N-clf x 3-seed cube to 21 paired observations)
     or, with --clf, use a single classifier (robustness check).
  2. Two-sided Wilcoxon signed-rank test. The p-value is EXACT (permutation
     distribution of the signed-rank sum with mid-ranks for ties; zero
     differences are dropped, as in scipy's default 'wilcox' zero method).
  3. Holm-Bonferroni correction across the three comparisons of each regime.
  4. Cliff's delta (paired variant) with magnitude labels, and the number of
     projects on which the right-hand configuration has the higher F1.

Regimes
  default : results from per_project.csv
  tuned   : results from per_project_tuned.csv. The tuned run skipped some
            (classifier, config) cells (SVC on B and C); those cells are filled
            with the default-regime values, i.e. a classifier that was not tuned
            keeps its default result. The number of carried-over rows is printed.

Output: results/stats_table.tex            (all classifiers, both regimes)
        results/stats_table_<clf>.tex      (with --clf <clf>)

Usage:
    python src/stats.py
    python src/stats.py --clf LightGBM
    python src/stats.py --regime default
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR     = Path(__file__).parent.parent / "results"
PER_PROJECT_CSV = RESULTS_DIR / "per_project.csv"
PER_PROJECT_TUNED_CSV = RESULTS_DIR / "per_project_tuned.csv"

KEY = ["backbone", "config", "clf", "seed", "project"]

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

_TIE_TOL = 1e-12


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def wilcoxon_exact(a, b) -> tuple[float, float, int]:
    """
    Two-sided Wilcoxon signed-rank test with an exact p-value.

    Zero differences are dropped. Tied |differences| get mid-ranks; the null
    distribution of the rank sum is then enumerated exactly by dynamic
    programming over the (doubled, hence integer) ranks.

    Returns (W, p, n_nonzero) where W = min(W+, W-).
    """
    d = [float(x) - float(y) for x, y in zip(a, b)]
    d = [x for x in d if abs(x) > _TIE_TOL]
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0

    abs_sorted = sorted(abs(x) for x in d)
    ranks2: list[int] = [0] * n          # 2 * mid-rank of the i-th smallest |d|
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j + 1] - abs_sorted[i]) <= _TIE_TOL:
            j += 1
        for k in range(i, j + 1):
            ranks2[k] = i + j + 2        # = 2 * mean(i+1 .. j+1)
        i = j + 1

    r2 = []
    for x in d:
        k = next(t for t in range(n) if abs(abs(x) - abs_sorted[t]) <= _TIE_TOL)
        r2.append(ranks2[k])

    w_plus2  = sum(r for x, r in zip(d, r2) if x > 0)
    w_minus2 = sum(r2) - w_plus2
    w2       = min(w_plus2, w_minus2)

    total  = sum(r2)
    counts = [0] * (total + 1)
    counts[0] = 1
    for r in r2:
        for s in range(total, r - 1, -1):
            counts[s] += counts[s - r]
    p = min(1.0, 2.0 * sum(counts[: w2 + 1]) / 2 ** n)
    return w2 / 2.0, p, n


def cliff_delta(a: np.ndarray, b: np.ndarray) -> float:
    """
    Paired Cliff's delta: (# pairs with a_i > b_i  -  # pairs with a_i < b_i) / n.
    Range [-1, 1]; positive means a tends to be larger.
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
    """Holm-Bonferroni step-down; adjusted p-values in input order."""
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
# Data loading
# ---------------------------------------------------------------------------

def _drop_smoke(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "smoke" in df.columns:
        n_before = len(df)
        df = df[df["smoke"].isna() | (df["smoke"] == False)]  # noqa: E712
        dropped = n_before - len(df)
        if dropped:
            print(f"  [warn] dropped {dropped} smoke rows from {name}")
    return df


def load_regime(regime: str) -> pd.DataFrame:
    """Return the per-project rows of one regime (tuned fills gaps from default)."""
    if not PER_PROJECT_CSV.exists():
        sys.exit(f"Missing {PER_PROJECT_CSV}\n  Run: python src/train.py --backbone codebert")
    default = _drop_smoke(pd.read_csv(PER_PROJECT_CSV), PER_PROJECT_CSV.name)
    if regime == "default":
        return default

    if not PER_PROJECT_TUNED_CSV.exists():
        sys.exit(f"Missing {PER_PROJECT_TUNED_CSV}\n  Run: python src/train.py --tuned")
    tuned = _drop_smoke(pd.read_csv(PER_PROJECT_TUNED_CSV), PER_PROJECT_TUNED_CSV.name)

    merged = default.merge(tuned[KEY].drop_duplicates(), on=KEY, how="left", indicator=True)
    carried = merged[merged["_merge"] == "left_only"].drop(columns="_merge")
    if len(carried):
        cells = carried.groupby(["config", "clf"]).size().index.tolist()
        print(f"  [tuned] {len(carried)} per-project rows carried over from default "
              f"for untuned cells: {cells}")
    return pd.concat([tuned, carried], ignore_index=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def run_regime(df: pd.DataFrame, regime: str, clf: str | None, alpha: float) -> list[dict]:
    if clf is not None:
        df = df[df["clf"] == clf]
        if df.empty:
            sys.exit(f"Classifier '{clf}' not found in the {regime} data.")

    # Average F1 over seeds, then over classifiers -> one value per
    # (backbone, config, project): 21 paired observations per test.
    per_proj = (
        df.groupby(["backbone", "config", "clf", "project"])["f1"]
        .mean()
        .groupby(level=["backbone", "config", "project"])
        .mean()
        .reset_index()
    )

    rows: list[dict] = []
    for backbone in sorted(per_proj["backbone"].unique()):
        bdf = per_proj[per_proj["backbone"] == backbone].set_index(
            ["config", "project"]
        )["f1"]
        configs_present = set(bdf.index.get_level_values("config"))

        for cfg_a, cfg_b in COMPARISONS:
            if cfg_a not in configs_present or cfg_b not in configs_present:
                print(f"  [skip] {backbone} {regime}: {cfg_a} or {cfg_b} not in data")
                continue

            a_series, b_series = bdf.loc[cfg_a], bdf.loc[cfg_b]
            common = a_series.index.intersection(b_series.index)
            if len(common) < 4:
                print(f"  [skip] {backbone} {regime} {cfg_a} vs {cfg_b}: "
                      f"only {len(common)} projects, need >=4")
                continue

            a_arr = a_series.loc[common].values
            b_arr = b_series.loc[common].values
            if np.all(np.abs(a_arr - b_arr) <= _TIE_TOL):
                print(f"  [skip] {backbone} {regime} {cfg_a} vs {cfg_b}: all differences zero")
                continue

            w, p_val, _ = wilcoxon_exact(a_arr, b_arr)
            d = cliff_delta(a_arr, b_arr)
            rows.append({
                "backbone":   backbone,
                "regime":     regime,
                "comp_label": COMP_LABEL[(cfg_a, cfg_b)],
                "n":          len(common),
                "W":          w,
                "p":          p_val,
                "d":          d,
                "magnitude":  cliff_magnitude(d),
                "won":        int(np.sum(b_arr > a_arr)),   # right-hand config wins
            })

    # Holm-Bonferroni within this regime's family of comparisons
    adj = holm_bonferroni([r["p"] for r in rows]) if rows else []
    for r, p_hb in zip(rows, adj):
        r["p_hb"] = p_hb
        r["sig"]  = p_hb < alpha
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    """Scientific notation below 0.001, otherwise three decimals. Valid LaTeX."""
    if p < 0.001:
        mantissa, exponent = f"{p:.2e}".split("e")
        return rf"${mantissa}{{\times}}10^{{{int(exponent)}}}$"
    return f"{p:.3f}"


def _print_console(rows: list[dict], alpha: float, label: str) -> None:
    print(f"\nWilcoxon signed-rank (exact p), {label}, alpha={alpha}, Holm-Bonferroni within regime\n")
    header = (f"{'Backbone':10s} {'Regime':8s} {'Comp':6s} {'n':>3} {'W':>6} {'p':>10} "
              f"{'p_HB':>10} {'Sig':>4} {'delta':>7} {'mag':>10} {'right wins':>10}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['backbone']:10s} {r['regime']:8s} {r['comp_label']:6s} {r['n']:>3d} "
              f"{r['W']:>6.1f} {r['p']:>10.2e} {r['p_hb']:>10.2e} "
              f"{'*' if r['sig'] else ' ':>4} {r['d']:>+7.3f} {r['magnitude']:>10} "
              f"{r['won']:>7d}/{r['n']}")


def _write_latex(rows: list[dict], alpha: float, path: Path, clf: str | None) -> None:
    scope = (f"{clf} only" if clf else "F\\textsubscript{1} averaged over seeds and classifiers")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Wilcoxon signed-rank tests on per-project F\textsubscript{1} "
        r"(two-sided, exact $p$, Holm--Bonferroni corrected within each regime, "
        r"$\alpha=" + f"{alpha}" + r"$). " + scope + r". "
        r"Classifiers not tuned in a given cell keep their default result in the tuned regime. "
        r"Won\,=\,projects on which the right-hand configuration has the higher "
        r"F\textsubscript{1}. Cliff's $\delta$: n\,=\,negligible ($<$0.147), "
        r"s\,=\,small, m\,=\,medium, l\,=\,large ($\geq$0.474).}",
        r"\label{tab:wilcoxon}",
        r"\begin{tabular}{lllrrrrccc}",
        r"\toprule",
        r"Backbone & Regime & Comp. & $n$ & $W$ & $p$ & $p_\text{HB}$ "
        r"& Sig. & $\delta$ (mag.) & Won \\",
        r"\midrule",
    ]

    prev = None
    for r in rows:
        key = (r["backbone"], r["regime"])
        if prev is not None and key != prev:
            lines.append(r"\midrule")
        prev = key
        sig_cell  = r"\checkmark" if r["sig"] else r"--"
        delta_str = f"${r['d']:+.3f}$ ({r['magnitude'][0]})"
        lines.append(
            f"{r['backbone']} & {r['regime']} & {r['comp_label']} & {r['n']} & "
            f"{r['W']:.1f} & {_fmt_p(r['p'])} & {_fmt_p(r['p_hb'])} & "
            f"{sig_cell} & {delta_str} & {r['won']}/{r['n']} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def main(alpha: float, regime: str, clf: str | None) -> None:
    regimes = ["default", "tuned"] if regime == "both" else [regime]
    all_rows: list[dict] = []
    for reg in regimes:
        print(f"\nLoading {reg} regime ...")
        all_rows += run_regime(load_regime(reg), reg, clf, alpha)

    if not all_rows:
        sys.exit("No valid comparisons found.")

    label = clf if clf else "all classifiers"
    _print_console(all_rows, alpha, label)

    out = RESULTS_DIR / (f"stats_table_{clf}.tex" if clf else "stats_table.tex")
    _write_latex(all_rows, alpha, out, clf)
    print(f"\nLaTeX table -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--regime", choices=["default", "tuned", "both"], default="both")
    parser.add_argument("--clf", default=None,
                        help="restrict to one classifier, e.g. LightGBM (robustness check)")
    args = parser.parse_args()
    main(alpha=args.alpha, regime=args.regime, clf=args.clf)
