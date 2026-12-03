"""
Verify the temporal integrity of the JIT-Defects4J published split.

Reproduces the figures reported in Section VII (Internal validity) of the paper:
for each project, compare the author timestamps of test commits against the
latest training commit of that same project.

A chronological split should leave few or no test commits predating the
training maximum. Author dates diverge from commit dates under rebasing,
cherry-picking, and externally contributed patches, so a small residual is
expected; under a random split nearly all (about 99.8% in a simulation with the
same per-project split sizes) of each project's test commits would predate the
training maximum. The random-split figure is reproduced by
src/check_split_random.py.

Usage:
    python src/check_split.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_features


def main() -> None:
    splits = {s: load_features(s) for s in ("train", "valid", "test")}
    for s, df in splits.items():
        df["t"] = pd.to_numeric(df["author_date_unix_timestamp"], errors="coerce")

    train, test = splits["train"], splits["test"]

    rows = []
    for project in sorted(train["project"].unique()):
        train_max = train.loc[train["project"] == project, "t"].max()
        proj_test = test.loc[test["project"] == project, "t"]
        if len(proj_test) == 0 or pd.isna(train_max):
            continue
        n_before = int((proj_test < train_max).sum())
        rows.append(
            {
                "project": project,
                "n_test": len(proj_test),
                "n_before_train_max": n_before,
                "fraction": round(n_before / len(proj_test), 4),
            }
        )

    report = pd.DataFrame(rows).sort_values("fraction", ascending=False)
    print(report.to_string(index=False))

    total_test = report["n_test"].sum()
    total_before = report["n_before_train_max"].sum()
    clean = int((report["fraction"] == 0).sum())

    print()
    print(f"Projects with perfect separation : {clean} / {len(report)}")
    print(f"Test commits predating train max : {total_before} / {total_test} "
          f"({total_before / total_test:.1%})")


if __name__ == "__main__":
    main()
