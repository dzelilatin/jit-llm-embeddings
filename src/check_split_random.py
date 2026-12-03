"""
Simulate a random split and measure how many test commits would predate the
training maximum, as a reference for check_split.py.

For each project, the train/test sizes of the published chronological split are
kept, but the commits are assigned to train and test at random (drawn from the
project's train + valid + test commits). The statistic is the same as in
check_split.py: the fraction of test commits whose author timestamp is earlier
than the latest training commit of the same project, pooled over projects.

Under a chronological split this fraction is small (2.9% for the published
split); under a random split it is close to 1, because the training maximum
then lies near the project's overall latest commit.

Read-only on the data; fixed random seed.

Usage:
    python src/check_split_random.py
    python src/check_split_random.py --reps 100 --seed 0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_features


def main(reps: int, seed: int) -> None:
    splits = {s: load_features(s) for s in ("train", "valid", "test")}
    allc = pd.concat(splits.values(), ignore_index=True)
    allc["t"] = pd.to_numeric(allc["author_date_unix_timestamp"], errors="coerce")

    n_train = splits["train"].groupby("project").size()
    n_test = splits["test"].groupby("project").size()
    projects = [p for p in sorted(n_train.index) if p in n_test.index]
    times = {p: allc.loc[allc["project"] == p, "t"].dropna().to_numpy() for p in projects}

    rng = np.random.default_rng(seed)
    fractions = []
    for _ in range(reps):
        before = total = 0
        for p in projects:
            t = times[p]
            idx = rng.permutation(len(t))
            train_max = t[idx[: n_train[p]]].max()
            test_t = t[idx[n_train[p] : n_train[p] + n_test[p]]]
            before += int((test_t < train_max).sum())
            total += len(test_t)
        fractions.append(before / total)

    f = np.array(fractions)
    print(f"Projects                         : {len(projects)}")
    print(f"Random splits                    : {reps} (seed {seed})")
    print(f"Test commits predating train max : mean {f.mean():.1%}  "
          f"(min {f.min():.1%}, max {f.max():.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.reps, args.seed)
