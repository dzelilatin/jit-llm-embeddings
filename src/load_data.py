"""
Load JIT-Fine replication package pickle files and return clean DataFrames.

changes_*.pkl  -> list of 4 parallel lists:
    [0] commit_hash (str, 40-char SHA)
    [1] label       (float, 0.0 / 1.0)
    [2] msg         (str, commit message)
    [3] code        (dict with keys 'added_code', 'removed_code' — each a set of lines)
    NOTE: added_code/removed_code sets are sorted on load to guarantee a
    deterministic iteration order regardless of Python hash randomization.

features_*.pkl -> pandas DataFrame, 25 cols:
    identity : project, parent_hashes, commit_hash, author_name, author_email,
               author_date, author_date_unix_timestamp, commit_message
    14 JIT   : la, ld, nf, ns, nd, entropy, ndev, lt, nuc, age, exp, rexp,
               sexp, fix  ('fileschanged' is a path-string, not numeric; 'fix'
               is bool->int; all others cast to numeric)
    other    : classification
    label    : is_buggy_commit (float64)
"""

import pickle
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data" / "jitfine"

SPLITS = ("train", "valid", "test")

# 'fileschanged' is a raw file-path string (not numeric); the count is 'nf'.
# 'fix' is a boolean purpose-dimension metric from Kamei et al.; cast to int.
JIT_METRICS = [
    "la", "ld", "nf", "ns", "nd",
    "entropy", "ndev", "lt", "nuc", "age", "exp", "rexp", "sexp", "fix",
]


def load_changes(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"changes_{split}.pkl"
    with open(path, "rb") as f:
        raw = pickle.load(f)
    ids, labels, msgs, code_dicts = raw
    df = pd.DataFrame({
        "commit_hash": ids,
        "label": [float(l) for l in labels],
        "msg": msgs,
        # Sort sets to guarantee byte-identical strings across processes/runs
        # regardless of Python's hash randomization (PYTHONHASHSEED).
        "added_code": [sorted(d.get("added_code", set())) for d in code_dicts],
        "removed_code": [sorted(d.get("removed_code", set())) for d in code_dicts],
    })
    return df


def load_features(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"features_{split}.pkl"
    with open(path, "rb") as f:
        df = pickle.load(f)
    df = df.rename(columns={"is_buggy_commit": "label"})
    numeric_cols = [c for c in JIT_METRICS if c != "fix"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "fix" in df.columns:
        df["fix"] = df["fix"].astype(bool).astype(int)
    return df


def diff_text(row: pd.Series) -> str:
    """Canonical diff string for a changes row. Stable across processes."""
    return (
        "[ADD] " + "\n".join(row["added_code"])
        + " [DEL] " + "\n".join(row["removed_code"])
    )


def load_all() -> dict[str, dict[str, pd.DataFrame]]:
    data: dict[str, dict[str, pd.DataFrame]] = {}
    for split in SPLITS:
        data[split] = {
            "changes": load_changes(split),
            "features": load_features(split),
        }
    return data


def _print_stats(data: dict[str, dict[str, pd.DataFrame]]) -> None:
    print("=" * 60)
    print("changes_*.pkl  (4 parallel lists -> DataFrame)")
    print("=" * 60)
    splits = list(data.keys())
    ch0 = data[splits[0]]["changes"]
    print(f"  columns: {list(ch0.columns)}")
    print(f"  added_code elem type:   {type(next(iter(ch0['added_code'].iloc[0])))}")
    print()
    for split in SPLITS:
        ch = data[split]["changes"]
        pos = int(ch["label"].sum())
        print(f"  {split:6s}  {len(ch):>6} commits  "
              f"buggy={pos} ({pos/len(ch):.3f})  "
              f"msg_len_median={ch['msg'].str.len().median():.0f} chars")

    print()
    print("=" * 60)
    print("features_*.pkl  (DataFrame, 25 cols)")
    print("=" * 60)
    ft0 = data[splits[0]]["features"]
    print(f"  all columns ({len(ft0.columns)}): {list(ft0.columns)}")
    assert len(JIT_METRICS) == 14, f"Expected 14 JIT metrics, got {len(JIT_METRICS)}"
    print(f"  {len(JIT_METRICS)} JIT metric dtypes:\n    "
          + ", ".join(f"{c}:{ft0[c].dtype}" for c in JIT_METRICS if c in ft0.columns))
    print()
    for split in SPLITS:
        ft = data[split]["features"]
        pos = int(ft["label"].sum())
        projects = ft["project"].nunique()
        print(f"  {split:6s}  {len(ft):>6} rows  "
              f"buggy={pos} ({pos/len(ft):.3f})  "
              f"projects={projects}  "
              f"NaN in metrics={ft[JIT_METRICS].isna().any(axis=1).sum()}")

    print()
    print("=" * 60)
    print("Per-project breakdown (train)")
    print("=" * 60)
    ft_train = data["train"]["features"]
    gb = ft_train.groupby("project")["label"].agg(["count", "sum"])
    gb["pos_rate"] = gb["sum"] / gb["count"]
    gb.columns = ["total", "buggy", "pos_rate"]
    print(gb.to_string())

    print()
    print("=" * 60)
    print("Alignment check (commit_hash match between changes & features)")
    print("=" * 60)
    for split in SPLITS:
        ch_hashes = set(data[split]["changes"]["commit_hash"])
        ft_hashes = set(data[split]["features"]["commit_hash"])
        overlap = ch_hashes & ft_hashes
        print(f"  {split:6s}  changes={len(ch_hashes)}  features={len(ft_hashes)}  "
              f"overlap={len(overlap)}  "
              f"only_in_changes={len(ch_hashes - ft_hashes)}  "
              f"only_in_features={len(ft_hashes - ch_hashes)}")


if __name__ == "__main__":
    data = load_all()
    _print_stats(data)
