"""
Pre-flight cache verification. Run this before train.py.

For each backbone × split, checks:
  1. Both .npy and _hashes.npy files exist
  2. Row count matches the expected JIT-Fine split size
  3. Embedding shape is (N, 768) with dtype float32
  4. Hashes are unique (no duplicates)
  5. Hash set matches load_features(split)["commit_hash"] exactly
  6. No NaN values in the embeddings
  7. No all-zero rows (sign of a failed/truncated write)

Exit code 0 = all checks pass. Exit code 1 = any failure.

Usage:
    python src/check_cache.py
    python src/check_cache.py --backbone codebert
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_features

CACHE_DIR = Path(__file__).parent.parent / "cache"

BACKBONES = ["codebert", "graphcodebert"]

EXPECTED_ROWS = {
    "train": 16374,
    "valid":  5465,
    "test":   5480,
}
EXPECTED_DIM   = 768
EXPECTED_DTYPE = np.float32

# Column widths for the output table
_C = dict(backbone=14, split=6, rows=7, dim=5, dtype=8,
          unique=7, match=6, nan=5, zeros=6, status=6)


def _cache_paths(backbone: str, split: str) -> tuple[Path, Path]:
    emb    = CACHE_DIR / f"{backbone}_{split}.npy"
    hashes = CACHE_DIR / f"{backbone}_{split}_hashes.npy"
    return emb, hashes


def _header() -> str:
    h = (f"{'Backbone':{_C['backbone']}}"
         f"{'Split':{_C['split']}}"
         f"{'Rows':>{_C['rows']}}"
         f"{'Dim':>{_C['dim']}}"
         f"{'DType':{_C['dtype']}}"
         f"{'Unique':>{_C['unique']}}"
         f"{'Match':>{_C['match']}}"
         f"{'NaN':>{_C['nan']}}"
         f"{'Zeros':>{_C['zeros']}}"
         f"  {'Status'}")
    return h


def check_pair(
    backbone: str,
    split: str,
    feature_hashes: set[str],
) -> tuple[dict, bool]:
    """
    Run all checks for one (backbone, split).
    Returns (result_dict, passed).
    """
    emb_path, hash_path = _cache_paths(backbone, split)

    res = dict(
        backbone=backbone, split=split,
        rows="—", dim="—", dtype="—",
        unique="—", match="—", nan="—", zeros="—",
        status="", failures=[],
    )

    # 1. Files exist
    if not emb_path.exists() or not hash_path.exists():
        missing = []
        if not emb_path.exists():  missing.append(emb_path.name)
        if not hash_path.exists(): missing.append(hash_path.name)
        res["status"] = "MISSING"
        res["failures"].append(f"missing files: {', '.join(missing)}")
        return res, False

    # Load both arrays
    try:
        emb  = np.load(emb_path)
        harr = np.load(hash_path)
    except Exception as exc:
        res["status"] = "LOAD ERR"
        res["failures"].append(f"load failed: {exc}")
        return res, False

    passed = True

    # 2. Row count
    expected_n = EXPECTED_ROWS[split]
    res["rows"] = str(emb.shape[0])
    if emb.shape[0] != expected_n:
        res["failures"].append(
            f"rows {emb.shape[0]} != expected {expected_n}"
        )
        passed = False

    # Lengths of emb and harr must agree before further checks
    if emb.shape[0] != harr.shape[0]:
        res["failures"].append(
            f"emb rows ({emb.shape[0]}) != hash rows ({harr.shape[0]})"
        )
        passed = False
        res["status"] = "FAIL"
        return res, False

    # 3. Dimension and dtype
    dim_ok   = emb.ndim == 2 and emb.shape[1] == EXPECTED_DIM
    dtype_ok = emb.dtype == EXPECTED_DTYPE
    res["dim"]   = str(emb.shape[1]) if emb.ndim == 2 else f"ndim={emb.ndim}"
    res["dtype"] = str(emb.dtype)
    if not dim_ok:
        res["failures"].append(
            f"shape {emb.shape} — expected (N, {EXPECTED_DIM})"
        )
        passed = False
    if not dtype_ok:
        res["failures"].append(
            f"dtype {emb.dtype} — expected float32"
        )
        passed = False

    # 4. Hash uniqueness
    n_unique      = len(np.unique(harr))
    unique_ok     = n_unique == len(harr)
    res["unique"] = "YES" if unique_ok else f"NO ({n_unique})"
    if not unique_ok:
        res["failures"].append(
            f"{len(harr) - n_unique} duplicate hashes"
        )
        passed = False

    # 5. Hash set matches features
    cache_set = set(harr.tolist())
    match_ok  = cache_set == feature_hashes
    res["match"] = "YES" if match_ok else "NO"
    if not match_ok:
        only_cache = cache_set - feature_hashes
        only_feat  = feature_hashes - cache_set
        detail = []
        if only_cache: detail.append(f"{len(only_cache)} hashes only in cache")
        if only_feat:  detail.append(f"{len(only_feat)} hashes only in features")
        res["failures"].append("hash mismatch: " + "; ".join(detail))
        passed = False

    # 6. NaN check
    has_nan   = bool(np.isnan(emb).any())
    res["nan"] = "YES" if has_nan else "NO"
    if has_nan:
        n_nan_rows = int(np.isnan(emb).any(axis=1).sum())
        res["failures"].append(f"NaN in {n_nan_rows} rows")
        passed = False

    # 7. All-zero rows (sign of truncated write or embed bug)
    zero_mask  = ~emb.any(axis=1)   # True where the entire row is 0.0
    n_zero     = int(zero_mask.sum())
    zero_ok    = n_zero == 0
    res["zeros"] = str(n_zero) if not zero_ok else "0"
    if not zero_ok:
        res["failures"].append(f"{n_zero} all-zero rows")
        passed = False

    res["status"] = "PASS" if passed else "FAIL"
    return res, passed


def _fmt_row(r: dict) -> str:
    status_col = f"  \033[32m{r['status']}\033[0m" if r["status"] == "PASS" \
                 else f"  \033[31m{r['status']}\033[0m"
    return (
        f"{r['backbone']:{_C['backbone']}}"
        f"{r['split']:{_C['split']}}"
        f"{r['rows']:>{_C['rows']}}"
        f"{r['dim']:>{_C['dim']}}"
        f"{r['dtype']:{_C['dtype']}}"
        f"{r['unique']:>{_C['unique']}}"
        f"{r['match']:>{_C['match']}}"
        f"{r['nan']:>{_C['nan']}}"
        f"{r['zeros']:>{_C['zeros']}}"
        + status_col
    )


def main(backbones: list[str]) -> None:
    if not CACHE_DIR.exists():
        sys.exit(f"Cache directory not found: {CACHE_DIR}\n"
                 "  Unzip your Colab output into cache/ and re-run.")

    # Load feature hashes once per split (shared across backbones)
    print("Loading feature commit_hashes for comparison...")
    feature_hashes: dict[str, set[str]] = {}
    for split in EXPECTED_ROWS:
        try:
            feat_df = load_features(split)
            feature_hashes[split] = set(feat_df["commit_hash"].tolist())
            print(f"  {split:6s}  {len(feature_hashes[split])} commits")
        except Exception as exc:
            sys.exit(f"Failed to load features for split '{split}': {exc}")

    print()
    header = _header()
    sep    = "─" * len(header)
    print(header)
    print(sep)

    all_passed = True
    failure_details: list[str] = []

    for backbone in backbones:
        for split in EXPECTED_ROWS:
            res, ok = check_pair(backbone, split, feature_hashes[split])
            print(_fmt_row(res))
            if not ok:
                all_passed = False
                for msg in res["failures"]:
                    failure_details.append(
                        f"  [{backbone}/{split}] {msg}"
                    )
        print(sep)

    print()
    if all_passed:
        print("\033[32m✓ All checks passed — safe to run train.py\033[0m")
    else:
        print("\033[31m✗ Failures detected:\033[0m")
        for detail in failure_details:
            print(detail)
        print("\nFix the issues above before running train.py.")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone", nargs="+",
        default=BACKBONES,
        choices=BACKBONES,
        help="Which backbone(s) to check. Default: all.",
    )
    args = parser.parse_args()
    main(args.backbone)
