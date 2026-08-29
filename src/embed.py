"""
Compute CodeBERT / GraphCodeBERT [CLS] embeddings from commit diffs.

Input text per commit (code-only, no message):
    "[ADD] " + "\n".join(sorted(added_code)) + " [DEL] " + "\n".join(sorted(removed_code))

Tokenisation strategy
---------------------
Pre-tokenize all commits, then split into two groups:

  short (body_tokens <= 510):
    Sort by token length to minimise padding waste.
    Batch with --batch-size, pad within each batch, take last_hidden_state[:,0,:].
    Restore original row order after all batches.

  long (body_tokens > 510):
    Each commit is split into 510-token body chunks.
    All chunks from all long commits are flattened into one list and batched
    the same way as the short group.
    After the forward passes, chunks are mean-pooled back per commit via an
    index map (chunk_owner).

Outputs per split (always written as a pair):
    cache/{model}_{split}.npy         float32 (N, 768) — embeddings in df row order
    cache/{model}_{split}_hashes.npy  U40     (N,)     — commit hashes, same order

--limit N writes to cache/{model}_{split}_limitN.* so it never shadows
a full-run cache file.

Usage
-----
    python src/embed.py --model microsoft/codebert-base --device cpu --limit 50
    python src/embed.py --model microsoft/codebert-base --device mps
    python src/embed.py --model microsoft/codebert-base --device mps --verify --limit 200
    python src/embed.py --model microsoft/graphcodebert-base --device cuda
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

_NP_REQUIRED = "1.26.4"
if np.__version__ != _NP_REQUIRED:
    sys.exit(
        f"numpy {np.__version__} loaded but {_NP_REQUIRED} required "
        f"(torch 2.2.2 breaks on numpy 2.x).\n"
        f"Fix: pip install numpy=={_NP_REQUIRED}"
    )

import torch

logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).parent))
from load_data import SPLITS, diff_text, load_changes

CACHE_DIR = Path(__file__).parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

MODEL_SHORT = {
    "microsoft/codebert-base": "codebert",
    "microsoft/graphcodebert-base": "graphcodebert",
}

MAX_BODY = 510  # 512 - 2 for [CLS] and [SEP]


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def cache_paths(short: str, split: str, limit: int | None) -> tuple[Path, Path]:
    suffix = f"_limit{limit}" if limit is not None else ""
    emb = CACHE_DIR / f"{short}_{split}{suffix}.npy"
    hashes = CACHE_DIR / f"{short}_{split}{suffix}_hashes.npy"
    return emb, hashes


def load_cached(emb_path: Path, hash_path: Path, expected_rows: int) -> np.ndarray | None:
    if not emb_path.exists() or not hash_path.exists():
        return None
    arr = np.load(emb_path)
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"Cache row mismatch: {emb_path.name} has {arr.shape[0]} rows "
            f"but split has {expected_rows} commits. Delete cache/ and re-run."
        )
    return arr


# ---------------------------------------------------------------------------
# Core forward-pass helper
# ---------------------------------------------------------------------------

def _batch_forward(
    seqs: list[list[int]],
    pad_id: int,
    model,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """
    Run encoder on a list of complete token sequences (each already has [CLS]/[SEP]).
    Pads within each batch.  Returns float32 (N, hidden_size) [CLS] vectors.
    """
    hidden = model.config.hidden_size
    out_arr = np.empty((len(seqs), hidden), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start : start + batch_size]
            B = len(batch)
            max_len = max(len(s) for s in batch)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
            for j, seq in enumerate(batch):
                L = len(seq)
                input_ids[j, :L] = torch.tensor(seq, dtype=torch.long)
                attn_mask[j, :L] = 1
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            out_arr[start : start + B] = out.last_hidden_state[:, 0, :].cpu().numpy()
    return out_arr


# ---------------------------------------------------------------------------
# Reference single-commit path (used only by --verify)
# ---------------------------------------------------------------------------

def _embed_text_single(
    text: str,
    tokenizer,
    model,
    device: torch.device,
) -> np.ndarray:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    body = tokenizer.encode(text, add_special_tokens=False)
    chunks = [body[i : i + MAX_BODY] for i in range(0, len(body), MAX_BODY)] if body else [[]]
    cls_vecs = []
    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([[cls_id] + chunk + [sep_id]], dtype=torch.long, device=device)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
            cls_vecs.append(out.last_hidden_state[0, 0, :].cpu().numpy())
    return np.mean(cls_vecs, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Batched encode for a single split
# ---------------------------------------------------------------------------

def _compute_embeddings(df, tokenizer, model, device, batch_size) -> np.ndarray:
    """
    Pure compute — no caching.  Returns float32 (N, 768) in original df row order.
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    hidden = model.config.hidden_size
    N = len(df)

    # Step 1: pre-tokenize
    print(f"    tokenizing {N} commits...", flush=True)
    all_body = []
    for _, row in df.iterrows():
        all_body.append(tokenizer.encode(diff_text(row), add_special_tokens=False))

    # Step 2: partition
    short_orig = [i for i, ids in enumerate(all_body) if len(ids) <= MAX_BODY]
    long_orig  = [i for i, ids in enumerate(all_body) if len(ids) >  MAX_BODY]
    assert sorted(short_orig + long_orig) == list(range(N)), \
        "Partition does not cover all commits exactly once — logic bug"
    print(f"    short={len(short_orig):,}  long={len(long_orig):,}", flush=True)

    embeddings = np.empty((N, hidden), dtype=np.float32)

    # Step 3: short group — sort by length, batch, restore original positions
    if short_orig:
        sorted_indices = sorted(short_orig, key=lambda i: len(all_body[i]))
        seqs = [[cls_id] + all_body[i] + [sep_id] for i in sorted_indices]
        cls_vecs = _batch_forward(seqs, pad_id, model, device, batch_size)
        for result_pos, orig_i in enumerate(sorted_indices):
            embeddings[orig_i] = cls_vecs[result_pos]

    # Step 4: long group — flatten all chunks, batch, mean-pool back per commit
    if long_orig:
        chunk_seqs: list[list[int]] = []
        chunk_owner: list[int] = []
        for orig_i in long_orig:
            body = all_body[orig_i]
            for start in range(0, len(body), MAX_BODY):
                chunk_seqs.append([cls_id] + body[start : start + MAX_BODY] + [sep_id])
                chunk_owner.append(orig_i)

        chunk_cls = _batch_forward(chunk_seqs, pad_id, model, device, batch_size)

        owner_arr = np.array(chunk_owner, dtype=np.intp)
        sums   = np.zeros((N, hidden), dtype=np.float64)
        counts = np.zeros(N, dtype=np.float64)
        np.add.at(sums,   owner_arr, chunk_cls.astype(np.float64))
        np.add.at(counts, owner_arr, 1.0)
        for orig_i in long_orig:
            embeddings[orig_i] = (sums[orig_i] / counts[orig_i]).astype(np.float32)

    return embeddings


def encode_split(
    split: str,
    tokenizer,
    model,
    device: torch.device,
    limit: int | None,
    short_name: str,
    batch_size: int,
) -> np.ndarray:
    df = load_changes(split)
    if limit is not None:
        df = df.iloc[:limit]

    emb_path, hash_path = cache_paths(short_name, split, limit)
    cached = load_cached(emb_path, hash_path, len(df))
    if cached is not None:
        print(f"  [{split}] cache hit  {emb_path.name}  shape={cached.shape}")
        return cached

    t0 = time.time()
    print(f"  [{split}] encoding {len(df):,} commits ...", flush=True)

    embeddings = _compute_embeddings(df, tokenizer, model, device, batch_size)

    # Hash array aligned to df row order (same order as embeddings)
    hash_arr = df["commit_hash"].values.astype("U40")
    assert len(hash_arr) == len(embeddings)

    # Write hashes first; incomplete writes leave emb_path absent → clean retry
    np.save(hash_path, hash_arr)
    np.save(emb_path, embeddings)

    elapsed = time.time() - t0
    print(f"  [{split}] done  shape={embeddings.shape}  {elapsed:.1f}s  "
          f"({len(df) / elapsed:.1f} commit/s)  -> {emb_path.name}")
    return embeddings


# ---------------------------------------------------------------------------
# Correctness check: batched vs single-commit reference
# ---------------------------------------------------------------------------

def verify_vs_single(split, tokenizer, model, device, limit, batch_size, atol=1e-4):
    df = load_changes(split)
    if limit is not None:
        df = df.iloc[:limit]
    N = len(df)

    print(f"\n[verify] single-commit reference on {N} commits ...", flush=True)
    t0 = time.time()
    ref = np.stack(
        [_embed_text_single(diff_text(row), tokenizer, model, device)
         for _, row in df.iterrows()],
        axis=0,
    )
    print(f"  single done  {time.time()-t0:.1f}s")

    print(f"[verify] batched path on same {N} commits ...", flush=True)
    t0 = time.time()
    batched = _compute_embeddings(df, tokenizer, model, device, batch_size)
    print(f"  batched done  {time.time()-t0:.1f}s")

    max_diff = float(np.abs(ref - batched).max())
    mean_diff = float(np.abs(ref - batched).mean())
    ok = max_diff <= atol
    print(f"\n[verify] max |diff|={max_diff:.2e}  mean |diff|={mean_diff:.2e}  "
          f"atol={atol:.0e}  -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad = np.where(np.abs(ref - batched).max(axis=1) > atol)[0]
        print(f"  Rows exceeding tolerance: {bad[:10]}")
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/codebert-base",
                        choices=list(MODEL_SHORT.keys()))
    parser.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Per-batch sequence count. 16 fits on 6-8GB MPS; "
                             "use 64+ on A100/H100.")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only first N commits per split. Writes to a separate "
             "cache filename (never shadows a full-run cache).",
    )
    parser.add_argument("--splits", nargs="+", default=list(SPLITS),
                        choices=list(SPLITS))
    parser.add_argument(
        "--verify", action="store_true",
        help="After encoding, compare batched output against single-commit "
             "reference (use with --limit for speed). Exits non-zero on failure.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    short_name = MODEL_SHORT[args.model]

    print(f"Model     : {args.model}")
    print(f"Device    : {device}")
    print(f"Batch size: {args.batch_size}")
    if args.limit:
        print(f"Limit     : {args.limit} commits per split  [separate cache files]")

    print("\nLoading tokenizer and model ...")
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    print(f"  hidden_size={model.config.hidden_size}")

    if args.verify:
        # Verify on first split only (train), then exit
        ok = verify_vs_single(
            args.splits[0], tokenizer, model, device,
            args.limit, args.batch_size,
        )
        sys.exit(0 if ok else 1)

    for split in args.splits:
        encode_split(split, tokenizer, model, device, args.limit, short_name, args.batch_size)

    print("\nAll done.")


if __name__ == "__main__":
    main()
