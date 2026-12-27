"""SSD space a training run needs, from partition and layer sizes alone.

io_mode='ours' (host FTL, no GC: a flash page is written once and never reused)
  once:        adjacency (rowptr 8 B, col 8 B, value 4 B) + input features
  every epoch: activations: every layer's output, one row per node
               gradients:   every hidden layer, one row per own AND boundary
                            node of each partition (the copies)
  So the run needs once + epochs * per epoch.
io_mode='base' (files, overwritten in place): one gradient row per node, and
  more epochs need no more space.

Not for --grad_dedup: it moves whole pages on every update, and those old pages
are not reused either.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence


def ssd_space(sizes: Sequence[int], expanded: Sequence[int], nnz: Sequence[int],
              dims: Sequence[int], io_mode: str = "ours", page: int = 16384) -> Dict[str, int]:
    """Bytes on the SSD; every tensor takes whole pages.
    sizes / expanded / nnz: own rows, own + boundary rows, and adjacency entries
    (self-loops included) of each partition. dims: [features, hidden, ..., classes]."""
    def whole(nbytes: int) -> int:
        return -(-int(nbytes) // page) * page

    grad_rows = expanded if io_mode == "ours" else sizes
    out = {
        "adjacency": sum(whole(8 * (n + 1)) + whole(8 * e) + whole(4 * e)
                         for n, e in zip(sizes, nnz)),
        "features": sum(whole(4 * n * dims[0]) for n in sizes),
        "activations": sum(whole(4 * n * d) for d in dims[1:] for n in sizes),
        "gradients": sum(whole(4 * n * d) for d in dims[1:-1] for n in grad_rows),
    }
    out["once"] = out["adjacency"] + out["features"]
    out["epoch"] = out["activations"] + out["gradients"]
    return out


def max_epochs(space: Dict[str, int], limit: float) -> int:
    """Epochs that fit in `limit` bytes with io_mode='ours'."""
    return max(0, int((limit - space["once"]) // space["epoch"]))


def gpu_peak(sizes: Sequence[int], expanded: Sequence[int], nnz: Sequence[int],
             copies: Sequence[int], dims: Sequence[int], pool_size: int = 2) -> int:
    """Rough GPU bytes at the worst moment of the backward pass (GCN, fp32,
    io_mode='ours'), without allocator overhead.
    copies[p]: rows other partitions wrote for p, read together before the sum.

    Per adjacency entry, torch-sparse: col 8 + value 4 + row 8 bytes, then about
    40 more while it sorts the entries by column, or 8 (that order) + 12
    (reordered row and value) in the backward product."""
    worst = 0
    parts = len(sizes)
    for layer in range(len(dims) - 1):
        d_in, d_out = 4 * dims[layer], 4 * dims[layer + 1]
        last = layer == len(dims) - 2
        for p in range(parts):
            e = expanded[p]
            hold = 0                            # loaded ahead for the next partition
            if pool_size > 1 and p + 1 < parts and layer > 0:
                hold = expanded[p + 1] * d_in
                if not last:
                    hold += (sizes[p + 1] + copies[p + 1]) * d_out
            if not last:
                hold += sizes[p] * d_out        # gradient of this partition's output
            worst = max(
                worst,
                hold + e * (d_in + d_out) + 60 * nnz[p],        # sort by column
                hold + e * (d_in + 2 * d_out) + 40 * nnz[p],    # backward product
                hold + e * (2 * d_in + d_out),                  # backward of the weights
                e * d_in + (0 if last else copies[p] * d_out) + hold)
        # forward: input, transformed input and the next partition's input
        for p in range(parts):
            ahead = expanded[p + 1] * d_in if pool_size > 1 and p + 1 < parts else 0
            worst = max(worst, ahead + expanded[p] * (d_in + d_out) + 12 * nnz[p])
    return worst


def print_fit(sizes: Sequence[int], expanded: Sequence[int], nnz: Sequence[int],
              copies: Sequence[int], feat: int, classes: int, layers: int, limit: float,
              gpu_limit: float = 0, hidden: Sequence[int] = (256, 128, 64, 32)) -> Optional[int]:
    """Table of hidden sizes against the limits (io_mode='ours', GB = 10^9).
    Returns the largest hidden size with one epoch within `limit` and, if
    gpu_limit is given, --pool_size 1 within gpu_limit; else None."""
    gb = lambda b: f"{b / 1e9:,.0f}"
    print(f"\nSSD space with --io_mode ours, limit {gb(limit)} GB "
          f"({layers} layers, {feat} features, {classes} classes; GB = 10^9 bytes)")
    print("GPU: rough peak for GCN with --pool_size 2 (default) and 1"
          + (f", limit {gb(gpu_limit)} GB" if gpu_limit else ""))
    print(f"  {'hidden':>6} {'adjacency':>9} {'features':>8} {'activations':>11} "
          f"{'gradients':>9} {'1 epoch':>8} {'epochs that fit':>15} {'GPU pool 2':>11} "
          f"{'GPU pool 1':>11}")
    best: Optional[int] = None
    for h in sorted(hidden, reverse=True):
        dims: List[int] = [feat] + [h] * (layers - 1) + [classes]
        s = ssd_space(sizes, expanded, nnz, dims)
        n = max_epochs(s, limit)
        gpu = [gpu_peak(sizes, expanded, nnz, copies, dims, pool) for pool in (2, 1)]
        if best is None and n and (not gpu_limit or gpu[1] <= gpu_limit):
            best = h
        mark = ["!" if gpu_limit and g > gpu_limit else " " for g in gpu]
        print(f"  {h:>6} {gb(s['adjacency']):>9} {gb(s['features']):>8} "
              f"{gb(s['activations']):>11} {gb(s['gradients']):>9} "
              f"{gb(s['once'] + s['epoch']):>8} {n if n else 'does not fit':>15} "
              f"{gb(gpu[0]):>7} GB{mark[0]} {gb(gpu[1]):>7} GB{mark[1]}")
    if gpu_limit:
        print("  ! = more than the GPU limit")
    return best
