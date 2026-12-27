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


def print_fit(sizes: Sequence[int], expanded: Sequence[int], nnz: Sequence[int], feat: int,
              classes: int, layers: int, limit: float,
              hidden: Sequence[int] = (256, 128, 64, 32)) -> Optional[int]:
    """Table of hidden sizes against the limit (io_mode='ours', GB = 10^9).
    Returns the largest hidden size that fits one epoch, else None."""
    gb = lambda b: f"{b / 1e9:,.0f}"
    print(f"\nSSD space with --io_mode ours, limit {gb(limit)} GB "
          f"({layers} layers, {feat} features, {classes} classes; GB = 10^9 bytes)")
    print(f"  {'hidden':>6} {'adjacency':>9} {'features':>8} {'activations':>11} "
          f"{'gradients':>9} {'1 epoch':>8} {'epochs that fit':>15} {'largest GPU input':>18}")
    best: Optional[int] = None
    for h in sorted(hidden, reverse=True):
        dims: List[int] = [feat] + [h] * (layers - 1) + [classes]
        s = ssd_space(sizes, expanded, nnz, dims)
        n = max_epochs(s, limit)
        if n and best is None:
            best = h
        gpu = 4 * max(expanded) * max(dims[:-1])
        print(f"  {h:>6} {gb(s['adjacency']):>9} {gb(s['features']):>8} "
              f"{gb(s['activations']):>11} {gb(s['gradients']):>9} "
              f"{gb(s['once'] + s['epoch']):>8} {n if n else 'does not fit':>15} "
              f"{gpu / 1e9:>15.1f} GB")
    return best
