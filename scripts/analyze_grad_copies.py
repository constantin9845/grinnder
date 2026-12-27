#!/usr/bin/env python3
"""Offline: which gradient rows and partitions are accessed the most in the
default (duplicated, sum on read) gradient mode. Reads only the partition
cache: no GPU, no SSD, no training run.

    python scripts/analyze_grad_copies.py \\
        --cache data/grinnder_partitions/igb_medium_grinnder_64p.pt --out grad_copies

Access model of one backward layer (HostBuffer.accumulate_raw, _read_gradient):
  partition w writes one tensor, from<w> = [own rows | rows of p0 | rows of p1 | ...],
  with one copy of every boundary row it took from another partition. Later each
  owner p reads its block of its own tensor and its block of every other tensor
  that has rows of p, and adds them up.

So a row needed by k other partitions is stored k + 1 times, and each copy is
written once and read once. On flash no copy is hotter than another: "accessed
the most" means the node rows with the most copies, and the partitions whose
rows have the most copies. The counts are the same for every gradient layer
(num_layers - 1 of them) and for both row orders; only the row's position
inside its partition depends on the order (positions here: original order).

Printed: totals, rows by k, what fits in an SSD DRAM of a given size (--dram-gb;
same rule as replay_trace.py --ssd-dram), owner partitions (reads), writer partitions,
owner <- writer pairs, top rows. Pages are different 16 KiB pages per block read;
a block that does not start or end on a page edge shares that page with its
neighbor, so the page is read by both owners.

--out DIR also writes, for plotting:
  partitions.csv  one line per partition: rows, copies, reads, pages, ...
  pairs.csv       owner, writer, rows, pages (every pair with rows)
  row_hist.csv    k, rows, copies
  top_rows.csv    the --top rows: owner, row, node id, k, writers
  rows.npz        every row: k, owner, node (arrays in partition order)

Needs numpy and torch (to load the cache).
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def load_cache(path: str) -> dict:
    import torch
    for kwargs in (dict(weights_only=False, mmap=True), dict(weights_only=False), {}):
        try:
            return torch.load(path, map_location="cpu", **kwargs)
        except (TypeError, RuntimeError):      # old torch, or a file that cannot be mapped
            continue
    raise RuntimeError(f"could not load {path}")


def block_pages(sizes: Sequence[int], matrix: np.ndarray, rpp: int) -> np.ndarray:
    """[P, P] pages of the block owner p reads from tensor from<w>.
    matrix[p, w] = rows of p that w needs; the diagonal is the own block."""
    P = len(sizes)
    out = np.zeros((P, P), dtype=np.int64)
    for w in range(P):
        n = matrix[:, w].copy()
        n[w] = 0
        first = int(sizes[w]) + np.concatenate(([0], np.cumsum(n)[:-1]))
        has = n > 0
        out[has, w] = (first[has] + n[has] - 1) // rpp - first[has] // rpp + 1
        out[w, w] = -(-int(sizes[w]) // rpp)
    return out


def copies_profile(sizes: Sequence[int], boundaries, rpp: int) -> Dict[str, Any]:
    from grinnder.stats.grad_profile import grad_access_profile
    prof = grad_access_profile(sizes, boundaries)
    m = prof["matrix"]
    size = np.asarray(sizes, dtype=np.int64)
    pages = block_pages(sizes, m, rpp)
    return {
        "k": prof["k"], "matrix": m, "pages": pages, "rows": size,
        "copies": m.sum(axis=1),               # of p's rows, written by others
        "writes_for_others": m.sum(axis=0),    # boundary rows in from<p>
        "files": (m > 0).sum(axis=1) + 1,      # tensors p reads from
        "read_pages": pages.sum(axis=1),
        "write_pages": -(-(size + m.sum(axis=0)) // rpp),
    }


def share_of_top(values: np.ndarray, frac: float) -> float:
    n = max(1, int(round(values.size * frac)))
    top = np.partition(values, values.size - n)[values.size - n:]
    return float(top.sum()) / max(1, int(values.sum()))


def gib(b: float) -> str:
    return f"{b / 2**30:.2f} GiB"


def dram_fit(k: np.ndarray, row_bytes: int, layers: int, dram_bytes: float) -> Dict[str, Any]:
    """Rows summed in an SSD DRAM of this size: all rows with k >= cutoff, for the
    lowest cutoff that fits. Two gradient layers are held at once (one is read
    while the next one is written). cutoff None: nothing fits."""
    hist = np.bincount(k).tolist()
    max_rows = int(dram_bytes) // (row_bytes * max(1, min(2, layers)))
    out: Dict[str, Any] = {"cutoff": None, "rows": 0, "copies": 0}
    rows = copies = 0
    for t in range(len(hist) - 1, 0, -1):
        rows += hist[t]
        copies += t * hist[t]
        if rows > max_rows:
            break
        out = {"cutoff": t, "rows": rows, "copies": copies}
    return out


def report(d: Dict[str, Any], row_bytes: int, page_bytes: int, layers: int, top_n: int,
           dram_gb: Sequence[float] = ()) -> None:
    k = np.concatenate(d["k"])
    n, copies = k.size, int(k.sum())
    P = len(d["rows"])
    print(f"one gradient layer ({layers} per epoch), {row_bytes} B rows, "
          f"{page_bytes // row_bytes} rows per page")
    print(f"  rows: {n:,}; with copies from other partitions: {int((k > 0).sum()):,} "
          f"({(k > 0).mean():.1%})")
    print(f"  stored and read once each: {n + copies:,} rows = {n:,} own + {copies:,} copies "
          f"({(n + copies) / n:.2f} per row, max {int(k.max()) + 1})")
    print(f"  data: {gib((n + copies) * row_bytes)} written and read, "
          f"{gib(copies * row_bytes)} of it copies; per epoch {gib(layers * (n + copies) * row_bytes)} "
          "each way")
    rp, wp = int(d["read_pages"].sum()), int(d["write_pages"].sum())
    print(f"  pages: {wp:,} programmed, {rp:,} read ({rp - wp:,} more: blocks that share a page)")
    print("  share of all copies: " + ", ".join(
        f"top {f:.1%} of rows {share_of_top(k, f):.0%}" for f in (0.001, 0.01, 0.1)))

    print("\nrows by number of other partitions that write a copy (k)")
    print(f"  {'k':>7} {'rows':>12} {'of rows':>8} {'of copies':>10} {'of all reads':>13}")
    lo = 0
    while lo <= k.max():
        hi = lo if lo < 4 else 2 * lo - 1
        sel = k[(k >= lo) & (k <= hi)]
        if sel.size:
            print(f"  {str(lo) if lo == hi else f'{lo}-{hi}':>7} {sel.size:>12,} {sel.size / n:>8.1%} "
                  f"{int(sel.sum()) / max(1, copies):>10.1%} "
                  f"{(sel.size + int(sel.sum())) / (n + copies):>13.1%}")
        lo = hi + 1

    if dram_gb and copies:
        stored = layers * (n + copies) * row_bytes
        print("\nhot rows kept and summed in SSD DRAM (rows with the most copies first; "
              f"{max(1, min(2, layers))} layer(s) held at once)")
        print(f"  gradients on flash per epoch without it: {gib(stored)} each way")
        print(f"  {'DRAM':>8} {'k >=':>5} {'rows':>12} {'of rows':>8} {'of copies':>10} "
              f"{'left on flash':>14} {'saved':>12}")
        for g in dram_gb:
            f = dram_fit(k, row_bytes, layers, g * 2**30)
            saved = layers * (f["rows"] + f["copies"]) * row_bytes
            print(f"  {f'{g:g} GiB':>8} {f['cutoff'] or '-':>5} {f['rows']:>12,} "
                  f"{f['rows'] / n:>8.1%} {f['copies'] / copies:>10.1%} "
                  f"{gib(stored - saved):>14} {gib(saved):>12}")

    m, reads = d["matrix"], d["rows"] + d["copies"]
    print("\nowner partitions, most rows read first (reads = own rows + copies)")
    print(f"  {'pid':>4} {'rows':>10} {'copies':>11} {'reads':>11} {'reads/row':>9} {'of reads':>8} "
          f"{'pages':>9} {'files':>5} {'max k':>5}  most copies from (pid:rows)")
    for p in np.argsort(-reads, kind="stable"):
        frm = [w for w in np.argsort(-m[p], kind="stable")[:3] if m[p, w] > 0]
        kp = d["k"][p]
        print(f"  {p:>4} {d['rows'][p]:>10,} {d['copies'][p]:>11,} {reads[p]:>11,} "
              f"{reads[p] / max(1, d['rows'][p]):>9.2f} {reads[p] / (n + copies):>8.1%} "
              f"{d['read_pages'][p]:>9,} {d['files'][p]:>5} {int(kp.max()) if kp.size else 0:>5}  "
              + " ".join(f"{w}:{m[p, w]:,}" for w in frm))
    print(f"  max/mean: reads {reads.max() / reads.mean():.2f}, "
          f"copies {d['copies'].max() / max(1.0, d['copies'].mean()):.2f}")

    print("\nwriter partitions, most copies written for others first (top 10)")
    print(f"  {'pid':>4} {'own rows':>10} {'copies':>11} {'of its tensor':>13}")
    out = d["writes_for_others"]
    for p in np.argsort(-out, kind="stable")[:10]:
        print(f"  {p:>4} {d['rows'][p]:>10,} {out[p]:>11,} "
              f"{out[p] / max(1, d['rows'][p] + out[p]):>13.1%}")

    pr = m[m > 0]
    if pr.size:
        print(f"\nowner <- writer blocks: {pr.size:,} of {P * (P - 1):,} pairs have rows; "
              f"rows per block: median {int(np.median(pr)):,}, min {pr.min():,}, max {pr.max():,}")
        print(f"  largest 1% of blocks hold {share_of_top(pr, 0.01):.0%} of the copies, "
              f"largest 10% {share_of_top(pr, 0.1):.0%}")
        print(f"  {'owner':>5} {'writer':>6} {'rows':>10} {'of copies':>9}")
        for i in np.argsort(-m, axis=None, kind="stable")[:min(10, pr.size)]:
            p, w = divmod(int(i), P)
            print(f"  {p:>5} {w:>6} {m[p, w]:>10,} {m[p, w] / copies:>9.2%}")

    if top_n and copies:
        print("\nrows with the most copies (row = position in its partition, original order)")
        print(f"  {'rank':>4} {'pid':>4} {'row':>10} {'node':>11} {'k':>4}  copies written by")
        for r, t in enumerate(d["top"][:top_n], 1):
            w = t["writers"]
            print(f"  {r:>4} {t['owner']:>4} {t['row']:>10,} {t['node']:>11,} {t['k']:>4}  "
                  + ",".join(map(str, w[:16])) + (",..." if len(w) > 16 else ""))


def top_rows(d: Dict[str, Any], boundaries, perm: Optional[np.ndarray], n: int) -> List[dict]:
    from grinnder.stats.grad_profile import _updaters
    k = np.concatenate(d["k"])
    offs = np.concatenate(([0], np.cumsum(d["rows"])))
    n = min(n, int((k > 0).sum()))
    if n <= 0:
        return []
    idx = np.argsort(-k, kind="stable")[:n]
    owner = np.searchsorted(offs, idx, side="right") - 1
    row = idx - offs[owner]
    who = _updaters(boundaries, d["rows"].tolist(), list(zip(owner.tolist(), row.tolist())))
    return [{"owner": o, "row": r, "node": int(perm[g]) if perm is not None else -1,
             "k": int(k[g]), "writers": who[(o, r)]}
            for g, o, r in zip(idx.tolist(), owner.tolist(), row.tolist())]


def save(d: Dict[str, Any], out: str, perm: Optional[np.ndarray]) -> None:
    os.makedirs(out, exist_ok=True)

    def table(name: str, header: Sequence[str], lines) -> None:
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(lines)

    P = len(d["rows"])
    table("partitions.csv",
          ["pid", "rows", "rows_with_copies", "max_k", "copies", "reads", "read_pages",
           "files_read", "copies_written_for_others", "write_pages"],
          ([p, int(d["rows"][p]), int((d["k"][p] > 0).sum()),
            int(d["k"][p].max()) if d["k"][p].size else 0, int(d["copies"][p]),
            int(d["rows"][p] + d["copies"][p]), int(d["read_pages"][p]), int(d["files"][p]),
            int(d["writes_for_others"][p]), int(d["write_pages"][p])] for p in range(P)))
    table("pairs.csv", ["owner", "writer", "rows", "pages"],
          ([p, w, int(d["matrix"][p, w]), int(d["pages"][p, w])]
           for p in range(P) for w in range(P) if d["matrix"][p, w] > 0))
    k = np.concatenate(d["k"])
    table("row_hist.csv", ["k", "rows", "copies"],
          ([i, int(c), i * int(c)] for i, c in enumerate(np.bincount(k)) if c))
    table("top_rows.csv", ["rank", "owner", "row", "node", "k", "writers"],
          ([i, t["owner"], t["row"], t["node"], t["k"], " ".join(map(str, t["writers"]))]
           for i, t in enumerate(d["top"], 1)))
    np.savez_compressed(os.path.join(out, "rows.npz"), k=k.astype(np.int16),
                        owner=np.repeat(np.arange(P, dtype=np.int16), d["rows"]),
                        node=perm if perm is not None else np.arange(k.size))
    print(f"\nsaved partitions.csv, pairs.csv, row_hist.csv, top_rows.csv, rows.npz in {out}/")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True, help="partition cache .pt file, or the output of "
                    "partition_edge_list.py")
    ap.add_argument("--row-bytes", type=int, default=1024,
                    help="gradient row size (default 1024 = --hidden 256, fp32)")
    ap.add_argument("--page-bytes", type=int, default=16384)
    ap.add_argument("--num-layers", type=int, default=3, help="model layers (default 3)")
    ap.add_argument("--dram-gb", type=float, nargs="*", default=[0.5, 1, 2, 4, 8, 16, 32],
                    help="SSD DRAM sizes in GiB for the hot row table "
                         "(default 0.5 1 2 4 8 16 32)")
    ap.add_argument("--top", type=int, default=20, help="hottest rows to list (default 20)")
    ap.add_argument("--out", help="also write CSV / npz files to this folder")
    a = ap.parse_args(argv)
    if a.row_bytes < 1 or a.page_bytes % a.row_bytes:
        ap.error("--row-bytes must divide --page-bytes")

    cache = load_cache(a.cache)
    sizes = [int(s) for s in cache["partition_sizes"]]
    perm = cache.get("perm")
    perm = None if perm is None else np.asarray(perm)
    d = copies_profile(sizes, cache["boundaries"], a.page_bytes // a.row_bytes)
    d["top"] = top_rows(d, cache["boundaries"], perm, a.top)
    print(f"{a.cache}: {len(sizes)} partitions, {sum(sizes):,} nodes")
    report(d, a.row_bytes, a.page_bytes, a.num_layers - 1, a.top, a.dram_gb)
    if a.out:
        save(d, a.out, perm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
