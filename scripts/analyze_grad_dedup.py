#!/usr/bin/env python3
"""Offline: SSD traffic of the gradients with one gradient row per node
(--grad_dedup), for one backward layer. Reads only the partition cache.

    python scripts/analyze_grad_dedup.py \
        --cache data/grinnder_partitions/<name>.pt [--row-bytes 1024]

Access model (HostBuffer._accumulate_rmw, then _read_gradient_dedup):
  partitions run in order 0..P-1. Partition pid adds its input gradient into
  the owners' gradient tensors: its own rows, then the boundary rows it took
  from every other partition (ascending source), each list sorted by SSD
  position. A row that already holds a partial sum in this pass is read,
  added and written (read-modify-write); a row touched for the first time is
  only written. All of pid's reads come before its writes. Afterwards every
  owner reads its whole gradient tensor.

So a row is touched 1 + k times per layer (k = partitions that need it as a
boundary row): k reads and k + 1 writes, plus the final read.

Reported per row size and row order (original = partitioner order, grouped =
--row_order grouped):
  rows        by number of consumers k: share of rows, share of row accesses
  pages       flash page reads / programs per layer, how concentrated they
              are on few pages, programs that cover only part of a page
  I/Os        commands (runs of adjacent rows, max 128 KiB) and their size
  DRAM cache  an LRU write-back page cache in the SSD: read-modify-write reads
              served from it, final reads served from it, and programs left
              after repeated writes to a cached page are merged

Assumes a tensor's rows sit on consecutive pages (the host FTL allocates a
tensor's pages in order) and gradients are mapped once and overwritten in
place, as in the code. Needs numpy; torch only to load the cache.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

MAX_IO = 128 * 1024          # GPU_WRITE_MAX_IO in async_transfer.cu
RMW_READ, WRITE, FINAL_READ = 0, 1, 2


def load_cache(path: str) -> dict:
    import torch
    for kwargs in (dict(weights_only=False, mmap=True), dict(weights_only=False), {}):
        try:
            return torch.load(path, map_location="cpu", **kwargs)
        except TypeError:
            continue
    raise RuntimeError(f"could not load {path}")


def as_np(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return t.astype(np.int64, copy=False)
    return t.cpu().numpy().astype(np.int64, copy=False)


def build_wants(boundaries, num_parts: int) -> List[List[Tuple[int, np.ndarray]]]:
    """wants[dst] = [(src, local rows of src that dst needs)], ascending src."""
    wants: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(num_parts)]
    for dst in range(num_parts):
        row = boundaries[dst]
        if row is None:
            continue
        for src in range(num_parts):
            b = row[src]
            if src == dst or b is None or len(b) == 0:
                continue
            wants[dst].append((src, as_np(b)))
    return wants


def grouped_positions(sizes: List[int], wants, num_parts: int) -> List[np.ndarray]:
    """--row_order grouped, using the training code's own function."""
    from grinnder.data.partition import _consumer_grouped_positions
    consumers: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(num_parts)]
    for dst in range(num_parts):
        for src, rows in wants[dst]:
            consumers[src].append((dst, rows))
    return [_consumer_grouped_positions(sizes[s], consumers[s], num_parts)
            for s in range(num_parts)]


def n_ios(sorted_rows: np.ndarray, row_bytes: int) -> int:
    """Commands for rows sorted by SSD position: runs of adjacent rows, max 128 KiB."""
    if sorted_rows.size == 0:
        return 0
    breaks = np.flatnonzero(np.diff(sorted_rows) != 1) + 1
    lengths = np.diff(np.concatenate(([0], breaks, [sorted_rows.size])))
    return int(((lengths * row_bytes + MAX_IO - 1) // MAX_IO).sum())


def simulate_layer(sizes: List[int], wants, pos: Optional[List[np.ndarray]],
                   rpp: int, row_bytes: int) -> dict:
    """Page events of one backward layer, in order, plus counters."""
    P = len(sizes)
    pages_of = [-(-s // rpp) for s in sizes]
    base = np.concatenate(([0], np.cumsum(pages_of)))       # global page id offset
    touched = [np.zeros(s, dtype=bool) for s in sizes]
    ev_page: List[np.ndarray] = []
    ev_kind: List[np.ndarray] = []
    c = {"rmw_read_rows": 0, "write_rows": 0, "read_ios": 0, "write_ios": 0,
         "partial_writes": 0}

    def dev(src: int, rows: np.ndarray) -> np.ndarray:
        d = rows if pos is None else pos[src][rows]
        return np.sort(d)

    for pid in range(P):
        segs = [(pid, np.arange(sizes[pid], dtype=np.int64))] + wants[pid]
        reads, writes = [], []
        for src, rows in segs:
            d = dev(src, rows)
            was = touched[src][d]
            touched[src][d] = True
            rd = d[was]
            c["rmw_read_rows"] += rd.size
            c["write_rows"] += d.size
            c["read_ios"] += n_ios(rd, row_bytes)
            c["write_ios"] += n_ios(d, row_bytes)
            if rd.size:
                reads.append(np.unique(rd // rpp) + base[src])
            wp, cnt = np.unique(d // rpp, return_counts=True)
            full = np.minimum(rpp, sizes[src] - wp * rpp)        # rows in that page
            c["partial_writes"] += int((cnt < full).sum())
            writes.append(wp + base[src])
        for arrs, kind in ((reads, RMW_READ), (writes, WRITE)):
            if arrs:
                a = np.concatenate(arrs)
                ev_page.append(a)
                ev_kind.append(np.full(a.size, kind, dtype=np.int8))
    for src in range(P):                                       # owners read whole tensors
        a = np.arange(base[src], base[src + 1], dtype=np.int64)
        ev_page.append(a)
        ev_kind.append(np.full(a.size, FINAL_READ, dtype=np.int8))

    pages = np.concatenate(ev_page)
    kinds = np.concatenate(ev_kind)
    c["pages_total"] = int(base[-1])
    return {"pages": pages, "kinds": kinds, "counts": c}


def lru(pages: np.ndarray, kinds: np.ndarray, cap: int) -> dict:
    """Write-back LRU page cache of `cap` pages inside the SSD."""
    cache: "OrderedDict[int, bool]" = OrderedDict()            # page -> dirty
    hits = {RMW_READ: 0, FINAL_READ: 0}
    programs = 0
    for pg, k in zip(pages.tolist(), kinds.tolist()):
        dirty = cache.get(pg)
        if dirty is not None:
            cache.move_to_end(pg)
        if k == WRITE:
            cache[pg] = True                  # already dirty: merged into the cached page
        elif dirty is None:
            cache[pg] = False                 # read miss: flash read, now cached
        else:
            hits[k] += 1
        if len(cache) > cap:
            _, d = cache.popitem(last=False)
            programs += d
    programs += sum(cache.values())           # flushed at the end
    return {"rmw_hits": hits[RMW_READ], "final_hits": hits[FINAL_READ], "programs": programs}


def row_classes(sizes: List[int], wants, num_parts: int) -> np.ndarray:
    """Number of consumers k of every row, all partitions concatenated."""
    k = [np.zeros(s, dtype=np.int64) for s in sizes]
    for dst in range(num_parts):
        for src, rows in wants[dst]:
            np.add.at(k[src], rows, 1)
    return np.concatenate(k)


def report(name: str, sim: dict, row_bytes: int, page_bytes: int,
           cache_mib: List[int]) -> None:
    pages, kinds, c = sim["pages"], sim["kinds"], sim["counts"]
    n_rmw = int((kinds == RMW_READ).sum())
    n_wr = int((kinds == WRITE).sum())
    n_fin = int((kinds == FINAL_READ).sum())
    print(f"\n  [{name}]")
    print(f"    flash per layer: {n_rmw:,} read-modify-write page reads, {n_wr:,} page "
          f"programs, {n_fin:,} final page reads  ({c['pages_total']:,} gradient pages)")
    print(f"    programs covering part of a page: {c['partial_writes']:,} "
          f"({c['partial_writes'] / max(1, n_wr):.0%})")
    print(f"    I/Os: {c['read_ios']:,} reads, avg {c['rmw_read_rows'] * row_bytes / max(1, c['read_ios']) / 1024:.1f} KiB; "
          f"{c['write_ios']:,} writes, avg {c['write_rows'] * row_bytes / max(1, c['write_ios']) / 1024:.1f} KiB")

    # concentration: page ops (reads + programs, not the final read) per page
    rw = pages[kinds != FINAL_READ]
    per_page = np.bincount(rw, minlength=c["pages_total"]) if rw.size else np.zeros(1)
    srt = np.sort(per_page)[::-1]
    tot = max(1, int(srt.sum()))
    top1 = int(srt[:max(1, srt.size // 100)].sum()) / tot
    top10 = int(srt[:max(1, srt.size // 10)].sum()) / tot
    print(f"    page ops per page (reads + programs): mean {per_page.mean():.1f}, "
          f"max {int(srt[0])}; top 1% of pages get {top1:.0%}, top 10% get {top10:.0%}")

    print(f"    SSD DRAM cache (LRU, write-back):")
    print(f"      {'size':>9} {'RMW reads hit':>14} {'final reads hit':>16} {'programs left':>14}")
    for mib in cache_mib:
        cap = max(1, mib * 2**20 // page_bytes)
        r = lru(pages, kinds, cap)
        print(f"      {mib:>5} MiB {r['rmw_hits'] / max(1, n_rmw):>14.0%} "
              f"{r['final_hits'] / max(1, n_fin):>16.0%} {r['programs'] / max(1, n_wr):>14.0%}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True, help="partition cache .pt file")
    ap.add_argument("--row-bytes", type=int, nargs="+", default=[1024],
                    help="gradient row sizes (default 1024 = 256 fp32, --hidden 256)")
    ap.add_argument("--page-bytes", type=int, default=16384)
    ap.add_argument("--cache-mib", type=int, nargs="+", default=[16, 64, 256, 1024])
    ap.add_argument("--layout", choices=["original", "grouped", "both"], default="both")
    a = ap.parse_args(argv)

    cache = load_cache(a.cache)
    P = int(cache["num_parts"])
    sizes = [int(s) for s in cache["partition_sizes"]]
    wants = build_wants(cache["boundaries"], P)
    analyze(sizes, wants, P, a.row_bytes, a.page_bytes, a.cache_mib, a.layout,
            title=f"{a.cache}: {P} partitions, {sum(sizes):,} nodes")
    return 0


def analyze(sizes, wants, P, row_bytes_list, page_bytes, cache_mib, layout, title="") -> None:
    print(title)
    k = row_classes(sizes, wants, P)
    acc = k + 1
    print("rows by number of partitions that need them as boundary rows (k):")
    print(f"  {'k':>4} {'rows':>8} {'row accesses':>13}   (accesses per row per layer = k reads + k+1 writes)")
    tot_acc = int((2 * k + 1).sum())
    for lo, hi, lab in ((0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 10**9, "8+")):
        m = (k >= lo) & (k <= hi)
        print(f"  {lab:>4} {m.mean():>8.1%} {int((2 * k[m] + 1).sum()) / tot_acc:>13.1%}")
    del acc

    layouts = ["original", "grouped"] if layout == "both" else [layout]
    for rb in row_bytes_list:
        if page_bytes % rb:
            print(f"\nrow size {rb} B does not divide the page size, skipped")
            continue
        rpp = page_bytes // rb
        print(f"\nrow size {rb} B ({rpp} rows per {page_bytes // 1024} KiB page)")
        for lay in layouts:
            pos = None if lay == "original" else grouped_positions(sizes, wants, P)
            report(lay, simulate_layer(sizes, wants, pos, rpp, rb), rb, page_bytes, cache_mib)


if __name__ == "__main__":
    raise SystemExit(main())
