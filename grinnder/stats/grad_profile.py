"""Gradient access profile, from the partition boundaries alone.

The rows each partition updates for others are the same in both gradient
modes. By default (sum on read) a row with k updates is stored k+1 times and
the owner reads and adds all copies. The page and DRAM counts below describe
--grad_dedup (sum on write):

With --grad_dedup every partition adds its input gradient into the owners'
gradient tensors (HostBuffer._accumulate_rmw). The owner writes all of its own
rows; every other partition that needs a row as a boundary row adds into it
again. Which rows (and flash pages) get those extra updates is fixed by the
boundary lists, so it is known right after partitioning:

  row r of partition p, k = partitions != p that need r as a boundary row:
      per backward layer: k read-modify-writes (by others) + 1 write (owner)
  page of partition p, w = partitions != p that need any row on the page:
      per backward layer: w page reads + w page programs caused by others
      (the first write of a page in a pass is fresh, every later one is a
      read-modify-write; the owner writes all of its pages, so exactly the
      w other writers cause RMWs, whatever the order)

DRAM write-back cache (dram_cache_profile): the order is fixed, so a page
of partition p is open from its first writer to its last one (min / max of p
and its other writers). Kept in DRAM for that interval, it is read never and
programmed once; the peak number of pages open at the same time is the DRAM
that removes every read-modify-write.

Rows are counted in the final row order (after row_order='grouped'), which is
the order they are stored in on the SSD.

numpy only (torch tensors are accepted as input), so it runs without a GPU.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _np(t: Any) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return t.astype(np.int64, copy=False)
    return t.cpu().numpy().astype(np.int64, copy=False)


def grad_access_profile(
    partition_sizes: Sequence[int],
    boundaries: Sequence[Sequence[Optional[Any]]],
    rows_per_page: int = 0,
) -> Dict[str, Any]:
    """Per row and per page counts of the updates other partitions make.

    boundaries[dst][src]: local rows of src that dst needs (None / empty if none).
    rows_per_page: gradient rows per flash page; 0 skips the page counts.

    Returns:
      k[p]:        int array per partition, consumers of each local row
      writers[p]:  int array per partition, other partitions writing each page
                   (only with rows_per_page)
      matrix:      [P, P] int, matrix[src, dst] = rows of src that dst updates
      page_matrix: [P, P] int, pages of src that dst updates (with rows_per_page)
    """
    P = len(partition_sizes)
    sizes = [int(s) for s in partition_sizes]
    k = [np.zeros(s, dtype=np.int64) for s in sizes]
    matrix = np.zeros((P, P), dtype=np.int64)
    use_pages = rows_per_page > 0
    if use_pages:
        npages = [-(-s // rows_per_page) for s in sizes]
        writers = [np.zeros(n, dtype=np.int64) for n in npages]
        # first / last partition writing each page (the owner writes all of them)
        first = [np.full(n, p, dtype=np.int64) for p, n in enumerate(npages)]
        last = [np.full(n, p, dtype=np.int64) for p, n in enumerate(npages)]
        page_matrix = np.zeros((P, P), dtype=np.int64)

    for dst in range(P):
        row = boundaries[dst]
        if row is None:
            continue
        for src in range(P):
            b = row[src] if src < len(row) else None
            if src == dst or b is None or len(b) == 0:
                continue
            rows = np.unique(_np(b))
            k[src][rows] += 1
            matrix[src, dst] = rows.size
            if use_pages:
                pg = np.unique(rows // rows_per_page)
                writers[src][pg] += 1
                first[src][pg] = np.minimum(first[src][pg], dst)
                last[src][pg] = np.maximum(last[src][pg], dst)
                page_matrix[src, dst] = pg.size

    out: Dict[str, Any] = {"k": k, "matrix": matrix, "rows_per_page": rows_per_page}
    if use_pages:
        out["writers"] = writers
        out["first"] = first
        out["last"] = last
        out["page_matrix"] = page_matrix
    return out


def _occupancy(first: np.ndarray, last: np.ndarray, steps: int) -> np.ndarray:
    """Pages open during each partition's step (interval [first, last])."""
    d = (np.bincount(first, minlength=steps + 1)
         - np.bincount(last + 1, minlength=steps + 1))
    return np.cumsum(d)[:steps]


def _fit_prefix(first: np.ndarray, last: np.ndarray, steps: int, cap: int) -> int:
    """Longest prefix of the pages whose intervals never exceed cap open pages."""
    n = first.size
    if cap <= 0 or n == 0:
        return 0
    if _occupancy(first, last, steps).max() <= cap:
        return n
    lo, hi = 0, n                       # prefix lo fits, prefix hi does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _occupancy(first[:mid], last[:mid], steps).max() <= cap:
            lo = mid
        else:
            hi = mid
    return lo


def dram_cache_profile(prof: Dict[str, Any], page_bytes: int,
                       budgets_bytes: Sequence[int]) -> Dict[str, Any]:
    """Flash traffic of one backward layer with a DRAM write-back cache for
    gradient pages (needs grad_access_profile(..., rows_per_page > 0)).

    A cached page is held from its first writer to its last writer, then
    programmed once: its w RMW reads and w extra programs disappear. Pages
    with w = 0 are written once by their owner and never need the cache.
    With a budget smaller than the peak, pages are taken by most writers
    first (ties: shorter interval first), the longest run of that order that
    never holds more than budget // page_bytes pages at once.

    Returns peak open pages / bytes, total pages, RMWs without a cache, and
    per budget: pages kept, RMW reads left, programs.
    """
    P = len(prof["writers"])
    w = np.concatenate(prof["writers"])
    first = np.concatenate(prof["first"])
    last = np.concatenate(prof["last"])
    n_pages = int(w.size)
    hot = w > 0
    w, first, last = w[hot], first[hot], last[hot]
    rmw = int(w.sum())
    peak = int(_occupancy(first, last, P).max()) if w.size else 0

    order = np.lexsort((last - first, -w))         # most writers first
    w, first, last = w[order], first[order], last[order]
    cum_w = np.concatenate(([0], np.cumsum(w)))
    rows = []
    for b in budgets_bytes:
        cap = int(b // page_bytes)
        k = _fit_prefix(first, last, P, cap)
        saved = int(cum_w[k])
        rows.append({"bytes": int(b), "cap": cap, "kept": k,
                     "rmw_left": rmw - saved, "programs": n_pages + rmw - saved})
    return {"peak_pages": peak, "peak_bytes": peak * page_bytes, "pages": n_pages,
            "rmw": rmw, "programs_no_cache": n_pages + rmw, "budgets": rows}


def _gib(b: float) -> str:
    return f"{b / 2**30:.2f} GiB" if b >= 2**30 else f"{b / 2**20:.1f} MiB"


def _format_dram(d: Dict[str, Any], n_rows: int, row_bytes: int) -> List[str]:
    L = ["  DRAM write-back cache for gradient pages (a page stays from its first to its "
         "last writer, then is programmed once):",
         f"    whole layer in DRAM: {_gib(n_rows * row_bytes)} ({n_rows:,} rows x {row_bytes} B); "
         f"pages open at once (peak): {d['peak_pages']:,} = {_gib(d['peak_bytes'])} "
         f"-> no read-modify-writes",
         f"    {'DRAM':>12} {'pages kept':>11} {'RMW reads left':>15} {'programs':>12} "
         f"{'vs no cache':>12}"]
    base = max(1, d["programs_no_cache"])
    rmw = max(1, d["rmw"])
    L.append(f"    {'none':>12} {0:>11,} {d['rmw']:>9,} {1:>5.0%} {d['programs_no_cache']:>12,} "
             f"{1:>12.0%}")
    rows = sorted(d["budgets"], key=lambda r: r["bytes"])
    for r in rows:
        L.append(f"    {_gib(r['bytes']):>12} {r['kept']:>11,} {r['rmw_left']:>9,} "
                 f"{r['rmw_left'] / rmw:>5.0%} {r['programs']:>12,} {r['programs'] / base:>12.0%}")
    return L


def _buckets(max_v: int) -> List[tuple]:
    """0, 1, 2, 3, 4-7, 8-15, ... up to max_v."""
    out = [(0, 0), (1, 1), (2, 2), (3, 3)]
    lo = 4
    while lo <= max_v:
        out.append((lo, 2 * lo - 1))
        lo *= 2
    return [(a, b) for a, b in out if a <= max(max_v, 0)]


def _label(a: int, b: int) -> str:
    return str(a) if a == b else f"{a}-{b}"


def _hist(values: np.ndarray, title: str, unit: str, what: str) -> List[str]:
    """Histogram of values (consumers / writers): share of items, share of updates."""
    tot_items = max(1, values.size)
    tot_upd = max(1, int(values.sum()))
    lines = [f"  {title}",
             f"    {'count':>7} {unit:>12} {'share':>7} {what:>14} {'cum. ' + what:>18}"]
    cum = 0
    # highest first: the hot rows / pages are the ones that matter
    for a, b in reversed(_buckets(int(values.max()) if values.size else 0)):
        m = (values >= a) & (values <= b)
        n = int(m.sum())
        if n == 0:
            continue
        upd = int(values[m].sum())
        cum += upd
        lines.append(f"    {_label(a, b):>7} {n:>12,} {n / tot_items:>7.1%} "
                     f"{upd / tot_upd:>14.1%} {cum / tot_upd:>18.1%}")
    return lines


def _concentration(values: np.ndarray) -> str:
    tot = int(values.sum())
    if tot == 0 or values.size == 0:
        return "no updates"
    srt = np.sort(values)[::-1]
    parts = []
    for frac in (0.001, 0.01, 0.1):
        n = max(1, int(round(srt.size * frac)))
        parts.append(f"top {frac:.1%} get {int(srt[:n].sum()) / tot:.0%}")
    return ", ".join(parts)


def format_grad_access_profile(
    prof: Dict[str, Any],
    boundaries: Sequence[Sequence[Optional[Any]]],
    perm: Optional[Any] = None,
    ptr: Optional[Any] = None,
    top: int = 20,
    row_bytes: int = 0,
    page_bytes: int = 0,
    dram: Optional[Dict[str, Any]] = None,
    grad_dedup: Optional[bool] = None,
) -> str:
    """Report of grad_access_profile(): totals, distributions, per partition
    (sorted by updates), the `top` rows with the most updates, and the
    DRAM cache table when `dram` (dram_cache_profile()) is given.
    grad_dedup: the run's gradient mode, named in the header (None: not shown)."""
    k_list: List[np.ndarray] = prof["k"]
    P = len(k_list)
    rpp = prof["rows_per_page"]
    w_list: Optional[List[np.ndarray]] = prof.get("writers")
    k_all = np.concatenate(k_list) if k_list else np.zeros(0, dtype=np.int64)
    n_rows = k_all.size
    row_upd = int(k_all.sum())
    hot_rows = int((k_all > 0).sum())

    L: List[str] = []
    L.append("Gradient access profile (updates by other partitions, per backward layer)")
    if grad_dedup is True:
        L.append("  this run: --grad_dedup (sum on write): every page update below is a "
                 "read-modify-write")
    elif grad_dedup is False:
        L.append("  this run: default (sum on read): a row with k updates is stored k+1 times "
                 "and read k+1 times by its owner;")
        L.append("  the page and DRAM sections show what --grad_dedup (sum on write) would do")
    if rpp:
        L.append(f"  {row_bytes} B rows, {rpp} rows per {page_bytes // 1024} KiB flash page")
    L.append(f"  rows: {n_rows:,}, updated by another partition: {hot_rows:,} "
             f"({hot_rows / max(1, n_rows):.1%}), row updates: {row_upd:,} "
             f"(max {int(k_all.max()) if n_rows else 0} partitions on one row)")
    L.append(f"  row updates concentration: {_concentration(k_all)}")
    if w_list is not None:
        w_all = np.concatenate(w_list) if w_list else np.zeros(0, dtype=np.int64)
        pg_upd = int(w_all.sum())
        L.append(f"  pages: {w_all.size:,}, read-modify-written: {int((w_all > 0).sum()):,} "
                 f"({(w_all > 0).mean() if w_all.size else 0:.1%}), page RMWs: {pg_upd:,} "
                 f"(= {pg_upd:,} page reads + {pg_upd:,} programs; owners add "
                 f"{w_all.size:,} programs)")
        L.append(f"  page RMW concentration: {_concentration(w_all)}")
    L.append("")
    L += _hist(k_all, "rows by number of other partitions that update them (k):",
               "rows", "row updates")
    if w_list is not None:
        L.append("")
        L += _hist(w_all, "pages by number of other partitions that update them (w):",
                   "pages", "page RMWs")
        if dram is not None:
            L.append("")
            L += _format_dram(dram, n_rows, row_bytes)

    # Per partition, most updated first.
    L.append("")
    L.append("  per partition (sorted by " + ("page RMWs" if w_list is not None else "row updates")
             + "; 'top updaters' = partitions adding the most rows into it):")
    hdr = f"    {'pid':>5} {'rows':>10} {'k>0':>7} {'max k':>6} {'row upd':>10}"
    if w_list is not None:
        hdr += f" {'pages':>8} {'RMW pg':>7} {'page RMWs':>10} {'max w':>6}"
    hdr += "  top updaters (pid:rows)"
    L.append(hdr)
    mat = prof["matrix"]
    stats = []
    for p in range(P):
        k = k_list[p]
        s = {"pid": p, "rows": k.size, "hot": int((k > 0).sum()),
             "maxk": int(k.max()) if k.size else 0, "upd": int(k.sum())}
        if w_list is not None:
            w = w_list[p]
            s.update(pages=w.size, rmw_pages=int((w > 0).sum()), pupd=int(w.sum()),
                     maxw=int(w.max()) if w.size else 0)
        stats.append(s)
    key = "pupd" if w_list is not None else "upd"
    for s in sorted(stats, key=lambda s: (-s[key], s["pid"])):
        p = s["pid"]
        line = (f"    {p:>5} {s['rows']:>10,} {s['hot'] / max(1, s['rows']):>7.1%} "
                f"{s['maxk']:>6} {s['upd']:>10,}")
        if w_list is not None:
            line += (f" {s['pages']:>8,} {s['rmw_pages'] / max(1, s['pages']):>7.1%} "
                     f"{s['pupd']:>10,} {s['maxw']:>6}")
        order = np.argsort(-mat[p], kind="stable")[:3]
        line += "  " + " ".join(f"{int(d)}:{int(mat[p, d]):,}" for d in order if mat[p, d] > 0)
        L.append(line)

    # Hottest rows overall.
    if top > 0 and row_upd > 0:
        offs = np.concatenate(([0], np.cumsum([k.size for k in k_list])))
        n = min(top, hot_rows)
        idx = np.argpartition(-k_all, n - 1)[:n] if n < k_all.size else np.arange(k_all.size)
        idx = idx[np.lexsort((idx, -k_all[idx]))][:n]    # k desc, then position
        perm_np = _np(perm) if perm is not None else None
        ptr_np = _np(ptr) if ptr is not None else offs
        L.append("")
        L.append(f"  top {n} rows by updates from other partitions:")
        hdr = f"    {'rank':>4} {'pid':>5} {'row':>9} {'node':>11} {'k':>4}"
        if w_list is not None:
            hdr += f" {'page':>7} {'w':>4}"
        hdr += "  updated by"
        L.append(hdr)
        pids = np.searchsorted(offs, idx, side="right") - 1
        rows = idx - offs[pids]
        users = _updaters(boundaries, sizes=[k.size for k in k_list],
                          top=list(zip(pids.tolist(), rows.tolist())))
        for rank, (g, p, r) in enumerate(zip(idx.tolist(), pids.tolist(), rows.tolist()), 1):
            node = int(perm_np[int(ptr_np[p]) + r]) if perm_np is not None else -1
            line = f"    {rank:>4} {p:>5} {r:>9,} {node:>11,} {int(k_all[g]):>4}"
            if w_list is not None:
                line += f" {r // rpp:>7,} {int(w_list[p][r // rpp]):>4}"
            u = users[(p, r)]
            shown = ",".join(map(str, u[:16])) + (",..." if len(u) > 16 else "")
            line += f"  {shown}"
            L.append(line)
    return "\n".join(L)


def _updaters(boundaries, sizes: List[int], top: List[tuple]) -> Dict[tuple, List[int]]:
    """(pid, row) -> partitions that need that row, for the listed rows only.
    One pass over the boundary lists of the partitions involved."""
    out: Dict[tuple, List[int]] = {t: [] for t in top}
    by_src: Dict[int, List[int]] = {}
    for p, r in top:
        by_src.setdefault(p, []).append(r)
    for src, rs in by_src.items():
        rs = np.asarray(rs, dtype=np.int64)
        mark = np.zeros(sizes[src], dtype=bool)
        for dst in range(len(boundaries)):
            row = boundaries[dst]
            b = row[src] if row is not None and src < len(row) else None
            if dst == src or b is None or len(b) == 0:
                continue
            mark[:] = False
            mark[_np(b)] = True
            for r in rs[mark[rs]].tolist():
                out[(src, r)].append(dst)
    return out


def print_grad_access_profile(
    partition_sizes: Sequence[int],
    boundaries: Sequence[Sequence[Optional[Any]]],
    perm: Optional[Any] = None,
    ptr: Optional[Any] = None,
    top: int = 20,
    row_bytes: int = 0,
    page_bytes: int = 16384,
    dram_budgets_gb: Sequence[float] = (1.0, 4.0, 16.0),
    grad_dedup: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute and print the profile; returns grad_access_profile()'s result.
    row_bytes = 0 (or not dividing page_bytes) prints rows only, no pages
    and no DRAM table. The DRAM table always adds the peak (no-RMW) size."""
    t0 = time.time()
    rpp = 0
    if row_bytes > 0 and page_bytes > 0:
        if page_bytes % row_bytes == 0:
            rpp = page_bytes // row_bytes
        else:
            print(f"  gradient profile: {row_bytes} B rows do not divide the "
                  f"{page_bytes} B page; page counts skipped")
    prof = grad_access_profile(partition_sizes, boundaries, rpp)
    dram = None
    if rpp:
        budgets = [int(gb * 2**30) for gb in dram_budgets_gb if gb > 0]
        peak = dram_cache_profile(prof, page_bytes, [])["peak_bytes"]
        if peak and peak not in budgets:
            budgets.append(peak)
        dram = dram_cache_profile(prof, page_bytes, budgets)
    print(format_grad_access_profile(prof, boundaries, perm, ptr, top, row_bytes,
                                     page_bytes, dram, grad_dedup))
    print(f"  (gradient profile: {time.time() - t0:.1f}s)")
    return prof
