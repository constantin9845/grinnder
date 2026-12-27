#!/usr/bin/env python3
"""Offline: turn a downloaded edge list (Twitter-2010, Friendster, ...) into a
partition cache for training, and check that training fits on the SSD.

    python scripts/partition_edge_list.py --edges twitter-2010.txt.gz --name twitter
    python examples/train_edge_list.py --partitions data/grinnder_partitions/twitter_metis_64p.pt --hidden 128

Input (--edges):
  text, one "source target" pair of node ids per line, separated by spaces,
  tabs or commas; # and % header lines are skipped. Plain, .gz or .bz2. This
  covers SNAP, KONECT (out.*) and Matrix Market (.mtx) files. Unpack .tar and
  .zip archives first. WebGraph files (.graph / .properties) are not readable.
  .npy with shape [E, 2] or [2, E]

Steps. 1 and 2 are saved and reused by the next run (--redo starts over):
  1. <work>/<name>_{rowptr,col,nodes}.npy: node ids renumbered without gaps
     (nodes[i] = original id), every edge in both directions, duplicates and
     self-loops removed. RAM: about 25 bytes per input edge.
  2. <work>/<name>_<partitioner>_<P>p_part.npy: partition of every node.
     metis:    what the training scripts use; one thread, lots of RAM
     grinnder: grdpart's partitioner; multithreaded, about 10 bytes per edge
               of step 1, needs a power of 2 partitions, more copies than metis
     spinner:  same speed and RAM, but balances edges instead of nodes. For
               graphs with huge hubs (Twitter), where the other two can put a
               fifth of all edges in one partition, too many for the GPU
  3. The SSD space table (grinnder/stats/ssd_space.py) for --limit-gb.
     Gradients take a row per own and boundary node, so the space depends on
     the hidden size and on how many boundary rows the partitions have.
     --check-only stops here.
  4. <out>/<name>_<partitioner>_<P>p.pt: boundary rows and each partition's
     adjacency (GCN weights, self-loops), in the format of the training
     scripts' partition cache. About 12 bytes per edge of step 1, in RAM and on
     disk. Also works with analyze_grad_copies.py and replay_trace.py.

If no useful hidden size fits: fewer --parts (fewer copies, but each partition
needs more GPU memory), a smaller --feat-dim, or metis instead of grinnder.

Needs numpy and torch, plus torch-sparse or pyg-lib (metis) or grdpart (grinnder).
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import os
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from typing import Iterator, List, Optional, Tuple

import numpy as np

BLOCK_BYTES = 64 << 20          # text per parse task
STEP = 50_000_000               # edges per numpy step


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_npy(path: str, a: np.ndarray) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 1. edges

def open_text(path: str):
    low = path.lower()
    if low.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".zip", ".xz", ".zst", ".7z")):
        raise SystemExit(f"{path}: unpack it first and pass the edge list inside")
    if low.endswith((".graph", ".properties", ".offsets")):
        raise SystemExit(f"{path}: WebGraph format is not supported; convert it to a text edge "
                         "list or download the SNAP version")
    if low.endswith(".gz"):
        return gzip.open(path, "rb")
    if low.endswith(".bz2"):
        return bz2.open(path, "rb")
    return open(path, "rb")


def text_blocks(f, block_bytes: int = BLOCK_BYTES) -> Iterator[Tuple[bytes, int]]:
    """(whole lines, columns per line), without the header."""
    first, matrix_market = b"", False
    for line in f:
        if b"\0" in line:
            raise SystemExit("this looks like a binary file, not a text edge list")
        if line.startswith(b"%%MatrixMarket"):
            matrix_market = True
        if line.strip() and not line.startswith((b"#", b"%")):
            if matrix_market:                   # "rows columns entries"
                matrix_market = False
                continue
            first = line
            break
    ncols = len(first.replace(b",", b" ").split())
    if ncols < 2:
        raise SystemExit(f"expected two node ids per line, found {first[:80]!r}")
    rest = first
    while True:
        chunk = f.read(block_bytes)
        if not chunk:
            break
        chunk = rest + chunk
        cut = chunk.rfind(b"\n") + 1
        if cut:
            yield chunk[:cut], ncols
        rest = chunk[cut:]
    if rest.strip():
        yield rest, ncols


def parse_block(text: bytes, ncols: int) -> np.ndarray:
    """[E, 2] uint32 node ids. Raises if any line does not have ncols integers."""
    text = text.replace(b",", b" ").strip()
    if not text:
        return np.empty((0, 2), dtype=np.uint32)
    lines = text.count(b"\n") + 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # numpy only warns about text it cannot parse
        try:
            a = np.fromstring(text, dtype=np.int64, sep=" ")
        except (DeprecationWarning, ValueError) as e:
            raise ValueError(f"not a list of integers near {text[:80]!r}: {e}") from None
    if a.size != lines * ncols:
        raise ValueError(f"expected {ncols} integers per line near {text[:80]!r}")
    a = a.reshape(-1, ncols)[:, :2]
    if a.min() < 0 or a.max() >= 2 ** 32:
        raise ValueError("node ids must be between 0 and 2^32 - 1")
    return a.astype(np.uint32)


def read_text(path: str, workers: int, block_bytes: int = BLOCK_BYTES) -> List[np.ndarray]:
    chunks: List[np.ndarray] = []
    edges, last = 0, time.time()

    def add(a: np.ndarray) -> None:
        nonlocal edges, last
        chunks.append(a)
        edges += len(a)
        if time.time() - last > 15:
            last = time.time()
            log(f"  {edges:,} edges read")

    with open_text(path) as f:
        if workers <= 1:
            for text, ncols in text_blocks(f, block_bytes):
                add(parse_block(text, ncols))
        else:
            with ProcessPoolExecutor(workers) as pool:
                waiting: deque = deque()        # bounded: the file does not fit in RAM twice
                for text, ncols in text_blocks(f, block_bytes):
                    waiting.append(pool.submit(parse_block, text, ncols))
                    if len(waiting) >= workers + 2:
                        add(waiting.popleft().result())
                while waiting:
                    add(waiting.popleft().result())
    return chunks


def read_npy(path: str) -> List[np.ndarray]:
    a = np.load(path, mmap_mode="r")
    if a.ndim != 2 or 2 not in a.shape or a.dtype.kind not in "iu":
        raise SystemExit(f"{path}: expected integers with shape [E, 2] or [2, E], "
                         f"found {a.dtype} {a.shape}")
    if a.shape[1] != 2:
        a = a.T
    out = []
    for s in range(0, len(a), STEP):
        c = np.asarray(a[s:s + STEP])
        if c.min() < 0 or c.max() >= 2 ** 32:
            raise SystemExit(f"{path}: node ids must be between 0 and 2^32 - 1")
        out.append(c.astype(np.uint32))
    return out


def undirected_csr(chunks: List[np.ndarray], step: int = STEP
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rowptr, col, nodes): both directions of every edge, once, no self-loops.
    nodes[i] is the original id of node i. Empties `chunks` as it goes."""
    e = sum(len(c) for c in chunks)
    if e == 0:
        raise SystemExit("no edges found")
    used = np.zeros(int(max(c.max() for c in chunks if len(c))) + 1, dtype=bool)
    for c in chunks:
        used[c[:, 0]] = True
        used[c[:, 1]] = True
    nodes = np.flatnonzero(used)
    n = len(nodes)
    if n >= 2 ** 31:
        raise SystemExit(f"{n:,} nodes: at most 2^31 - 1 are supported")
    new_id = np.cumsum(used, dtype=np.int64) - 1
    del used

    # One sortable number per edge: source * n + target
    keys = np.empty(2 * e, dtype=np.int64)
    pos = 0
    for i in range(len(chunks)):
        c, chunks[i] = chunks[i], None
        u, v, m = new_id[c[:, 0]], new_id[c[:, 1]], len(c)
        keys[pos:pos + m] = u * n + v
        keys[pos + m:pos + 2 * m] = v * n + u
        pos += 2 * m
    chunks.clear()
    del new_id
    log(f"  sorting {2 * e:,} edges")
    keys.sort()

    # Drop repeats and self-loops (v * n + v = v * (n + 1)), in place
    m, prev = 0, -1
    for s in range(0, len(keys), step):
        k = keys[s:s + step]
        keep = np.empty(len(k), dtype=bool)
        keep[0] = k[0] != prev
        np.not_equal(k[1:], k[:-1], out=keep[1:])
        prev = int(k[-1])
        keep &= k % (n + 1) != 0
        k = k[keep]                             # a copy, so writing below is safe
        keys[m:m + len(k)] = k
        m += len(k)

    col = np.empty(m, dtype=np.int32)
    rowptr = np.zeros(n + 1, dtype=np.int64)
    for s in range(0, m, step):
        k = keys[s:min(s + step, m)]
        src = k // n
        col[s:s + len(k)] = k - src * n
        rowptr[1:] += np.bincount(src, minlength=n)
    np.cumsum(rowptr, out=rowptr)
    return rowptr, col, nodes


# ----------------------------------------------------------- 2. partitions

def available_gib() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return None


def check_installed(method: str) -> None:
    """Before the long steps: is the partitioner there in this Python?"""
    from importlib.util import find_spec
    need = ("torch_sparse", "pyg_lib") if method == "metis" else ("grdpart",)
    if not find_spec("torch") or not any(find_spec(m) for m in need):
        raise SystemExit(f"--partitioner {method} needs torch and {' or '.join(need)}, not found in "
                         f"{sys.executable}. Is the training environment active?")


def run_metis(rowptr, col, parts: int):
    """METIS k-way with the same settings as PyG's ClusterData."""
    import torch
    try:
        import torch_sparse  # noqa: F401  (registers the operator)
        return torch.ops.torch_sparse.partition(rowptr, col, None, parts, False)
    except (ImportError, OSError, AttributeError, RuntimeError) as e:
        first = e
    try:
        import pyg_lib
        return pyg_lib.partition.metis(rowptr, col, parts, recursive=False)
    except (ImportError, OSError, AttributeError, RuntimeError) as e:
        raise SystemExit(f"METIS is not available in {sys.executable}: "
                         f"torch-sparse: {first}; pyg-lib: {e}")


def run_grinnder(rowptr, col, parts: int, threads: int):
    """grdpart's partitioner with the training scripts' settings. Called on the
    CSR directly (GrinnderPartitioner would need the edges as a second copy),
    without its log (which copies all edges in every iteration)."""
    from grdpart._extension import load_grdpart_ext
    return load_grdpart_ext().grinnder(
        rowptr, col, parts, 1.1, 1.0, 50,       # capacity, beta, max_iter
        1e-4, 5, True, True, False, threads,    # halting eps, window, reuse_aware, refine, log
        None)


def run_spinner(rowptr, col, parts: int, threads: int):
    """grdpart's Spinner: every partition gets about the same number of edges."""
    from grdpart._extension import load_grdpart_ext
    return load_grdpart_ext().spinner(
        rowptr, col, parts, 1.1, 1.0, 50,       # capacity, beta, max_iter
        1e-4, 5, False, threads)                # halting eps, window, log


def check_parts(part: np.ndarray, n: int, parts: int) -> None:
    """METIS errors (e.g. out of memory) are not reported by its wrappers: the
    result is then whatever was in memory."""
    if (len(part) != n or part.min() < 0 or part.max() >= parts
            or (np.bincount(part, minlength=parts) == 0).any()):
        raise SystemExit("the partitioner failed: its result is not a partitioning into "
                         f"{parts} parts (most likely it ran out of memory)")


def partition(rowptr: np.ndarray, col: np.ndarray, parts: int, method: str,
              threads: int) -> np.ndarray:
    import torch
    n = len(rowptr) - 1
    free = available_gib()
    # metis keeps every coarser copy of the graph, and these graphs shrink slowly:
    # 80 to 160 bytes per edge by its data structures (Twitter: 185 GiB was too little)
    need = len(col) * (160 if method == "metis" else 10) / 2 ** 30
    log(f"  {free:.0f} GiB RAM available, rough estimate of the need: {need:.0f} GiB"
        if free is not None else f"  rough estimate of the RAM needed: {need:.0f} GiB")
    if free is not None and need > free:
        log("  WARNING: this may run out of memory"
            + ("; --partitioner grinnder needs far less" if method == "metis" else ""))
    rp = torch.from_numpy(np.array(rowptr, dtype=np.int64))
    c = torch.from_numpy(np.array(col, dtype=np.int64))
    if method == "metis":
        part = run_metis(rp, c, parts)
    else:
        run = run_grinnder if method == "grinnder" else run_spinner
        part = run(rp, c, parts, threads)
    part = part.cpu().numpy().astype(np.int64)
    check_parts(part, n, parts)
    return part.astype(np.int16)


# ----------------------------------------------------------- 3. boundaries

def find_boundaries(rowptr: np.ndarray, col: np.ndarray, part: np.ndarray, parts: int,
                    step: int = STEP):
    """(perm, ptr, boundaries), as in grinnder/data/partition.py: perm = nodes
    in partition order, boundaries[w][p] = local rows of p that w needs."""
    import torch
    n = len(part)
    perm = np.argsort(part, kind="stable")
    ptr = np.concatenate(([0], np.cumsum(np.bincount(part, minlength=parts))))

    needs = np.zeros((parts, n), dtype=bool)    # needs[w, v]: a node of w has neighbor v
    flat = needs.reshape(-1)
    s = 0
    while s < n:
        t = int(np.searchsorted(rowptr, rowptr[s] + step, side="right")) - 1
        t = min(n, max(t, s + 1))
        w = np.repeat(part[s:t].astype(np.int64), np.diff(rowptr[s:t + 1]))
        flat[w * n + col[rowptr[s]:rowptr[t]]] = True
        s = t

    boundaries = []
    for w in range(parts):
        pos = np.flatnonzero(needs[w][perm])
        cut = np.searchsorted(pos, ptr)
        boundaries.append([
            None if p == w or cut[p] == cut[p + 1]
            else torch.from_numpy((pos[cut[p]:cut[p + 1]] - ptr[p]).astype(np.int64))
            for p in range(parts)])
    return perm, ptr, boundaries


# ------------------------------------------------------------ 4. adjacencies

def build_adjacencies(rowptr: np.ndarray, col: np.ndarray, perm: np.ndarray, ptr: np.ndarray,
                      boundaries, step: int = STEP) -> list:
    """(rowptr, col, value) of every partition, as in grinnder/data/partition.py:
    one row per own node; columns are [own | rows of p0 | rows of p1 | ...];
    a self-loop per node; value = 1 / sqrt(degree(u) * degree(v)) over the full
    graph, self-loops counted (compute_gcn_norm)."""
    import torch
    n = len(perm)
    new = np.empty(n, dtype=np.int32)           # node -> position in perm
    new[perm] = np.arange(n, dtype=np.int32)
    degree = np.diff(rowptr) + 1                # with the self-loop
    norm = (1.0 / np.sqrt(degree)).astype(np.float32)
    column = np.zeros(n, dtype=np.int32)        # position in perm -> column, this partition

    out = []
    for w in range(len(ptr) - 1):
        nodes = perm[ptr[w]:ptr[w + 1]]
        own = len(nodes)
        column[ptr[w]:ptr[w + 1]] = np.arange(own)
        c = own
        for p, b in enumerate(boundaries[w]):
            if b is not None:
                column[ptr[p] + b.numpy()] = np.arange(c, c + len(b))
                c += len(b)

        rp = np.concatenate(([0], np.cumsum(degree[nodes])))
        cols = np.empty(rp[-1], dtype=np.int64)
        vals = np.empty(rp[-1], dtype=np.float32)
        s = 0
        while s < own:
            t = int(np.searchsorted(rp, rp[s] + step, side="right")) - 1
            t = min(own, max(t, s + 1))
            u = nodes[s:t]
            count = degree[u] - 1
            before = np.cumsum(count) - count
            i = np.arange(count.sum())
            v = col[i + np.repeat(rowptr[u] - before, count)]
            at = i + np.repeat(rp[s:t] - before, count)
            cols[at] = column[new[v]]
            vals[at] = np.repeat(norm[u], count) * norm[v]
            loop = rp[s + 1:t + 1] - 1          # the last entry of each row
            cols[loop] = np.arange(s, t)
            vals[loop] = norm[u] * norm[u]
            s = t
        out.append((torch.from_numpy(rp), torch.from_numpy(cols), torch.from_numpy(vals)))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Partition a downloaded edge list for "
                                             "training (see the top of this file).")
    ap.add_argument("--edges", required=True, help="edge list: text, .gz, .bz2, .mtx or .npy")
    ap.add_argument("--name", required=True, help="graph name, used in the file names")
    ap.add_argument("--parts", type=int, default=64, help="number of partitions (default 64)")
    ap.add_argument("--partitioner", choices=["metis", "grinnder", "spinner"],
                    default="metis",
                    help="metis (default) as in the training scripts, or grinnder: less RAM, "
                         "multithreaded, more copies; or spinner: as grinnder, but balances edges")
    ap.add_argument("--work", help="folder for the prepared graph (default data/<name>)")
    ap.add_argument("--out", default="data/grinnder_partitions",
                    help="folder for the result (default data/grinnder_partitions)")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1),
                    help="processes that parse text, threads of grinnder and spinner")
    ap.add_argument("--limit-gb", type=float, default=450,
                    help="SSD size in GB (10^9 bytes) for the space table (default 450)")
    ap.add_argument("--gpu-gb", type=float, default=0,
                    help="GPU memory in GB, to mark what does not fit in the table (e.g. 24)")
    ap.add_argument("--feat-dim", type=int, default=128,
                    help="input features per node, for the space table (default 128)")
    ap.add_argument("--num-classes", type=int, default=16, help="for the space table (default 16)")
    ap.add_argument("--num-layers", type=int, default=3, help="for the space table (default 3)")
    ap.add_argument("--check-only", action="store_true",
                    help="stop after the space table, do not write the partition cache")
    ap.add_argument("--redo", action="store_true", help="ignore files from earlier runs")
    a = ap.parse_args(argv)
    if not 2 <= a.parts <= 32767:
        ap.error("--parts must be between 2 and 32767")
    if a.partitioner == "grinnder" and a.parts & (a.parts - 1):
        ap.error("--partitioner grinnder needs a power of 2 for --parts")
    if a.workers < 1:
        ap.error("--workers must be at least 1")

    work = a.work or os.path.join("data", a.name)
    os.makedirs(work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.name}_{a.partitioner}_{a.parts}p"
    f_rowptr, f_col, f_nodes = (os.path.join(work, f"{a.name}_{x}.npy")
                                for x in ("rowptr", "col", "nodes"))
    f_part = os.path.join(work, f"{tag}_part.npy")
    f_out = os.path.join(a.out, f"{tag}.pt")

    if a.redo or not os.path.isfile(f_rowptr) or not os.path.isfile(f_part):
        check_installed(a.partitioner)

    # rowptr is written last: it marks a finished step 1
    if os.path.isfile(f_rowptr) and not a.redo:
        log(f"1/4 graph: using {f_rowptr}")
    else:
        log(f"1/4 graph: reading {a.edges}")
        chunks = (read_npy(a.edges) if a.edges.lower().endswith(".npy")
                  else read_text(a.edges, a.workers))
        log(f"  {sum(len(c) for c in chunks):,} edges in the file")
        rowptr, col, nodes = undirected_csr(chunks)
        # Everything after this step depends on it
        for name in os.listdir(work):
            if name.startswith(a.name + "_") and name.endswith("_part.npy"):
                os.remove(os.path.join(work, name))
        if os.path.isfile(f_rowptr):
            os.remove(f_rowptr)
        save_npy(f_col, col)
        save_npy(f_nodes, nodes)
        save_npy(f_rowptr, rowptr)
        del rowptr, col, nodes
    rowptr = np.load(f_rowptr)
    col = np.load(f_col, mmap_mode="r")
    n = len(rowptr) - 1
    log(f"  {n:,} nodes, {len(col):,} edges (both directions), {len(col) / n:.1f} per node, "
        f"max {int(np.diff(rowptr).max()):,}")

    if os.path.isfile(f_part) and not a.redo:
        log(f"2/4 partitions: using {f_part}")
        part = np.load(f_part)
        check_parts(part, n, a.parts)
    else:
        log(f"2/4 partitions: {a.partitioner}, {a.parts} parts (prints nothing until it is done)")
        part = partition(rowptr, col, a.parts, a.partitioner, a.workers)
        save_npy(f_part, part)

    log("3/4 boundary rows")
    perm, ptr, boundaries = find_boundaries(rowptr, col, part, a.parts)
    sizes = np.diff(ptr).tolist()
    extra = [sum(len(b) for b in row if b is not None) for row in boundaries]
    expanded = [s + e for s, e in zip(sizes, extra)]
    # adjacency entries per partition, self-loops included
    nnz = np.add.reduceat((np.diff(rowptr) + 1)[perm], ptr[:-1]).tolist()
    log(f"  partition sizes {min(sizes):,} to {max(sizes):,}; largest adjacency {max(nnz):,} "
        f"edges; {sum(extra):,} copies, {sum(extra) / n:.2f} per row")
    from grinnder.stats.ssd_space import print_fit
    copies = [sum(len(row[p]) for row in boundaries if row[p] is not None)
              for p in range(a.parts)]
    best = print_fit(sizes, expanded, nnz, copies, a.feat_dim, a.num_classes, a.num_layers,
                     a.limit_gb * 1e9, a.gpu_gb * 1e9)
    print(f"  largest hidden size that fits: {best}\n" if best else
          "  none of these fits: try fewer --parts or a smaller --feat-dim\n", flush=True)
    if a.check_only:
        return 0

    log("4/4 adjacencies")
    adj = build_adjacencies(rowptr, col, perm, ptr, boundaries)
    import torch
    torch.save({
        "version": 1,                           # PARTITION_CACHE_VERSION
        "num_nodes": n, "input_num_edges": len(col), "num_edges": sum(nnz),
        "num_parts": a.parts, "partitioner": a.partitioner,
        "partition_sizes": sizes, "expanded_sizes": expanded,
        "adj_csr": adj, "boundaries": boundaries,
        "perm": torch.from_numpy(perm), "ptr": torch.from_numpy(ptr),
    }, f_out + ".tmp")
    os.replace(f_out + ".tmp", f_out)
    log(f"saved {f_out}")
    print(f"\nnext: python examples/train_edge_list.py --partitions {f_out} "
          f"--hidden {best or 'H'} --feat_dim {a.feat_dim} --num_classes {a.num_classes} "
          f"--num_layers {a.num_layers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
