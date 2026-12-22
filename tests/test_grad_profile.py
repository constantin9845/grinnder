"""Gradient access profile (grinnder/stats/grad_profile.py). Its page counts
must match what HostBuffer._accumulate_rmw does: the page plan of every
partition, run in order 0..P-1. numpy only."""

import importlib.util
import os

import numpy as np


def _load(name, *parts):
    path = os.path.join(os.path.dirname(__file__), "..", "grinnder", *parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gp = _load("grad_profile", "stats", "grad_profile.py")
pu = _load("page_update", "buffer", "page_update.py")


def _random_graph(rng, P=5, max_size=40):
    sizes = [int(rng.integers(1, max_size)) for _ in range(P)]
    boundaries = []
    for dst in range(P):
        row = [None] * P
        for src in range(P):
            if src != dst and rng.random() < 0.7:
                n = int(rng.integers(0, sizes[src] + 1))
                row[src] = rng.choice(sizes[src], size=n, replace=False)   # unsorted
        boundaries.append(row)
    return sizes, boundaries


def test_row_consumers_and_matrix():
    sizes = [4, 3]
    # p1 needs rows 0, 2 of p0; p0 needs row 1 of p1
    boundaries = [[None, np.array([1])], [np.array([2, 0]), None]]
    prof = gp.grad_access_profile(sizes, boundaries)
    assert list(prof["k"][0]) == [1, 0, 1, 0]
    assert list(prof["k"][1]) == [0, 1, 0]
    assert prof["matrix"].tolist() == [[0, 2], [1, 0]]
    assert "writers" not in prof


def test_pages_match_page_plan():
    rng = np.random.default_rng(0)
    for _ in range(20):
        sizes, boundaries = _random_graph(rng)
        P = len(sizes)
        rpp = int(rng.integers(1, 6))
        prof = gp.grad_access_profile(sizes, boundaries, rpp)

        # Emulate one backward layer: partition pid adds its own rows, then
        # the boundary rows it took (ascending source); count RMW reads.
        written = [None] * P
        rmw = [np.zeros(-(-s // rpp), dtype=np.int64) for s in sizes]
        programs = 0
        for pid in range(P):
            segs = [(pid, np.arange(sizes[pid]))]
            segs += [(src, b) for src, b in enumerate(boundaries[pid])
                     if src != pid and b is not None and len(b)]
            plan = pu.plan_page_update(segs, rpp, written, sizes)
            for part in plan.parts:
                rmw[part.src][part.pages[part.old]] += 1
            programs += plan.n_slots
        for p in range(P):
            assert prof["writers"][p].tolist() == rmw[p].tolist()
        n_pages = sum(w.size for w in prof["writers"])
        assert programs == n_pages + sum(int(w.sum()) for w in prof["writers"])


def test_report_ranks_hottest_rows():
    sizes = [8, 8, 8]
    # row 5 of p0 is needed by both others, row 1 of p0 by one
    boundaries = [
        [None, None, None],
        [np.array([5, 1]), None, None],
        [np.array([5]), None, None],
    ]
    prof = gp.grad_access_profile(sizes, boundaries, rows_per_page=4)
    perm = np.arange(24)[::-1].copy()
    ptr = np.array([0, 8, 16, 24])
    out = gp.format_grad_access_profile(prof, boundaries, perm, ptr, top=5,
                                        row_bytes=4096, page_bytes=16384)
    lines = out.splitlines()
    i = next(n for n, l in enumerate(lines) if "top 2 rows" in l)
    first, second = lines[i + 2].split(), lines[i + 3].split()
    # rank pid row node k page w updated-by
    assert first[:7] == ["1", "0", "5", str(perm[5]), "2", "1", "2"]
    assert first[7] == "1,2"
    assert second[:5] == ["2", "0", "1", str(perm[1]), "1"]
    assert "page RMWs: 3" in out                  # page 1 of p0: 2 writers, page 0: 1


def test_no_boundaries_prints_without_top_rows():
    prof = gp.grad_access_profile([3, 2], [[None, None], [None, None]], 2)
    out = gp.format_grad_access_profile(prof, [[None, None], [None, None]], top=5,
                                        row_bytes=8192, page_bytes=16384)
    assert "row updates: 0" in out
    assert "rows by updates from other partitions" not in out


def test_dram_cache_hand_example():
    # p0, 4 rows per page: page 0 written by {0, 1} (open steps 0-1, w=1),
    # page 1 by {0, 1, 2} (open steps 0-2, w=2). 6 pages in all.
    boundaries = [
        [None, None, None],
        [np.array([5, 1]), None, None],
        [np.array([5]), None, None],
    ]
    prof = gp.grad_access_profile([8, 8, 8], boundaries, rows_per_page=4)
    d = gp.dram_cache_profile(prof, page_bytes=100, budgets_bytes=[0, 100, 200])
    assert (d["peak_pages"], d["peak_bytes"], d["pages"], d["rmw"]) == (2, 200, 6, 3)
    assert d["programs_no_cache"] == 9
    none, one, two = d["budgets"]
    assert (none["kept"], none["rmw_left"], none["programs"]) == (0, 3, 9)
    assert (one["kept"], one["rmw_left"], one["programs"]) == (1, 1, 7)   # page 1 (w=2) kept
    assert (two["kept"], two["rmw_left"], two["programs"]) == (2, 0, 6)
    out = gp.format_grad_access_profile(prof, boundaries, top=0, row_bytes=4096,
                                        page_bytes=16384, dram=d)
    assert "pages open at once (peak): 2" in out


def test_dram_cache_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        sizes, boundaries = _random_graph(rng)
        P = len(sizes)
        rpp = int(rng.integers(1, 6))
        prof = gp.grad_access_profile(sizes, boundaries, rpp)

        # writer set of every page, straight from the boundary lists
        pages = []
        for src in range(P):
            for pg in range(-(-sizes[src] // rpp)):
                ws = {src}
                for dst in range(P):
                    b = boundaries[dst][src]
                    if dst != src and b is not None and any(r // rpp == pg for r in b):
                        ws.add(dst)
                pages.append(ws)
        hot = [ws for ws in pages if len(ws) > 1]
        peak = max([sum(min(ws) <= t <= max(ws) for ws in hot) for t in range(P)] + [0])

        budgets = [0, 1, 2, 3, 5, 8, 10**6]
        d = gp.dram_cache_profile(prof, page_bytes=1, budgets_bytes=budgets)
        assert d["peak_pages"] == peak
        assert d["rmw"] == sum(len(ws) - 1 for ws in hot)
        left = [r["rmw_left"] for r in d["budgets"]]
        assert left == sorted(left, reverse=True)            # more DRAM never hurts
        assert left[0] == d["rmw"] and left[-1] == 0
        assert d["budgets"][-1]["programs"] == len(pages)    # every page programmed once
        full = gp.dram_cache_profile(prof, page_bytes=1, budgets_bytes=[peak])
        assert full["budgets"][0]["rmw_left"] == 0           # the peak is enough
        if peak:
            short = gp.dram_cache_profile(prof, page_bytes=1, budgets_bytes=[peak - 1])
            assert short["budgets"][0]["rmw_left"] > 0       # and needed
