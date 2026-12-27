"""scripts/analyze_grad_copies.py: gradient copies per row and partition in the
duplicated (default) mode."""

import csv
import importlib.util
import os

import numpy as np
import torch

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze_grad_copies.py")
_spec = importlib.util.spec_from_file_location("analyze_grad_copies", _PATH)
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)

# p1 needs rows 1, 5 of p0; p2 needs row 5 of p0 and row 0 of p1
SIZES = [8, 4, 4]
BOUNDARIES = [
    [None, None, None],
    [torch.tensor([5, 1]), None, None],
    [torch.tensor([5]), torch.tensor([0]), None],
]


def test_copies_per_row_and_partition():
    d = gc.copies_profile(SIZES, BOUNDARIES, rpp=4)
    assert d["k"][0].tolist() == [0, 1, 0, 0, 0, 2, 0, 0]
    assert d["copies"].tolist() == [3, 1, 0]
    assert d["writes_for_others"].tolist() == [0, 2, 2]
    assert d["files"].tolist() == [3, 2, 1]
    # from1 = [4 own | 2 of p0], from2 = [4 own | 1 of p0 | 1 of p1]
    assert d["pages"].tolist() == [[2, 1, 1], [0, 1, 1], [0, 0, 1]]
    assert d["write_pages"].tolist() == [2, 2, 2]
    assert d["read_pages"].tolist() == [4, 2, 1]      # from2's second page is read twice


def test_block_pages_matches_row_ranges():
    rng = np.random.default_rng(0)
    for _ in range(20):
        P, rpp = 5, int(rng.integers(1, 6))
        sizes = rng.integers(1, 30, size=P)
        m = rng.integers(0, 12, size=(P, P))
        np.fill_diagonal(m, 0)
        got = gc.block_pages(sizes, m, rpp)
        for w in range(P):
            assert got[w, w] == len(set(np.arange(sizes[w]) // rpp))
            off = int(sizes[w])
            for p in range(P):
                if p != w:
                    assert got[p, w] == len(set(np.arange(off, off + m[p, w]) // rpp))
                    off += int(m[p, w])


def test_dram_fit_takes_the_lowest_cutoff_that_fits():
    k = np.array([0, 0, 1, 1, 1, 2, 5])
    fit = lambda rows, layers: gc.dram_fit(k, 1024, layers, rows * 1024)
    assert fit(4, 1) == {"cutoff": 2, "rows": 2, "copies": 7}     # k >= 1 would be 5 rows
    assert fit(5, 1) == {"cutoff": 1, "rows": 5, "copies": 10}
    assert fit(4, 2) == fit(2, 1) == {"cutoff": 2, "rows": 2, "copies": 7}
    assert fit(1, 3) == {"cutoff": None, "rows": 0, "copies": 0}


def test_cli_and_files(tmp_path, capsys):
    path = tmp_path / "c.pt"
    torch.save({"num_parts": 3, "partition_sizes": SIZES, "boundaries": BOUNDARIES,
                "perm": torch.arange(16).flip(0)}, path)
    out = tmp_path / "out"
    assert gc.main(["--cache", str(path), "--row-bytes", "4096", "--out", str(out)]) == 0
    assert "20 rows = 16 own + 4 copies" in capsys.readouterr().out
    top = list(csv.DictReader(open(out / "top_rows.csv")))
    assert [top[0][c] for c in ("owner", "row", "node", "k", "writers")] == ["0", "5", "10", "2", "1 2"]
    assert len(list(csv.DictReader(open(out / "pairs.csv")))) == 3
    assert np.load(out / "rows.npz")["k"].sum() == 4
