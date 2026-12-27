"""scripts/partition_edge_list.py: edge list -> partition sizes and boundary rows."""

import gzip
import importlib.util
import os

import numpy as np
import pytest
import torch

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "partition_edge_list.py")
_spec = importlib.util.spec_from_file_location("partition_edge_list", _PATH)
pe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe)


def read(path, block_bytes):
    return np.concatenate(pe.read_text(str(path), 1, block_bytes)).tolist()


@pytest.mark.parametrize("block_bytes", [1, 7, 1 << 20])
def test_text_formats(tmp_path, block_bytes):
    want = [[10, 20], [20, 30], [7, 4000000000]]
    (tmp_path / "a.txt").write_text("# comment\n# From To\n10\t20\n20\t30\n7\t4000000000\n")
    (tmp_path / "b.csv").write_text("10,20\r\n20,30\r\n7,4000000000")       # no last newline
    (tmp_path / "c.mtx").write_text("%%MatrixMarket matrix coordinate pattern general\n% x\n"
                                    "9 9 3\n10 20\n20 30\n7 4000000000\n")
    (tmp_path / "d.txt").write_text("% konect\n10 20 1 5\n20 30 1 6\n7 4000000000 1 7\n")
    with gzip.open(tmp_path / "e.txt.gz", "wb") as f:
        f.write(b"10 20\n20 30\n7 4000000000\n")
    for name in ("a.txt", "b.csv", "c.mtx", "d.txt", "e.txt.gz"):
        assert read(tmp_path / name, block_bytes) == want, name


@pytest.mark.parametrize("text", ["1 2\n3\n4 5\n", "1 2\n3 x\n", "1 2\n3 -4\n"])
def test_bad_lines_are_an_error(tmp_path, text):
    (tmp_path / "a.txt").write_text(text)
    with pytest.raises(ValueError):
        read(tmp_path / "a.txt", 1 << 20)


@pytest.mark.parametrize("step", [1, 3, 1000])
def test_undirected_csr(step):
    # repeated edge, both directions given, self-loop, gaps in the ids
    chunks = [np.array([[5, 9], [9, 5], [5, 9]], dtype=np.uint32),
              np.array([[100, 5], [9, 9]], dtype=np.uint32)]
    rowptr, col, nodes = pe.undirected_csr(chunks, step)
    assert nodes.tolist() == [5, 9, 100]
    assert rowptr.tolist() == [0, 2, 3, 4]
    assert col.tolist() == [1, 2, 0, 0]


@pytest.mark.parametrize("step", [1, 10, 10**6])
def test_boundaries_match_brute_force(step):
    rng = np.random.default_rng(1)
    n, parts = 40, 4
    rowptr, col, nodes = pe.undirected_csr([rng.integers(0, n, (90, 2)).astype(np.uint32)])
    n = len(nodes)
    part = rng.permutation(np.arange(n) % parts).astype(np.int16)
    perm, ptr, boundaries = pe.find_boundaries(rowptr, col, part, parts, step)
    assert (np.diff(part[perm]) >= 0).all() and ptr[-1] == n
    for w in range(parts):
        need = {int(v) for u in range(n) if part[u] == w
                for v in col[rowptr[u]:rowptr[u + 1]] if part[v] != w}
        got = [int(perm[ptr[p] + r]) for p in range(parts) if boundaries[w][p] is not None
               for r in boundaries[w][p].tolist()]
        assert boundaries[w][w] is None
        assert len(got) == len(set(got)) and set(got) == need


@pytest.mark.parametrize("step", [1, 10, 10**6])
def test_adjacencies_match_brute_force(step):
    rng = np.random.default_rng(2)
    parts = 4
    rowptr, col, nodes = pe.undirected_csr([rng.integers(0, 40, (90, 2)).astype(np.uint32)])
    n = len(nodes)
    part = rng.permutation(np.arange(n) % parts).astype(np.int16)
    perm, ptr, boundaries = pe.find_boundaries(rowptr, col, part, parts)
    adj = pe.build_adjacencies(rowptr, col, perm, ptr, boundaries, step)
    deg = np.diff(rowptr) + 1
    for w in range(parts):
        columns = perm[ptr[w]:ptr[w + 1]].tolist()          # column -> node
        for p in range(parts):
            if boundaries[w][p] is not None:
                columns += perm[ptr[p] + boundaries[w][p].numpy()].tolist()
        rp, c, val = adj[w]
        assert rp.dtype == c.dtype == torch.int64 and val.dtype == torch.float32
        assert len(rp) == ptr[w + 1] - ptr[w] + 1 and rp[-1] == len(c) == len(val)
        for r in range(len(rp) - 1):
            u = int(perm[ptr[w] + r])
            got = {columns[i]: float(x) for i, x in zip(c[rp[r]:rp[r + 1]], val[rp[r]:rp[r + 1]])}
            want = {int(v): (deg[u] * deg[v]) ** -0.5
                    for v in [u, *col[rowptr[u]:rowptr[u + 1]]]}
            assert rp[r + 1] - rp[r] == len(want) and got == pytest.approx(want, rel=1e-5)


def test_failed_partitioning_is_detected():
    pe.check_parts(np.array([0, 1, 1]), 3, 2)
    for bad in ([0, 0, 0], [0, 1, 2], [-1, 0, 1]):
        with pytest.raises(SystemExit):
            pe.check_parts(np.array(bad), 3, 2)


def test_ssd_space():
    from grinnder.stats.ssd_space import max_epochs, ssd_space
    s = ssd_space([10, 6], [15, 8], [30, 20], [4, 8, 8, 2], page=1)
    assert s["adjacency"] == 8 * (11 + 7) + 12 * 50
    assert s["features"] == 4 * 16 * 4
    assert s["activations"] == 4 * 16 * (8 + 8 + 2)
    assert s["gradients"] == 4 * 23 * (8 + 8)               # own and boundary rows
    assert ssd_space([10, 6], [15, 8], [30, 20], [4, 8, 8, 2], "base", 1)["gradients"] == 4 * 16 * 16
    assert max_epochs(s, s["once"] + 2 * s["epoch"]) == 2
    assert max_epochs(s, s["once"] + 2 * s["epoch"] - 1) == 1
    assert max_epochs(s, 0) == 0
    assert ssd_space([1], [1], [1], [1, 1, 1])["epoch"] == 3 * 16384    # whole pages


def test_gpu_peak():
    from grinnder.stats.ssd_space import gpu_peak
    args = [10, 6], [15, 8], [300, 20], [4, 3]
    dims = [4, 8, 8, 2]
    # layer 1, partition 0: input + transformed input, sort of 300 entries, own
    # output gradient, and with pool 2 partition 1's input and gradient rows
    one = 15 * (32 + 32) + 60 * 300 + 10 * 32
    assert gpu_peak(*args, dims, 1) == one
    assert gpu_peak(*args, dims, 2) == one + 8 * 32 + (6 + 3) * 32


def test_cli_and_reuse(tmp_path, monkeypatch):
    # two triangles joined by the edge 2-3
    (tmp_path / "g.txt").write_text("0 1\n1 2\n2 0\n3 4\n4 5\n5 3\n2 3\n")
    calls = []

    def fake_metis(rowptr, col, parts):
        calls.append(parts)
        assert rowptr.dtype == col.dtype == torch.int64
        return torch.tensor([0, 0, 0, 1, 1, 1])

    monkeypatch.setattr(pe, "run_metis", fake_metis)
    monkeypatch.setattr(pe, "check_installed", lambda method: None)
    args = ["--edges", str(tmp_path / "g.txt"), "--name", "g", "--parts", "2", "--workers", "1",
            "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]
    assert pe.main(args) == 0
    c = torch.load(tmp_path / "out" / "g_metis_2p.pt", weights_only=False)
    assert c["partition_sizes"] == [3, 3] and c["expanded_sizes"] == [4, 4]
    assert c["boundaries"][0][1].tolist() == [0] and c["boundaries"][1][0].tolist() == [2]
    assert c["num_edges"] == 14 + 6 and [len(a[1]) for a in c["adj_csr"]] == [10, 10]
    assert pe.main(args) == 0 and calls == [2]              # second run reuses the partitions
    os.remove(tmp_path / "out" / "g_metis_2p.pt")
    assert pe.main(args + ["--check-only"]) == 0 and not os.listdir(tmp_path / "out")
    assert pe.main(args + ["--redo"]) == 0 and calls == [2, 2]


@pytest.mark.parametrize("backend", ["metis", "grinnder", "spinner"])
def test_real_partitioner(backend):
    if backend == "metis":
        if not (importlib.util.find_spec("torch_sparse") or importlib.util.find_spec("pyg_lib")):
            pytest.skip("no METIS")
    else:
        pytest.importorskip("grdpart")
    rng = np.random.default_rng(0)
    rowptr, col, nodes = pe.undirected_csr([rng.integers(0, 2000, (20000, 2)).astype(np.uint32)])
    part = pe.partition(rowptr, col, 4, backend, 2)
    assert len(part) == len(nodes) and set(part.tolist()) == {0, 1, 2, 3}
