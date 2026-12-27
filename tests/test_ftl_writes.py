"""FTL.prepare_write: rewrites go to fresh physical pages, never to a
programmed one. Needs torch (ftl.py imports it); no device or GPU."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ftl_mod = pytest.importorskip("grinnder.ftl.ftl")


@pytest.fixture
def ftl(monkeypatch):
    monkeypatch.setattr(ftl_mod, "_load_ops", lambda: None)
    monkeypatch.setattr(ftl_mod.FTL, "open_device", lambda self, device="": -1)
    f = ftl_mod.FTL(device="none")
    f.device_fd = None           # nothing to close
    return f


def _map(ftl, name, pages):
    rows = pages * ftl.page_size // 4
    return ftl.map_tensor(name, torch.empty((rows,), dtype=torch.float32, device="meta"))


def test_first_write_in_place_rewrite_moves(ftl):
    _map(ftl, "a", 3)
    mapped = ftl.get_tensor_dev_lbas("a").copy()
    first = ftl.prepare_write("a")
    assert list(first) == list(mapped)           # not programmed yet: where mapped
    second = ftl.prepare_write("a")
    assert set(second).isdisjoint(set(first))    # moved to fresh pages
    assert list(ftl.get_tensor_dev_lbas("a")) == list(second)   # cache follows the move
    assert ftl.programmed.sum() == 6
    assert ftl.valid.sum() == 3                  # old pages invalid, still used (no GC)


def test_partial_page_write_moves_only_those_pages(ftl):
    _map(ftl, "g", 4)
    ftl.prepare_write("g", [1, 3])
    before = ftl.get_tensor_dev_lbas("g").copy()
    out = ftl.prepare_write("g", [3, 0])         # 3 programmed -> moves, 0 fresh -> in place
    after = ftl.get_tensor_dev_lbas("g")
    assert out[1] == before[0] and after[0] == before[0]
    assert out[0] == after[3] and after[3] != before[3]
    assert after[1] == before[1] and after[2] == before[2]
    assert ftl.programmed[(after // ftl.nsec).astype(np.int64)][[0, 1, 3]].all()


def test_duplicate_pages_rejected(ftl):
    _map(ftl, "g", 2)
    with pytest.raises(ValueError):
        ftl.prepare_write("g", [1, 1])


def test_other_tensors_keep_their_cache(ftl):
    _map(ftl, "a", 2)
    _map(ftl, "b", 2)
    b = ftl.get_tensor_dev_lbas("b")
    ftl.prepare_write("a")
    ftl.prepare_write("a")
    assert ftl.get_tensor_dev_lbas("b") is b     # moving a does not touch b


def test_row_offsets_smaller_than_a_sector(ftl):
    _map(ftl, "r", 2)
    base = ftl.get_tensor_dev_lbas("r").astype(np.int64) * ftl.sector_size
    # 256 B rows (64 fp32 values): two per sector, 64 per 16 KiB page
    got = ftl.get_row_file_offsets("r", [0, 1, 63, 64], 256)
    assert list(got) == [base[0], base[0] + 256, base[0] + 63 * 256, base[1]]
    with pytest.raises(ValueError):
        ftl.get_row_file_offsets("r", [0], 384)
