"""grad_dedup page updates (grinnder/buffer/page_update.py): planning, and an
emulation of HostBuffer._accumulate_rmw on a flash device that refuses to
program a page twice. numpy only."""

import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "grinnder", "buffer", "page_update.py")
_spec = importlib.util.spec_from_file_location("page_update", _PATH)
pu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pu)
plan_page_update = pu.plan_page_update


def test_plan_pages_slots_and_rows():
    # 4 rows per page. src 0 has 10 rows (3 pages), src 1 has 8 rows (2 pages).
    written = [None, None]
    plan = plan_page_update(
        [(0, np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])), (1, np.array([6, 1]))],
        4, written, [10, 8],
    )
    assert plan.n_slots == 5
    p0, p1 = plan.parts
    assert (p0.src, list(p0.pages), list(p0.slots), list(p0.old)) == (0, [0, 1, 2], [0, 1, 2], [False] * 3)
    assert (p1.src, list(p1.pages), list(p1.slots), list(p1.old)) == (1, [0, 1], [3, 4], [False] * 2)
    # src 1 row 6 = page 1 (slot 4) offset 2; row 1 = page 0 (slot 3) offset 1
    assert list(plan.slot_rows) == list(range(10)) + [4 * 4 + 2, 3 * 4 + 1]
    assert list(written[0]) == [True] * 3
    assert list(written[1]) == [True, True]


def test_plan_marks_old_pages_and_skips_empty_segments():
    written = [None, None]
    plan_page_update([(1, np.array([0]))], 4, written, [4, 8])
    plan = plan_page_update([(0, np.array([], dtype=np.int64)), (1, np.array([7, 2]))], 4, written, [4, 8])
    assert written[0] is None                    # empty segment: nothing created
    (part,) = plan.parts
    assert list(part.pages) == [0, 1]
    assert list(part.old) == [True, False]       # page 0 was written by the first update
    assert list(plan.slot_rows) == [1 * 4 + 3, 0 * 4 + 2]


class FlashFTL:
    """Out-of-place page FTL like FTL.prepare_write, with a device that
    raises on a second program of a physical page."""

    def __init__(self):
        self.l2p = {}            # (src, page) -> physical page
        self.programmed = set()
        self.media = {}          # physical page -> page data
        self.next_page = 0
        self.moved = 0

    def map(self, src, n_pages):
        for p in range(n_pages):
            if (src, p) not in self.l2p:
                self.l2p[src, p] = self._fresh()

    def _fresh(self):
        self.next_page += 1
        return self.next_page - 1

    def addr(self, src, pages):
        return [self.l2p[src, int(p)] for p in pages]

    def prepare_write(self, src, pages):
        out = []
        for p in pages:
            phys = self.l2p[src, int(p)]
            if phys in self.programmed:
                phys = self._fresh()
                self.l2p[src, int(p)] = phys
                self.moved += 1
            assert phys not in self.programmed
            self.programmed.add(phys)
            out.append(phys)
        return out

    def program(self, phys, data):
        if phys in self.media:
            raise AssertionError(f"physical page {phys} programmed twice")
        self.media[phys] = data.copy()

    def read(self, phys, rpp, dim):
        # Never programmed: whatever is there (garbage), never zeros by luck.
        return self.media.get(phys, np.full((rpp, dim), np.nan)).copy()


def accumulate(ftl, written, part_sizes, rpp, segments, grad):
    """HostBuffer._accumulate_rmw with the GPU and SSD replaced by numpy."""
    dim = grad.shape[1]
    for src, rows in segments:
        if len(rows):
            ftl.map(src, -(-part_sizes[src] // rpp))
    plan = plan_page_update(segments, rpp, written, part_sizes)
    reads, writes = [], []
    for part in plan.parts:     # read addresses before prepare_write moves pages
        reads += zip(part.slots[part.old], ftl.addr(part.src, part.pages[part.old]))
        writes += zip(part.slots, ftl.prepare_write(part.src, part.pages))
    staging = np.zeros((plan.n_slots * rpp, dim))
    for slot, phys in reads:
        staging[slot * rpp:(slot + 1) * rpp] = ftl.read(phys, rpp, dim)
    np.add.at(staging, plan.slot_rows, grad)
    for slot, phys in writes:
        ftl.program(phys, staging[slot * rpp:(slot + 1) * rpp])
    return plan


def read_gradient(ftl, src, size, rpp, dim, touched):
    """HostBuffer._read_gradient_dedup: whole tensor, untouched rows zeroed."""
    n_pages = -(-size // rpp)
    out = np.concatenate([ftl.read(p, rpp, dim) for p in ftl.addr(src, range(n_pages))])[:size]
    out[~touched] = 0
    return out


def run_pass(ftl, rng, part_sizes, rpp, dim, n_boundary):
    """One backward layer: every partition adds its own rows and boundary rows
    of other partitions. Returns the reference sums and the touched masks."""
    n = len(part_sizes)
    written = [None] * n
    ref = [np.zeros((s, dim)) for s in part_sizes]
    touched = [np.zeros(s, bool) for s in part_sizes]
    programs = 0
    for pid in range(n):
        segments = [(pid, np.arange(part_sizes[pid]))]
        for j in range(n):
            if j != pid:
                k = min(n_boundary, part_sizes[j])
                segments.append((j, rng.choice(part_sizes[j], size=k, replace=False)))
        grad = rng.standard_normal((sum(len(r) for _, r in segments), dim))
        off = 0
        for src, rows in segments:
            ref[src][rows] += grad[off:off + len(rows)]
            touched[src][rows] = True
            off += len(rows)
        programs += accumulate(ftl, written, part_sizes, rpp, segments, grad).n_slots
    return ref, touched, programs


@pytest.mark.parametrize("rpp", [1, 4, 16])
def test_sums_correct_and_no_page_programmed_twice(rpp):
    rng = np.random.default_rng(rpp)
    part_sizes, dim = [37, 50, 23, 64], 3
    ftl = FlashFTL()
    for epoch in range(2):        # a second pass moves every page again
        before = len(ftl.media)
        ref, touched, programs = run_pass(ftl, rng, part_sizes, rpp, dim, n_boundary=9)
        # every page write went to a page never programmed (FlashFTL.program
        # raises otherwise); one program per staged page
        assert len(ftl.media) - before == programs
        for src, size in enumerate(part_sizes):
            got = read_gradient(ftl, src, size, rpp, dim, touched[src])
            np.testing.assert_allclose(got, ref[src], rtol=0, atol=1e-12)
    assert ftl.moved > 0


def test_rows_on_a_shared_page_keep_earlier_sums():
    # Two writers touch different rows of the same page: the second must read
    # the page first, else the first writer's row is lost.
    ftl, written, sizes, rpp = FlashFTL(), [None, None], [4, 4], 4
    accumulate(ftl, written, sizes, rpp, [(1, np.array([0]))], np.array([[1.0]]))
    plan = accumulate(ftl, written, sizes, rpp, [(1, np.array([3]))], np.array([[2.0]]))
    assert list(plan.parts[0].old) == [True]
    touched = np.array([True, False, False, True])
    got = read_gradient(ftl, 1, 4, rpp, 1, touched)
    assert list(got[:, 0]) == [1.0, 0.0, 0.0, 2.0]
