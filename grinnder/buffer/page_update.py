"""Page planning for adding gradient rows into the owners' gradient tensors
(grad_dedup, HostBuffer._accumulate_rmw) without programming a flash page twice.

Flash programs whole pages, and a programmed page cannot be written again
without an erase. So rows are not written one by one: every page that holds
one of the rows is staged whole on the GPU, the rows are added into it, and
the whole page is written to a fresh physical page (FTL.prepare_write). A page
that already holds partial sums from an earlier writer in this pass is read
first, so its other rows keep their values; a page touched for the first
time in the pass starts from zeros.

numpy only, so it can be tested without a GPU.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np


class PagePart(NamedTuple):
    src: int                 # partition owning the pages
    pages: np.ndarray        # page indices within src's gradient tensor, sorted, unique
    slots: np.ndarray        # staging slot of each page (slot k = rows [k*rpp, (k+1)*rpp))
    old: np.ndarray          # bool per page: holds earlier partial sums, read it first


class PagePlan(NamedTuple):
    parts: List[PagePart]
    slot_rows: np.ndarray    # per gradient row (input order): its row in the staging buffer
    n_slots: int             # staging pages; the buffer has n_slots * rpp rows


def plan_page_update(
    segments: Sequence[Tuple[int, np.ndarray]],
    rows_per_page: int,
    page_written: List[Optional[np.ndarray]],
    part_sizes: Sequence[int],
) -> PagePlan:
    """Plan one partition's update.

    segments: (src, local rows of src), in the gradient's row order; rows of
              one segment are unique.
    page_written[src]: bool per page of src, True once written in this pass.
              Created when None and updated in place (the pages of this
              update count as written afterwards).
    """
    parts: List[PagePart] = []
    slot_rows: List[np.ndarray] = []
    slot = 0
    for src, rows in segments:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            continue
        written = page_written[src]
        if written is None:
            written = np.zeros(-(-int(part_sizes[src]) // rows_per_page), dtype=bool)
            page_written[src] = written
        pages, inv = np.unique(rows // rows_per_page, return_inverse=True)
        slots = slot + np.arange(pages.size, dtype=np.int64)
        old = written[pages]                     # copy, before marking
        written[pages] = True
        parts.append(PagePart(src, pages, slots, old))
        slot_rows.append(slots[inv] * rows_per_page + rows % rows_per_page)
        slot += pages.size
    rows_out = np.concatenate(slot_rows) if slot_rows else np.empty(0, dtype=np.int64)
    return PagePlan(parts, rows_out, slot)
