"""AdjacencyStore: the per-partition CSR kept on the SSD, read on every use."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from grinnder.storage.backend import StorageBackend

# (numel, dtype) of one stored array; None for an absent array (value of an
# unweighted adjacency).
_ArrayMeta = Optional[Tuple[int, torch.dtype]]

CSR_PARTS = ("rowptr", "col", "value")


class AdjacencyStore:
    """Every partition's adjacency (rowptr, col, value) on the SSD.

    Written once through the backend when constructed, then read back to the
    GPU each time a layer needs it (forward, and again when backward
    recomputes the layer). Keeps no host copy, so the caller can drop the
    graph's in-RAM CSR afterwards.

    ours: on the raw device through the host FTL; reads go SSD -> GPU.
    base: one file per array under storage_dir; reads go file -> pinned
          staging -> GPU.
    """

    def __init__(self, backend: StorageBackend, adj_csr: Sequence[Optional[Tuple]]):
        self._backend = backend
        self._meta: List[Tuple[_ArrayMeta, ...]] = []
        self.nbytes = 0
        # Largest single partition: the biggest read, and the GPU peak of the
        # adjacency (before torch_sparse adds its backward index arrays).
        self.largest_nbytes = 0
        self.largest_pid = 0
        for pid, adj in enumerate(adj_csr):
            if adj is None:
                raise ValueError(
                    f"Partition {pid} has no in-RAM adjacency to store: an earlier "
                    "Trainer released it. Build the graph again, or set "
                    "release_host_adjacency=False to reuse one graph for several "
                    "Trainers."
                )
            entry = []
            part_nbytes = 0
            for name, array in zip(CSR_PARTS, adj):
                if array is None:
                    entry.append(None)
                    continue
                array = array.detach().contiguous()
                if array.numel() > 0:   # the FTL cannot map an empty tensor
                    handle = backend.host_write(array, self.file_id(name, pid))
                    backend.wait(handle)   # base: io_uring handle; ours: None
                entry.append((array.numel(), array.dtype))
                part_nbytes += array.numel() * array.element_size()
            self._meta.append(tuple(entry))
            self.nbytes += part_nbytes
            if part_nbytes > self.largest_nbytes:
                self.largest_nbytes, self.largest_pid = part_nbytes, pid

    @staticmethod
    def file_id(name: str, pid: int) -> str:
        return f"adj_{name}_p{pid}"

    @property
    def num_parts(self) -> int:
        return len(self._meta)

    def load(self, pid: int, device) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Read partition pid's (rowptr, col, value) into new tensors on
        `device`. Returns once the data is there."""
        arrays: List[Optional[Tensor]] = []
        reads = []
        for name, meta in zip(CSR_PARTS, self._meta[pid]):
            if meta is None:
                arrays.append(None)
                continue
            numel, dtype = meta
            out = torch.empty(numel, dtype=dtype, device=device)
            if numel > 0:
                reads.append((self.file_id(name, pid), out))
            arrays.append(out)
        self._backend.read_to_gpu(reads, kind="adjacency")
        rowptr, col, value = arrays
        return rowptr, col, value
