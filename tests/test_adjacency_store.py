"""Tests for AdjacencyStore: the per-partition CSR written to and read from storage."""

import tempfile

import pytest
import torch

from grinnder.storage.adjacency import AdjacencyStore


class FakeBackend:
    """Stores host_write tensors in a dict; read_to_gpu copies them back."""

    def __init__(self):
        self.store = {}
        self.read_batches = []

    def host_write(self, tensor, file_id, async_=True):
        assert not tensor.is_cuda
        self.store[file_id] = tensor.clone()
        return None

    def wait(self, handle, key=None):
        return None

    def read_to_gpu(self, reads, kind="adjacency"):
        reads = list(reads)
        self.read_batches.append([file_id for file_id, _ in reads])
        for file_id, out in reads:
            out.copy_(self.store[file_id])


def _csr(n_rows, nnz, n_cols, with_value=True):
    rowptr = torch.linspace(0, nnz, n_rows + 1).long()
    col = torch.randint(0, n_cols, (nnz,), dtype=torch.long)
    value = torch.rand(nnz) if with_value else None
    return rowptr, col, value


def test_writes_each_array_once_and_counts_bytes():
    backend = FakeBackend()
    adj = [_csr(4, 10, 6), _csr(3, 7, 5)]
    store = AdjacencyStore(backend, adj)

    assert sorted(backend.store) == sorted(
        f"adj_{name}_p{pid}" for pid in range(2) for name in ("rowptr", "col", "value")
    )
    per_part = [sum(t.numel() * t.element_size() for t in part) for part in adj]
    assert store.nbytes == sum(per_part)
    assert store.largest_nbytes == max(per_part)
    assert store.largest_pid == 0
    assert store.num_parts == 2


def test_load_roundtrip_on_cpu_device():
    backend = FakeBackend()
    adj = [_csr(5, 12, 9), _csr(2, 4, 3, with_value=False)]
    store = AdjacencyStore(backend, adj)

    for pid, (rowptr, col, value) in enumerate(adj):
        got_rowptr, got_col, got_value = store.load(pid, "cpu")
        assert torch.equal(got_rowptr, rowptr)
        assert torch.equal(got_col, col)
        if value is None:
            assert got_value is None
        else:
            assert got_value.dtype == value.dtype
            assert torch.equal(got_value, value)
    # One batched read per load, no value file for the unweighted partition.
    assert backend.read_batches[1] == ["adj_rowptr_p1", "adj_col_p1"]


def test_empty_arrays_are_not_written():
    backend = FakeBackend()
    empty = (torch.zeros(1, dtype=torch.long), torch.empty(0, dtype=torch.long),
             torch.empty(0))
    store = AdjacencyStore(backend, [empty])

    assert list(backend.store) == ["adj_rowptr_p0"]
    rowptr, col, value = store.load(0, "cpu")
    assert col.numel() == 0 and value.numel() == 0
    assert backend.read_batches[0] == ["adj_rowptr_p0"]


def test_released_adjacency_raises():
    with pytest.raises(ValueError, match="release_host_adjacency"):
        AdjacencyStore(FakeBackend(), [None])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_base_backend_roundtrip_through_files():
    """Real base-mode path: io_uring O_DIRECT files -> pinned staging -> GPU,
    including arrays larger than one 64 MiB staging chunk."""
    pytest.importorskip("kvikio")
    from grinnder.storage.backend import StorageBackend

    with tempfile.TemporaryDirectory() as tmp:
        backend = StorageBackend(tmp, io_mode="base")
        nnz = (70 << 20) // 8 + 3   # col spans two chunks and ends mid-block
        adj = [_csr(1000, nnz, 5000), _csr(7, 9, 11)]
        store = AdjacencyStore(backend, adj)

        for pid, (rowptr, col, value) in enumerate(adj):
            got = store.load(pid, "cuda")
            for expected, actual in zip((rowptr, col, value), got):
                assert actual.is_cuda
                assert torch.equal(actual.cpu(), expected)
