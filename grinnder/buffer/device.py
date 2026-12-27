"""Device buffer: partition-wise GPU tensor management with double buffering.

Only pool_size (default 2) partition slots are allocated at any time.
After processing, partitions are freed via resize_(0).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import Tensor

from grinnder.buffer.host import HostBuffer
from grinnder.stats import stat, timed, timed_by, trace


class DeviceBuffer:
    """Partition-wise tensor storage on GPU.

    Manages per-partition GPU tensors with lazy allocation:
    - allocate(pid): resize storage to hold partition data
    - release(pid): resize storage to 0 (free GPU memory)

    Only pool_size partitions should be live at any time for double buffering.

    Args:
        num_parts: Number of partitions.
        part_sizes: Number of nodes (rows) per partition. For gathered tensors,
                    this should be the EXPANDED size (intra + boundary nodes).
        embedding_dim: Feature dimension.
        device: CUDA device string.
    """

    def __init__(
        self,
        num_parts: int,
        part_sizes: List[int],
        embedding_dim: int,
        device: str = "cuda:0",
        kind: str = "activation",
    ):
        self.num_parts = num_parts
        # "activation" or "gradient": picks the breakdown key of H2D waits.
        assert kind in ("activation", "gradient"), kind
        self.kind = kind
        self._h2d_key = "transfer.h2d." + ("features" if kind == "activation" else "gradient")
        self.part_sizes = part_sizes
        self.embedding_dim = embedding_dim
        self.device = device

        # pid -> job id of an async SSD gather into self._tensors[pid]
        self._pending_gathers: Dict[int, object] = {}  # job id or PendingRead
        self._gather_ops = None

        # Pre-allocate tensor objects with zero storage (lazy allocation)
        self._tensors: List[Tensor] = []
        for i in range(num_parts):
            t = torch.empty(
                part_sizes[i], embedding_dim, dtype=torch.float32, device=device
            )
            t.untyped_storage().resize_(0)  # Free memory, keep tensor object
            self._tensors.append(t)

    def __getitem__(self, pid: int) -> Tensor:
        """Get GPU tensor for partition pid. Must be allocated first."""
        return self._tensors[pid]

    def __len__(self) -> int:
        return self.num_parts

    def allocate(self, pid: int) -> Tensor:
        """Allocate GPU memory for partition pid.

        Returns the allocated tensor.
        """
        t = self._tensors[pid]
        nbytes = t.numel() * t.element_size()
        if t.untyped_storage().size() < nbytes:
            t.untyped_storage().resize_(nbytes)
        return t

    def release(self, pid: int) -> None:
        """Free GPU memory for partition pid (resize storage to 0)."""
        self.wait_gather(pid)   # never free memory an SSD read is still filling
        tensor = self._tensors[pid]
        tensor.untyped_storage().resize_(0)
        tensor.grad = None

    def is_allocated(self, pid: int) -> bool:
        """Check if partition pid has GPU memory allocated."""
        return self._tensors[pid].untyped_storage().size() > 0

    def allocated_pids(self) -> List[int]:
        """Return partitions that currently occupy GPU storage."""
        return [pid for pid in range(self.num_parts) if self.is_allocated(pid)]

    @property
    def resident_bytes(self) -> int:
        """Current GPU bytes occupied by resident partition storage."""
        return sum(
            t.untyped_storage().size()
            for t in self._tensors
            if t.untyped_storage().size() > 0
        )

    # ------------------------------------------------------------------
    # Gather shortcut: allocate + gather from HostBuffer
    # ------------------------------------------------------------------

    def async_gather(
        self,
        phase,
        pid: int,
        host_buffer: HostBuffer,
        boundaries: List[Optional[Tensor]],
        stream: torch.cuda.Stream,
    ) -> None:
        """Allocate GPU tensor and gather from host partitions.

        Combines allocate() + host_buffer.async_gather() for convenience.
        """
        self.allocate(pid)
        host_buffer.async_gather(phase, pid, self._tensors[pid], boundaries, stream)


    def async_gather_direct(
            self,
            phase,
            fds,
            pid: int,
            host_buffer: HostBuffer,
            boundaries: List[Optional[Tensor]],
            stream: torch.cuda.Stream,
        ) -> None:
            """Allocate GPU tensor and gather from host partitions.
    
            Combines allocate() + host_buffer.async_gather() for convenience.
            """
            self.allocate(pid)
            host_buffer.async_gather_direct(phase, fds, pid, self._tensors[pid], boundaries, stream)

    @timed("ssd.read.gather.submit")
    def async_gather_direct_raw(
            self,
            phase,
            fds,
            pid: int,
            host_buffer: HostBuffer,
            boundaries: List[Optional[Tensor]],
            stream: torch.cuda.Stream
        ) -> None:
            """Allocate GPU tensor and start an async SSD gather into it.

            Returns at once; h2d_synchronize() or wait_gather(pid) waits for the data.
            """
            self.wait_gather(pid)
            self.allocate(pid)
            job = host_buffer.async_gather_direct_raw(
                phase, fds, pid, self._tensors[pid], boundaries, stream
            )
            if job is not None:
                self._pending_gathers[pid] = job
                self._gather_ops = host_buffer._ops

    @timed_by(lambda self, pid, host_buffer, *a, **k: (
        f"ssd.read.{'gradient' if host_buffer._accumulate else 'partition'}.submit"))
    def async_read_raw(
        self, pid: int, host_buffer: HostBuffer, stream: torch.cuda.Stream
    ) -> None:
        """Allocate the GPU tensor and start an async SSD read of partition pid
        of host_buffer into it (FTL, same path as the forward gather).

        Wait with wait_gather(pid) or h2d_synchronize().
        """
        self.wait_gather(pid)
        self.allocate(pid)
        # PendingRead: its wait() also runs the GPU step that sums gradient
        # contributions (on `stream`).
        self._pending_gathers[pid] = host_buffer.async_read_raw(
            pid, self._tensors[pid], stream, track=False
        )
        self._gather_ops = host_buffer._ops

    def wait_gather(self, pid: Optional[int] = None) -> None:
        """Wait for the async SSD gather/read of one partition (or all of them).

        Timed (and traced) only when a read is pending: release()/reset() call
        this for every partition, and empty checks would only add noise."""
        if not self._pending_gathers:
            return
        pids = list(self._pending_gathers) if pid is None else [pid]
        for p in pids:
            job = self._pending_gathers.pop(p, None)
            if job is None:
                continue
            with stat.timed("ssd.read.gather.wait"):
                if isinstance(job, int):
                    self._gather_ops.gather_wait(job)
                else:
                    job.wait()   # PendingRead (its own wait key is the inner timer)


    def storage_to_gpu(
            self,
            phase,
            pid,
            host_buffer,
            gpu_target: Tensor,
            stream: torch.cuda.Stream,
        ) -> None:
            """Allocate GPU tensor and gather from host partitions.
    
            Combines allocate() + host_buffer.async_gather() for convenience.
            """
            self.allocate(pid)
            host_buffer.storage_to_gpu(phase, pid, gpu_target, stream)

    @timed_by(lambda self, *a, **k: self._h2d_key)
    def h2d_synchronize(self, stream: torch.cuda.Stream) -> None:
        """Wait for H2D operations to complete.

        Two-phase sync: C++ thread pool + CUDA stream.
        Also waits for async SSD gathers, whose reads no CUDA stream tracks.
        """
        self.wait_gather()
        with trace.copy_wait(stream=stream):
            try:
                from grinnder._C import h2d_synchronize as _h2d_sync
                try:
                    _h2d_sync()
                except RuntimeError:
                    pass  # No pending H2D operations
            except ImportError:
                pass
            torch.cuda.synchronize(stream)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Free all GPU memory."""
        for i in range(self.num_parts):
            self.release(i)
