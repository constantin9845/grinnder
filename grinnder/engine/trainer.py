"""Trainer: central orchestrator for GriNNder's SSO training pipeline.

Owns all buffers, streams, and cache. Implements the full layer-wise
forward/backward with double buffering, as described in Algorithm 1
of the MLSys 2026 paper.
"""

from __future__ import annotations

import time
import gc
from typing import Dict, List, Optional, Any, Set

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from grinnder.config import GriNNderConfig
from grinnder.data.graph import PartitionedGraph
from grinnder.nn.base import GriNNderModel
from grinnder.buffer.host import HostBuffer
from grinnder.buffer.device import DeviceBuffer
from grinnder.autograd.grad_offload import GradOffload
from grinnder.autograd.checkpoint import ScatteredCheckpoint, HongtuCheckpoint

from grinnder.cache.partition_cache import PartitionCache
from grinnder.engine.streams import StreamManager
from grinnder.storage.adjacency import AdjacencyStore
from grinnder.storage.backend import StorageBackend
from grinnder.utils import compute_micro_f1
from grinnder.stats import stat, trace


class Trainer:
    """Orchestrates full-graph GNN training with Structured Storage Offloading.

    Implements the full training pipeline:
      1. Layer-wise forward with partition-wise gather + bypass
      2. Double-buffered loss computation
      3. Layer-wise backward with regather + scatter-accumulate
      4. Weight update

    Args:
        model: GriNNderModel instance.
        graph: PartitionedGraph from build_partitioned_graph().
        config: GriNNderConfig.
    """

    def __init__(
        self,
        model: GriNNderModel,
        graph: PartitionedGraph,
        config: GriNNderConfig,
        partition_range: Optional[tuple] = None,
    ):
        self.model = model
        self.graph = graph
        self.config = config
        self.device = config.device
        self._log_progress = graph.num_nodes >= 1_000_000

        # Partition range for multi-GPU: (start_pid, end_pid)
        # None = process all partitions (single GPU)
        if partition_range is not None:
            self._pid_start, self._pid_end = partition_range
        else:
            self._pid_start, self._pid_end = 0, graph.num_parts
        self._my_pids = list(range(self._pid_start, self._pid_end))

        dims = model.layer_dims()
        assert len(dims) == model.num_layers + 1
        num_layers = model.num_layers
        num_parts = graph.num_parts

        # Storage backend
        # io_mode: 'ours' = host FTL, targeted SSD <-> GPU; 'base' = original
        # GriNNder (partition files, DRAM partition cache).
        self.backend = (
            StorageBackend(config.storage_dir, io_mode=config.io_mode, gds=config.gds,
                           gds_emulate=config.gds_emulate)
            if config.mode == "grinnder"
            else None
        )

        # Adjacency on the SSD (grinnder mode, both io_modes). Written before
        # anything else, so in ours it takes the first FTL pages.
        self.adjacency: Optional[AdjacencyStore] = None
        if self.backend is not None:
            t0 = time.perf_counter()
            self.adjacency = AdjacencyStore(self.backend, graph.adj_csr)
            print(
                f"[adjacency] {graph.num_parts} partitions, "
                f"{self.adjacency.nbytes / float(1024**3):.2f} GiB written to storage "
                f"(io_mode={config.io_mode}), largest partition "
                f"{self.adjacency.largest_nbytes / float(1024**2):.1f} MiB "
                f"(pid {self.adjacency.largest_pid}), in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            if config.release_host_adjacency:
                graph.adj_csr = [None] * graph.num_parts

        # CUDA streams
        self.streams = StreamManager(pool_size=config.pool_size, device=config.device)

        stat.breakdown.meta.update(
            mode=config.mode,
            io_mode=config.io_mode,
            gds=bool(self.backend is not None and self.backend.gds),
            gds_emulate=bool(self.backend is not None and self.backend.gds_emulate),
            row_order=config.row_order,
            grad_dedup=config.grad_dedup,
            pool_size=config.pool_size,
            num_parts=config.num_parts,
        )

        # HostBuffers for activations: one per layer (0..L)
        # Layer 0 = input features, Layers 1..L = output of each layer
        self.host_features: List[HostBuffer] = []
        for l in range(num_layers + 1):
            self.host_features.append(
                HostBuffer(
                    num_parts, graph.partition_sizes, dims[l],
                    backend=self.backend,
                    file_prefix=f"feat_l{l}",
                )
            )

        # HostBuffers for gradient write-back: one per layer (1..L-1)
        # Layer 0 has no gradient (input features). Layer L gradients flow through loss.
        self.host_gradients: List[Optional[HostBuffer]] = [None]  # layer 0
        for l in range(1, num_layers):
            self.host_gradients.append(
                HostBuffer(
                    num_parts, graph.partition_sizes, dims[l],
                    backend=self.backend,
                    file_prefix=f"grad_l{l}",
                    kind="gradient",
                    # ours only: one gradient row per node (read-modify-write)
                    grad_dedup=config.grad_dedup and config.io_mode == "ours",
                )
            )

        # DeviceBuffers for gathered features (expanded sizes including boundaries)
        self.device_features: List[DeviceBuffer] = []
        for l in range(num_layers):
            self.device_features.append(
                DeviceBuffer(
                    num_parts, graph.expanded_sizes, dims[l],
                    device=config.device,
                )
            )

        # DeviceBuffers for gradient upload
        self.device_gradients: List[Optional[DeviceBuffer]] = [None]  # layer 0
        for l in range(1, num_layers):
            self.device_gradients.append(
                DeviceBuffer(
                    num_parts, graph.partition_sizes, dims[l],
                    device=config.device,
                    kind="gradient",
                )
            )

        # Activation references (for loss computation + backward)
        self.activations: List[List[Optional[Tensor]]] = [
            [None] * num_parts for _ in range(num_layers)
        ]

        # Mapping from partition ID to loss index (set by _compute_losses)
        self._pid_to_loss_idx: Dict[int, int] = {}

        # Partition cache (grinnder mode only)
        self.cache: Optional[PartitionCache] = None
        if config.mode == "grinnder":
            fixed_resident_bytes = self._estimate_fixed_resident_bytes(graph)
            safety_margin_bytes = int(config.runtime_safety_margin_gb * (1024**3))
            self.cache = PartitionCache(
                num_parts=num_parts,
                num_layers=num_layers,
                layer_dims=dims,
                num_nodes=graph.num_nodes,
                host_buffers=self.host_features,
                grad_buffers=self.host_gradients,
                backend=self.backend,
                mode=config.cache_mode,
                host_memory_budget_gb=config.host_memory_budget_gb,
                fixed_resident_bytes=fixed_resident_bytes,
                safety_margin_bytes=safety_margin_bytes,
                dependency_sets=self._dependency_sets(graph),
                cache_size_bytes=(
                    int(config.cache_size_gb * (1024**3))
                    if config.io_mode == "base"
                    else 0
                ),
            )

        self._single_partition_fast_path_enabled = (
            graph.num_parts == 1
            and partition_range is None
            and (
                config.mode == "hongtu"
                or (
                    config.mode == "grinnder"
                    and self.cache is not None
                    and self.cache.mode == "lru_layer"
                )
            )
        )

        # Pre-fill host_features[0] with initial node features
        if not self._single_partition_fast_path_enabled:
            self._prefill_features()

        self.fds = None

    def _progress(self, message: str) -> None:
        if self._log_progress:
            print(f"      {message}{self._progress_memory_suffix()}", flush=True)

    def _progress_memory_suffix(self) -> str:
        if not torch.cuda.is_available():
            return ""
        alloc = torch.cuda.memory_allocated(self.device) / float(1024**3)
        reserved = torch.cuda.memory_reserved(self.device) / float(1024**3)
        device_resident = self._device_buffer_resident_bytes() / float(1024**3)
        return (
            f"\n GPU memory in use = {alloc:.2f}"
            f"\n Total GPU memory reserved [In use + cached] = {reserved:.2f}"
            f"\n device_buffers_gb = {device_resident:.2f}"
        )

    def _device_buffer_resident_bytes(self) -> int:
        total = sum(buf.resident_bytes for buf in self.device_features)
        total += sum(
            0 if buf is None else buf.resident_bytes for buf in self.device_gradients
        )
        return total

    def _prefill_features(self) -> None:
        """Load initial node features into host_features[0]."""
        log_progress = self.graph.num_nodes >= 1_000_000
        if log_progress:
            print(
                f"    prefill input features start "
                f"parts={self.graph.num_parts} feat_dim={self.graph.feat_dim}",
                flush=True,
            )
        for pid in range(self.graph.num_parts):
            start = time.perf_counter()
            feat = self.graph.partition_features(pid)
            self.host_features[0][pid].copy_(feat)
            del feat
            gc.collect()
            if self._uses_partition_lru():
                self.host_features[0].cpu_to_storage(pid)
                self.host_features[0].release(pid)
            if log_progress:
                print(
                    f"    prefill input features {pid + 1}/{self.graph.num_parts} "
                    f"time_s={time.perf_counter() - start:.3f}",
                    flush=True,
                )
        if log_progress:
            print("    prefill input features done", flush=True)


    @staticmethod
    def _tensor_nbytes(tensor: Optional[Any]) -> int:
        if tensor is None:
            return 0
        if hasattr(tensor, "resident_nbytes"):
            return int(tensor.resident_nbytes)
        if not isinstance(tensor, torch.Tensor):
            return 0
        return tensor.numel() * tensor.element_size()

    @classmethod
    def _estimate_fixed_resident_bytes(cls, graph: PartitionedGraph) -> int:
        """Estimate graph metadata that stays resident outside the cache."""
        total = 0
        total += cls._tensor_nbytes(graph.features)
        total += cls._tensor_nbytes(graph.labels)
        total += cls._tensor_nbytes(graph.train_mask)
        total += cls._tensor_nbytes(graph.val_mask)
        total += cls._tensor_nbytes(graph.test_mask)
        total += cls._tensor_nbytes(graph.perm)
        total += cls._tensor_nbytes(graph.ptr)
        total += len(graph.partition_sizes) * 8

        for boundaries in graph.boundaries:
            for boundary in boundaries:
                total += cls._tensor_nbytes(boundary)

        # Only an adjacency still held in RAM (release_host_adjacency=False,
        # or hongtu); one on the SSD costs no host memory.
        for adj in graph.adj_csr:
            if adj is None:
                continue
            for array in adj:
                total += cls._tensor_nbytes(array)

        return total

    @staticmethod
    def _dependency_sets(graph: PartitionedGraph) -> List[Set[int]]:
        deps: List[Set[int]] = []
        for pid, boundaries in enumerate(graph.boundaries):
            dep = {pid}
            for src_pid, boundary in enumerate(boundaries):
                if src_pid != pid and boundary is not None and boundary.numel() > 0:
                    dep.add(src_pid)
            deps.append(dep)
        return deps

    def _uses_partition_lru(self) -> bool:
        return self.cache is not None and self.cache.mode == "partition_lru"

    # ------------------------------------------------------------------
    # Storage I/O path: io_mode 'ours' (host FTL) vs 'base' (original)
    # ------------------------------------------------------------------

    def _is_base(self) -> bool:
        return self.config.io_mode == "base"

    def _gather_features(
        self, phase: str, layer_id: int, pid: int, stream: torch.cuda.Stream
    ) -> None:
        """Start the gather of partition pid's input (own rows + boundary rows)
        into device_features[layer_id][pid]. Wait with device_features[...].h2d_synchronize.

        ours: targeted rows SSD -> GPU (FTL).
        base: whole dependency partitions file -> DRAM cache, gather DRAM -> GPU
              (swapping partitions when they do not all fit).
        """
        df = self.device_features[layer_id]
        if self._is_base():
            df.wait_gather(pid)
            df.allocate(pid)
            self.cache.gather_with_swapping(
                phase, layer_id, pid, df[pid], self.graph.boundaries[pid], stream
            )
        else:
            df.async_gather_direct_raw(
                phase,
                fds=self.fds,
                pid=pid,
                host_buffer=self.host_features[layer_id],
                boundaries=self.graph.boundaries[pid],
                stream=stream,
            )

    def _load_final_activation(
        self, pid: int, gpu_target: Optional[Tensor], stream: torch.cuda.Stream
    ) -> None:
        """Load the last layer's output of partition pid into gpu_target (loss).
        Wait with host_features[-1].h2d_synchronize(stream, pid).

        ours: whole partition SSD -> GPU (FTL).
        base: whole partition file -> DRAM -> GPU (original).
        """
        if gpu_target is None:
            return
        hf = self.host_features[-1]
        if self._is_base():
            if self._uses_partition_lru():
                # File -> DRAM, counted in --cache-size until released.
                self.cache.load_activation_for_upload(
                    len(self.host_features) - 1, pid, "loss"
                )
            else:
                hf.storage_to_cpu("loss", pid)
            hf.async_upload("loss", pid, gpu_target, stream)
        else:
            hf.storage_to_gpu(phase="loss", pid=pid, gpu_target=gpu_target, stream=stream)

    def _begin_gradient_layer(self, layer_id: int) -> None:
        """Before the backward pass that produces gradients of layer_id."""
        hg = self.host_gradients[layer_id]
        if hg is None:
            return
        if self._is_base():
            hg.initialize_zeros(lazy=self._uses_partition_lru())
        else:
            hg.begin_accumulation()

    def _end_gradient_layer(self, layer_id: int) -> None:
        """After the backward pass that produced gradients of layer_id.

        base: flush the DRAM gradient partitions to their files (original).
        ours: nothing, gradients are already on the SSD.
        """
        if not self._is_base() or self.cache is None:
            return
        t0 = time.perf_counter_ns()
        self.cache.on_backward_layer_complete(layer_id)
        tn = time.perf_counter_ns()
        stat.write_timestamp("backward", "SSD", t0, tn)

    def _prefetch_gradient(
        self, grad_layer: int, pid: int, stream: torch.cuda.Stream
    ) -> None:
        """Start loading gradient partition pid of grad_layer into
        device_gradients[grad_layer][pid]. Wait with _wait_gradient.

        ours: SSD -> GPU (FTL), contributions summed on the GPU.
        base: DRAM (or its file, else zero) -> GPU (original).
        """
        grad_host = self.host_gradients[grad_layer]
        grad_buf = self.device_gradients[grad_layer]
        if grad_host is None or grad_buf is None:
            return
        if self._is_base():
            if self._uses_partition_lru() and not grad_host.is_allocated(pid):
                self._ensure_gradient_partition_resident(grad_layer, pid)
            grad_buf.allocate(pid)
            grad_host.async_upload("gradient", pid, grad_buf[pid], stream)
        else:
            grad_buf.async_read_raw(pid, grad_host, stream)

    def _wait_gradient(
        self, grad_layer: int, pid: int, stream: torch.cuda.Stream
    ) -> None:
        """Wait for _prefetch_gradient(grad_layer, pid) issued on `stream`."""
        if self._is_base():
            hg = self.host_gradients[grad_layer]
            if hg is None:
                return
            hg.h2d_synchronize(stream)
            if self._uses_partition_lru():
                self.cache.release_gradient_upload(grad_layer, pid)
        else:
            db = self.device_gradients[grad_layer]
            if db is None:
                return
            # This partition's read only (not the prefetch of the next one)
            db.wait_gather(pid)
            self.streams.compute.wait_stream(stream)

    def _ensure_gradient_partition_resident(self, layer_id: int, pid: int) -> None:
        """Load a gradient partition from storage, or materialize zero if absent."""
        grad = self.host_gradients[layer_id]
        if grad is None or grad.is_allocated(pid):
            print("Gradients already allocated")
            return
        # File (else zero) -> DRAM, counted in --cache-size.
        self.cache.load_gradient_for_upload(layer_id, pid)

    def _prepare_cache_layer(self, layer_id: int) -> None:
        if self.cache is not None and self.cache.mode != "partition_lru":
            self.cache.ensure_in_host(layer_id)

    def _prepare_cache_partition(self, layer_id: int, pid: int, phase: str) -> None:
        if self._uses_partition_lru():
            self.cache.ensure_dependencies_in_host(
                layer_id,
                pid,
                phase,
                boundaries=self.graph.boundaries[pid],
            )

    def _get_adj(self, pid: int):
        """Get SparseTensor adjacency for partition pid: read from the SSD
        (grinnder mode), else copied from the graph's in-RAM CSR (hongtu)."""
        from torch_sparse import SparseTensor

        sizes = (self.graph.partition_sizes[pid], self.graph.expanded_sizes[pid])
        if self.adjacency is not None:
            rowptr, col, value = self.adjacency.load(pid, self.device)
            return SparseTensor(
                rowptr=rowptr, col=col, value=value,
                sparse_sizes=sizes, is_sorted=True,
            )

        adj = self.graph.adj_csr[pid]
        if adj is None:
            raise RuntimeError(
                f"Partition {pid}'s adjacency was released from RAM by an earlier "
                "grinnder-mode Trainer (release_host_adjacency=True)."
            )
        rowptr, col, value = adj
        with stat.timed("transfer.h2d.adjacency"):
            return SparseTensor(
                rowptr=rowptr.to(self.device),
                col=col.to(self.device),
                value=value.to(self.device) if value is not None else None,
                sparse_sizes=sizes,
                is_sorted=True,
            )

    # ==================================================================
    # Public API
    # ==================================================================

    def reset_epoch(self) -> None:
        """Reset all buffers for a new epoch."""
        partition_lru = self._uses_partition_lru()
        if partition_lru and self.cache is not None:
            self.cache.reset()

        for l in range(1, len(self.host_features)):
            if partition_lru:
                self.host_features[l].release_all()
            elif self.cache is None:
                self.host_features[l].reset()
        for l in range(1, len(self.host_gradients)):
            if self.host_gradients[l] is not None:
                if partition_lru:
                    self.host_gradients[l].release_all()
                elif self.cache is None:
                    self.host_gradients[l].reset()
        for db in self.device_features:
            db.reset()
        for db in self.device_gradients:
            if db is not None:
                db.reset()
        for layer_acts in self.activations:
            for i in range(len(layer_acts)):
                layer_acts[i] = None

    def train_epoch(
        self,
        optimizer: torch.optim.Optimizer,
        criterion: torch.nn.Module,
    ) -> Dict[str, float]:
        """Run one full training epoch.

        Returns dict with 'loss', 'train_acc', 'val_acc', 'test_acc'.
        """
        self.model.train()
        if self._use_single_partition_fast_path():
            return self._train_single_partition_fast_path(optimizer)

        bd = stat.breakdown
        bd.begin_epoch()
        trace.begin_epoch()
        self.reset_epoch()
        optimizer.zero_grad()

        stat.start()

        # Phase 1: Layer-wise forward
        bd.set_phase("forward")
        for layer_id in range(self.model.num_layers):
            self._progress(f"FORWARD LAYER {layer_id + 1}/{self.model.num_layers} START")
            self.cache.cache_tracker_print()

            self._forward_layer(layer_id)

            self._progress(f"FORWARD LAYER {layer_id + 1}/{self.model.num_layers} DONE")

        stat.forward_done()

        # Phase 2: compute per-partition losses. In bypass modes the final
        # activations are loaded from storage one partition at a time.
        bd.set_phase("loss")
        self._progress("LOSS START")
        self.cache.cache_tracker_print()
        stat.start_loss()

        losses, metrics = self._compute_losses(criterion)

        self._progress("LOSS DONE")

        stat.loss_done()

        # Phase 3: Layer-wise backward (reverse)
        # Losses are sum-reduced per partition. Backward accumulates gradients.
        bd.set_phase("backward")
        self._progress(f"BACKWARD LAYER {self.model.num_layers}/{self.model.num_layers} START")
        self.cache.cache_tracker_print()
        stat.start_backward()

        self._backward_last_layer(losses)

        self._progress(f"BACKWARD LAYER {self.model.num_layers}/{self.model.num_layers} DONE")
        for layer_id in reversed(range(self.model.num_layers - 1)):
            self._progress(
                f"backward layer {layer_id + 1}/{self.model.num_layers} start"
            )
            self.cache.cache_tracker_print()

            self._backward_layer(layer_id)

            self._progress(
                f"backward layer {layer_id + 1}/{self.model.num_layers} done"
            )

        stat.backward_done()
        self.cache.cache_tracker_print()

        # Scale gradients by 1/total_train_nodes for mean reduction
        # (equivalent to CrossEntropyLoss(reduction='mean') over all nodes)
        bd.set_phase("optimizer")
        n_total_train = metrics.get("_n_train", 1)
        with stat.timed("compute.optimizer"):
            if n_total_train > 0:
                for param in self.model.parameters():
                    if param.grad is not None:
                        param.grad.div_(n_total_train)

            # Phase 4: Weight update
            self._progress("optimizer step start")
            optimizer.step()
            torch.cuda.synchronize(self.device)
            self._progress("optimizer step done")

        if self.backend is not None and self.backend.uses_ftl:
            bd.snapshot("ftl", self.backend.host_ftl.stats())
        bd.end_epoch()
        trace.end_epoch()
        return metrics

    @torch.no_grad()
    def evaluate(self, criterion: torch.nn.Module) -> Dict[str, float]:
        """Evaluate model (forward only, no backward)."""
        self.model.eval()
        if self._use_single_partition_fast_path():
            return self._evaluate_single_partition_fast_path()

        self.reset_epoch()

        for layer_id in range(self.model.num_layers):
            self._progress(
                f"eval forward layer {layer_id + 1}/{self.model.num_layers} start"
            )
            self._forward_layer(layer_id)
            self._progress(
                f"eval forward layer {layer_id + 1}/{self.model.num_layers} done"
            )

        self._progress("eval loss start")
        _, metrics = self._compute_losses(criterion)
        self._progress("eval loss done")
        return metrics

    def _use_single_partition_fast_path(self) -> bool:
        return self._single_partition_fast_path_enabled

    def _single_partition_logits(self) -> Tensor:
        x = self.graph.partition_features(0).to(self.device)
        adj = self._get_adj(0)
        out = x
        for layer_id in range(self.model.num_layers):
            out = self.model.forward_layer(layer_id, out, adj)
        del adj
        return out

    def _single_partition_metrics(
        self, out: Tensor, y: Tensor
    ) -> tuple[Tensor, Dict[str, float]]:
        train_mask = self.graph.partition_train_mask(0).to(self.device)
        val_mask = self.graph.partition_val_mask(0).to(self.device)
        test_mask = self.graph.partition_test_mask(0).to(self.device)
        n_train = int(train_mask.sum().item())

        if n_train > 0:
            loss = torch.nn.functional.cross_entropy(
                out[train_mask], y[train_mask], reduction="mean"
            )
            loss_value = float(loss.item())
        else:
            loss = out.sum() * 0.0
            loss_value = 0.0

        metrics = {
            "loss": loss_value,
            "val_acc": compute_micro_f1(out, y, val_mask),
            "test_acc": compute_micro_f1(out, y, test_mask),
            "_n_train": n_train,
        }
        return loss, metrics

    def _train_single_partition_fast_path(
        self, optimizer: torch.optim.Optimizer
    ) -> Dict[str, float]:
        optimizer.zero_grad()
        out = self._single_partition_logits()
        y = self.graph.partition_labels(0).to(self.device)
        loss, metrics = self._single_partition_metrics(out, y)
        loss.backward()
        optimizer.step()
        return metrics

    @torch.no_grad()
    def _evaluate_single_partition_fast_path(self) -> Dict[str, float]:
        out = self._single_partition_logits()
        y = self.graph.partition_labels(0).to(self.device)
        _, metrics = self._single_partition_metrics(out, y)
        return metrics

    # ==================================================================
    # Forward Pass
    # ==================================================================

    def _forward_layer(self, layer_id: int) -> None:
        """Forward one layer across assigned partitions with double buffering."""
        pool_size = self.config.pool_size
        pids = self._my_pids

        if not pids:
            return
        
        t0 = time.time()
        # Storage_to_Host: load layer activations into cache
        #self._prepare_cache_layer(layer_id)

        # Prologue: prefetch first assigned partition
        #self._prepare_cache_partition(layer_id, pids[0], "forward")
        t0 = time.perf_counter_ns()
        self._gather_features("forward", layer_id, pids[0], self.streams.h2d[0])

        for i, pid in enumerate(pids):
            pool_idx = i % pool_size
            trace.event("partition", phase="forward", layer=layer_id, pid=pid)

            # Sync point for async feature reads
            self.device_features[layer_id].h2d_synchronize(
                self.streams.h2d[pool_idx]
            )
            tn = time.perf_counter_ns()
            stat.load_GPU_timestamp("forward", "gather", t0, tn)
            print(f"Load time  = {(tn-t0)/1000000000.0}")

            self.streams.compute.wait_stream(self.streams.h2d[pool_idx])
            if self.config.mode == "grinnder":
                self.streams.compute.wait_stream(self.streams.act_h2d[pool_idx])

            t_load = time.time() - t0
            print(f"Time to load partitions + gather to GPU = {t_load}")

            with torch.cuda.stream(self.streams.compute):
                # Prefetch next partition (overlap I/O with compute)
                if i < len(pids) - 1 and pool_size > 1:
                    next_pid = pids[i + 1]
                    next_pool = (i + 1) % pool_size
                    #self._prepare_cache_partition(layer_id, next_pid, "forward")
                    t0 = time.perf_counter_ns()
                    self._gather_features("forward", layer_id, next_pid, self.streams.h2d[next_pool])

                x = self.device_features[layer_id][pid]
                x.requires_grad_(True)

                stat.begin_compute("forward")

                # saved_tensors_hooks wraps checkpoint(fn, x).
                # checkpoint only saves x. adj loaded inside fn (not passed).
                t00 = time.perf_counter_ns()
                with stat.timed("compute.forward"):
                    if self.config.mode == "hongtu":
                        with HongtuCheckpoint(pid, self.device_features[layer_id]):
                            out = checkpoint(
                                self._upoffload_wrapper,
                                layer_id, pid, x,
                                use_reentrant=True,
                            )
                    else:  # grinnder
                        with ScatteredCheckpoint(
                            pid,
                            self.device_features[layer_id],
                            self.streams.act_h2d[pool_idx],
                        ):
                            out = checkpoint(
                                self._upoffload_wrapper,
                                layer_id, pid, x,
                                use_reentrant=True,
                            )
                    # Kernels run asynchronously: wait here so their time is
                    # counted as compute (the next partition's prefetch is
                    # already queued on its own stream and keeps running).
                    self.streams.compute.synchronize()
                tn = time.perf_counter_ns()
                stat.compute_timestamp("forward", t00, tn)

                # Keep activation reference
                self.activations[layer_id][pid] = out

                # Output routing decided by cache mode:
                # - lru_layer: D2H to host, evict whole layers only under budget pressure
                # - partition_lru: bypass to NVMe, demand-load partitions
                # - hongtu: D2H to host (no cache)
                use_bypass = (
                    self.cache is not None
                    and self.cache.mode == "partition_lru"
                )

                size_mb = (out.numel() * out.element_size()) / (1024 ** 2)

                if use_bypass:
                    print(f"[Layer {layer_id} | PID {pid}] Writing {size_mb:.2f} MB of output activations to Storage (NVMe bypass)...")
                    
                    t00 = time.perf_counter_ns()
                    self.host_features[layer_id + 1].async_bypass_to_storage(
                        pid, out, self.streams.d2h[pool_idx]
                    )
                    tn = time.perf_counter_ns()
                    stat.write_timestamp("forward", "none", t00, tn)

                else:
                    print(f"[Layer {layer_id} | PID {pid}] Writing {size_mb:.2f} MB to Host RAM...")
                    self.host_features[layer_id + 1].async_fill(
                        pid, out, self.streams.d2h[pool_idx]
                    )

                # Free GPU input features
                self.device_features[layer_id].release(pid)

                # Free previous partition's activation from GPU
                if i > 0:
                    prev_pid = pids[i - 1]
                    prev_pool = (i - 1) % pool_size
                    self.streams.compute.wait_stream(self.streams.d2h[prev_pool])
                    self.host_features[layer_id + 1].d2h_synchronize(
                        self.streams.d2h[prev_pool]
                    )
                    # Async SSD write of this activation must finish before it is freed
                    self.host_features[layer_id + 1].wait_storage_writes(prev_pid)
                    act_prev = self.activations[layer_id][prev_pid]
                    if act_prev is not None:
                        act_prev.untyped_storage().resize_(0)


            if pool_size == 1:
                self.streams.compute.wait_stream(self.streams.d2h[0])
                self.host_features[layer_id + 1].d2h_synchronize(
                    self.streams.d2h[0]
                )
                self.host_features[layer_id + 1].wait_storage_writes(pid)
                act_cur = self.activations[layer_id][pid]
                if act_cur is not None:
                    act_cur.untyped_storage().resize_(0)

                if i < len(pids) - 1:
                    next_pid = pids[i + 1]
                    #self._prepare_cache_partition(layer_id, next_pid, "forward")
                    t0 = time.perf_counter_ns()
                    self._gather_features("forward", layer_id, next_pid, self.streams.h2d[0])

        # Epilogue: free last assigned partition's activation
        if pool_size > 1:
            last_pool = (len(pids) - 1) % pool_size
            self.streams.compute.wait_stream(self.streams.d2h[last_pool])
            self.host_features[layer_id + 1].d2h_synchronize(
                self.streams.d2h[last_pool]
            )
            last_pid = pids[-1]
            self.host_features[layer_id + 1].wait_storage_writes(last_pid)
            act_last = self.activations[layer_id][last_pid]
            if act_last is not None:
                act_last.untyped_storage().resize_(0)

        # Cache: decide what to keep vs flush
        if self.cache is not None:
            self.cache.on_layer_complete(layer_id, pids)

    def _gradient_offload_fn(self, layer_id: int):
        """base + partition_lru: scatter gradients through the partition cache
        so they count against --cache-size (evicted to files when DRAM is
        short). Otherwise None (GradOffload's default offload)."""
        if layer_id == 0 or not (self._is_base() and self._uses_partition_lru()):
            return None
        cache = self.cache

        def offload(pid, grad, boundaries, stream):
            cache.scatter_gradients(layer_id, pid, grad, boundaries, stream)

        return offload

    def _upoffload_wrapper(self, layer_id: int, pid: int, x: Tensor) -> Tensor:
        """Wrap forward_layer with gradient offload hook.

        adj is loaded INSIDE this function (not passed to checkpoint)
        so that checkpoint only saves x, not adj's sparse tensors.
        """

        x = GradOffload.apply(
            x, layer_id, pid,
            self.host_gradients[layer_id] if layer_id > 0 else None,
            self.graph.boundaries[pid],
            self.streams.d2h[pid % self.config.pool_size],
            self.streams.compute,
            self._gradient_offload_fn(layer_id),
        )
        # Load adj inside (not passed to checkpoint)
        adj = self._get_adj(pid)
        # Reentrant checkpoint runs this under no_grad in forward and with
        # grad enabled when backward recomputes it.
        key = "compute.recompute" if torch.is_grad_enabled() else "compute.forward"
        with stat.timed(key):
            out = self.model.forward_layer(layer_id, x, adj)
        del adj

        return out

    # ==================================================================
    # Loss Computation
    # ==================================================================

    def _compute_losses(
        self, criterion: torch.nn.Module
    ) -> tuple[List[Tensor], Dict[str, float]]:
        """Compute per-partition losses with double-buffered activation upload.

        Returns:
            losses: List of (pid, loss) tuples for assigned partitions.
            metrics: dict with loss, val_acc, test_acc.
        """
        pool_size = self.config.pool_size
        pids = self._my_pids
        losses: List[Tensor] = []
        pid_to_loss_idx: Dict[int, int] = {}  # pid -> index in losses list
        total_loss = 0.0
        n_train = 0
        n_val_correct = 0
        n_val = 0
        n_test_correct = 0
        n_test = 0

        last_layer = self.model.num_layers - 1

        if not pids:
            return losses, {"loss": 0.0, "val_acc": 0.0, "test_acc": 0.0}

        # Final activations are read SSD -> GPU (FTL) per partition; host is
        # only used as staging, so no host cache load here.
        use_bypass = self.cache is not None and self.cache.mode == "partition_lru"

        # Prologue: upload first assigned partition's activation
        first_pid = pids[0]
        if use_bypass:
            print(f"LOSS : load partition [-1] [SSD --> CPU]")
            #self.host_features[-1].storage_to_cpu("loss", first_pid)
        act_first = self.activations[last_layer][first_pid]
        if act_first is not None:
            act_first.untyped_storage().resize_(
                act_first.numel() * act_first.element_size()
            )

        print("LOSS : load partition [-1] [CPU --> GPU]")
        self._load_final_activation(first_pid, act_first, self.streams.h2d[0])

        for i, pid in enumerate(pids):
            pool_idx = i % pool_size
            trace.event("partition", phase="loss", layer=last_layer, pid=pid)

            self.host_features[-1].h2d_synchronize(self.streams.h2d[pool_idx], pid)
            torch.cuda.current_stream().wait_stream(self.streams.h2d[pool_idx])

            # Prefetch next partition
            if i < len(pids) - 1 and pool_size > 1:
                next_pid = pids[i + 1]
                if use_bypass:
                    print(f"LOSS : load partition [{next_pid}] [SSD --> CPU]")
                    #self.host_features[-1].storage_to_cpu("loss", next_pid)
                act_next = self.activations[last_layer][next_pid]
                if act_next is not None:
                    act_next.untyped_storage().resize_(
                        act_next.numel() * act_next.element_size()
                    )
                
                self._load_final_activation(next_pid, act_next, self.streams.h2d[(i + 1) % pool_size])

                print(f"LOSS : load partition [{next_pid}] [CPU --> GPU]")

            # Get masks and labels
            with stat.timed("transfer.h2d.labels"):
                y = self.graph.partition_labels(pid).to(self.device)
            train_mask = self.graph.partition_train_mask(pid)
            val_mask = self.graph.partition_val_mask(pid)
            test_mask = self.graph.partition_test_mask(pid)
            out = self.activations[last_layer][pid]

            with stat.timed("compute.loss"):
                # Compute loss with sum reduction for partition-invariant gradients.
                # Each partition contributes sum(losses) / total_train_nodes.
                # This ensures identical gradients regardless of partition count.
                n_part_train = train_mask.sum().item()
                if n_part_train > 0:
                    loss = torch.nn.functional.cross_entropy(
                        out[train_mask], y[train_mask], reduction="sum"
                    )
                    total_loss += loss.item()
                    n_train += n_part_train
                else:
                    # Keep an autograd-connected zero loss for empty train partitions.
                    loss = out.sum() * 0.0

                pid_to_loss_idx[pid] = len(losses)
                losses.append(loss)

                # Compute metrics
                with torch.no_grad():
                    if val_mask.sum() > 0:
                        n_val_correct += compute_micro_f1(out, y, val_mask) * val_mask.sum().item()
                        n_val += val_mask.sum().item()
                    if test_mask.sum() > 0:
                        n_test_correct += compute_micro_f1(out, y, test_mask) * test_mask.sum().item()
                        n_test += test_mask.sum().item()

            # Free activation
            self.activations[last_layer][pid].untyped_storage().resize_(0)
            if use_bypass:
                self.cache.release_activation_upload(
                    len(self.host_features) - 1, pid
                )

            if i < len(pids) - 1 and pool_size == 1:
                next_pid = pids[i + 1]
                #if use_bypass:
                    #self.host_features[-1].storage_to_cpu("loss", next_pid)
                act_next = self.activations[last_layer][next_pid]
                if act_next is not None:
                    act_next.untyped_storage().resize_(
                        act_next.numel() * act_next.element_size()
                    )
                self._load_final_activation(next_pid, act_next, self.streams.h2d[(i + 1) % pool_size])

        self._pid_to_loss_idx = pid_to_loss_idx

        metrics = {
            "loss": total_loss / max(n_train, 1),
            "val_acc": n_val_correct / max(n_val, 1),
            "test_acc": n_test_correct / max(n_test, 1),
            "_n_train": n_train,
        }
        return losses, metrics

    # ==================================================================
    # Backward Pass
    # ==================================================================

    def _backward_last_layer(self, losses: List[Tensor]) -> None:
        """Backward for last layer: loss.backward() per partition.

        For scattered mode: re-gathers features of layer (L-2) into
        device_features[L-1] for checkpoint recompute during backward.
        """
        layer_id = self.model.num_layers - 1
        pool_size = self.config.pool_size
        pids = self._my_pids

        if not pids:
            return

        cache_layer_id = layer_id
        #self._prepare_cache_layer(cache_layer_id)

        # Gradients of this layer are accumulated on the SSD (FTL rows)
        if layer_id > 0 and self.host_gradients[layer_id] is not None:
            self._begin_gradient_layer(layer_id)

        # Prologue: re-gather features for first partition's checkpoint recompute
        if self.config.mode == "grinnder" and layer_id > 0:
            #self._prepare_cache_partition(cache_layer_id, pids[0], "backward")
            self._gather_features("backward", layer_id, pids[0], self.streams.act_h2d[0])

        for i, pid in enumerate(pids):
            pool_idx = i % pool_size
            trace.event("partition", phase="backward", layer=self.model.num_layers - 1, pid=pid)
            loss_idx = self._pid_to_loss_idx[pid]

            # Wait for re-gather to complete
            if self.config.mode == "grinnder" and layer_id > 0:
                self.device_features[layer_id].h2d_synchronize(
                    self.streams.act_h2d[pool_idx]
                )
            self.streams.compute.wait_stream(self.streams.act_h2d[pool_idx])

            # Prefetch re-gather for NEXT partition
            if (
                i < len(pids) - 1
                and pool_size > 1
                and self.config.mode == "grinnder"
                and layer_id > 0
            ):
                next_pid = pids[i + 1]
                next_pool = (i + 1) % pool_size
                #self._prepare_cache_partition(cache_layer_id, next_pid, "backward")
                self._gather_features("backward", layer_id, next_pid, self.streams.act_h2d[next_pool])

            with torch.cuda.stream(self.streams.compute):
                # Free previous partition's re-gathered features
                if i > 0:
                    prev_pid = pids[i - 1]
                    prev_pool = (i - 1) % pool_size
                    if layer_id > 0 and self.host_gradients[layer_id] is not None:
                        t0 = time.perf_counter_ns()
                        self.host_gradients[layer_id].d2h_synchronize(self.streams.d2h[prev_pool])
                        tn = time.perf_counter_ns()
                        stat.write_timestamp("backward", "CPU", t0, tn)


                    df = self.device_features[layer_id]
                    if df.is_allocated(prev_pid):
                        df.release(prev_pid)

                # Backward through loss (triggers checkpoint recompute)
                stat.begin_compute("backward")
                loss = losses[loss_idx]

                t0 = time.perf_counter_ns()
                # Waits inside (re-gather, gradient offload) count for their
                # own category.
                with stat.timed("compute.backward"):
                    loss.backward(retain_graph=False)
                    self.streams.compute.synchronize()

                tn = time.perf_counter_ns()
                stat.compute_timestamp("backward", t0, tn)

                losses[loss_idx] = None
                act = self.activations[layer_id][pid]
                if act is not None:
                    act.untyped_storage().resize_(0)
                    act.grad = None
                    self.activations[layer_id][pid] = None

            if pool_size == 1:
                if layer_id > 0 and self.host_gradients[layer_id] is not None:

                    t0 = time.perf_counter_ns()
                    self.host_gradients[layer_id].d2h_synchronize(self.streams.d2h[0])

                    tn = time.perf_counter_ns()
                    stat.write_timestamp("backward", "CPU", t0, tn)

                if self.device_features[layer_id].is_allocated(pid):
                    self.device_features[layer_id].release(pid)

                if (
                    i < len(pids) - 1
                    and self.config.mode == "grinnder"
                    and layer_id > 0
                ):
                    next_pid = pids[i + 1]
                    #self._prepare_cache_partition(cache_layer_id, next_pid, "backward")
                    self._gather_features("backward", layer_id, next_pid, self.streams.act_h2d[0])

        # GradOffload offloads ∇A^{L-1} during the checkpoint recompute
        # (ours: SSD writes; base: scatter into DRAM). The next backward phase
        # reads it back, so everything from this phase must have landed first.
        if layer_id > 0 and self.host_gradients[layer_id] is not None:
            t0 = time.perf_counter_ns()
            for i, _ in enumerate(pids):
                pool_idx = i % pool_size
                self.host_gradients[layer_id].d2h_synchronize(
                    self.streams.d2h[pool_idx]
                )
            tn = time.perf_counter_ns()
            stat.write_timestamp("backward", "SSD", t0, tn)

        if pool_size > 1:
            last_pid = pids[-1]
            if self.device_features[layer_id].is_allocated(last_pid):
                self.device_features[layer_id].release(last_pid)

        if layer_id > 0:
            self._end_gradient_layer(layer_id)


    def _backward_layer(self, layer_id: int) -> None:
        """Backward for middle layer: activation.backward(gradient).

        Per partition, uploads 3 things:
          1. ∇A^{l+1}_p (gradient from next layer) from host_gradients[layer_id+1]
          2. A^l_p (activation for recompute) -- via ScatteredCheckpoint
          3. GA^{l-1}_p (regathered input) -- via ScatteredCheckpoint
        And offloads 1 thing:
          4. ∇GA^{l-1}_p scattered to host_gradients[layer_id] via GradOffload.backward

        Host serves as write-back buffer for gradient accumulation.
        """
        pool_size = self.config.pool_size
        pids = self._my_pids
        next_grad_layer = layer_id + 1  # gradient index from next layer
        prefetch_next_feature = layer_id > 0
        prefetch_next_gradient = layer_id > 0

        if not pids:
            return

        #self._prepare_cache_layer(layer_id)

        # Gradients of THIS layer are accumulated on the SSD (FTL rows)
        if self.host_gradients[layer_id] is not None:
            self._begin_gradient_layer(layer_id)

        first_pid = pids[0]

        # Prologue: prefetch features for regathering + upload gradient for first pid
        if self.config.mode == "grinnder":
            #self._prepare_cache_partition(layer_id, first_pid, "backward")
            self._gather_features("backward", layer_id, first_pid, self.streams.act_h2d[0])

        # Read gradient from next layer for first partition (SSD -> GPU)
        self._prefetch_gradient(next_grad_layer, first_pid, self.streams.h2d[0])

        for i, pid in enumerate(pids):
            pool_idx = i % pool_size
            trace.event("partition", phase="backward", layer=layer_id, pid=pid)

            # Wait for H2D of gradient and regathered features
            if self.config.mode == "grinnder":
                self.device_features[layer_id].h2d_synchronize(
                    self.streams.act_h2d[pool_idx]
                )
            self.streams.compute.wait_stream(self.streams.h2d[pool_idx])
            self.streams.compute.wait_stream(self.streams.act_h2d[pool_idx])

            with torch.cuda.stream(self.streams.compute):
                # Prefetch next partition: regather features + upload gradient
                if i < len(pids) - 1 and pool_size > 1:
                    next_pid = pids[i + 1]
                    next_pool = (i + 1) % pool_size

                    if self.config.mode == "grinnder" and prefetch_next_feature:
                        #self._prepare_cache_partition(layer_id, next_pid, "backward")
                        self._gather_features("backward", layer_id, next_pid, self.streams.act_h2d[next_pool])

                    if prefetch_next_gradient:
                        self._prefetch_gradient(
                            next_grad_layer, next_pid, self.streams.h2d[next_pool]
                        )

                # Wait for previous gradient scatter to complete
                if i > 0:
                    prev_pid = pids[i - 1]
                    prev_pool = (i - 1) % pool_size
                    if self.host_gradients[layer_id] is not None:
                        t0 = time.perf_counter_ns()
                        self.host_gradients[layer_id].d2h_synchronize(
                            self.streams.d2h[prev_pool]
                        )
                        tn = time.perf_counter_ns()
                        stat.write_timestamp("backward", "CPU", t0, tn)

                    self.device_features[layer_id].release(prev_pid)
                    if self.device_gradients[next_grad_layer] is not None:
                        self.device_gradients[next_grad_layer].release(prev_pid)

                # Wait for this partition's gradient load
                self._wait_gradient(next_grad_layer, pid, self.streams.h2d[pool_idx])

                # Backward: activation.backward(gradient_from_next_layer)
                act = self.activations[layer_id][pid]
                if act is not None and act.grad_fn is not None:
                    grad_buf = self.device_gradients[next_grad_layer]

                    t0 = time.perf_counter_ns()
                    with stat.timed("compute.backward"):
                        if grad_buf is not None and grad_buf.is_allocated(pid):
                            act.backward(grad_buf[pid], retain_graph=False)
                        else:
                            act.backward(retain_graph=False)

                        self.streams.compute.synchronize()

                    tn = time.perf_counter_ns()
                    stat.compute_timestamp("backward", t0, tn)

                    if (
                        self.device_gradients[next_grad_layer] is not None
                        and self.device_gradients[next_grad_layer].is_allocated(pid)
                    ):
                        self.device_gradients[next_grad_layer].release(pid)
                    act.untyped_storage().resize_(0)
                    act.grad = None
                    self.activations[layer_id][pid] = None

                    if (
                        not prefetch_next_feature
                        and pool_size > 1
                        and i < len(pids) - 1
                        and self.config.mode == "grinnder"
                    ):
                        if self.device_features[layer_id].is_allocated(pid):
                            self.device_features[layer_id].release(pid)
                        next_pid = pids[i + 1]
                        next_pool = (i + 1) % pool_size
                        #self._prepare_cache_partition(layer_id, next_pid, "backward")
                        self._gather_features("backward", layer_id, next_pid, self.streams.act_h2d[next_pool])

                    if (
                        not prefetch_next_gradient
                        and pool_size > 1
                        and i < len(pids) - 1
                    ):
                        next_pid = pids[i + 1]
                        next_pool = (i + 1) % pool_size
                        self._prefetch_gradient(
                            next_grad_layer, next_pid, self.streams.h2d[next_pool]
                        )

            if pool_size == 1:
                if self.host_gradients[layer_id] is not None:
                    t0 = time.perf_counter_ns()
                    self.host_gradients[layer_id].d2h_synchronize(
                        self.streams.d2h[0]
                    )
                    tn = time.perf_counter_ns()
                    stat.write_timestamp("backward", "CPU", t0, tn)

                if self.device_features[layer_id].is_allocated(pid):
                    self.device_features[layer_id].release(pid)
                if (
                    self.device_gradients[next_grad_layer] is not None
                    and self.device_gradients[next_grad_layer].is_allocated(pid)
                ):
                    self.device_gradients[next_grad_layer].release(pid)

                if i < len(pids) - 1:
                    next_pid = pids[i + 1]

                    if self.config.mode == "grinnder":
                        #self._prepare_cache_partition(layer_id, next_pid, "backward")
                        self._gather_features("backward", layer_id, next_pid, self.streams.act_h2d[0])

                    self._prefetch_gradient(
                        next_grad_layer, next_pid, self.streams.h2d[0]
                    )

        # Epilogue: synchronize last scatter + free last partition
        if pool_size > 1:
            last_pid = pids[-1]
            last_pool = (len(pids) - 1) % pool_size
            if self.host_gradients[layer_id] is not None:
                t0 = time.perf_counter_ns()
                self.host_gradients[layer_id].d2h_synchronize(
                    self.streams.d2h[last_pool]
                )
                tn = time.perf_counter_ns()
                stat.write_timestamp("backward", "CPU", t0, tn)
            self.device_features[layer_id].release(last_pid)
            if self.device_gradients[next_grad_layer] is not None:
                self.device_gradients[next_grad_layer].release(last_pid)

        # base: flush DRAM gradients to files. ours: already on the SSD.
        self._end_gradient_layer(layer_id)
