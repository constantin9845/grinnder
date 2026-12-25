"""GriNNder configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Any, List, Literal


def _default_threads() -> int:
    env_value = os.environ.get("GRINNDER_PARTITION_THREADS")
    if env_value:
        return max(1, int(env_value))
    return os.cpu_count() or 1


@dataclass
class GriNNderConfig:
    """Configuration for GriNNder training.

    Training Modes:
        'hongtu':   Baseline. Standard PyTorch activation checkpointing with
                    alpha-fold redundant snapshots in host RAM. When host memory
                    overflows, OS swap kicks in (unmanaged, random I/O).
        'grinnder': Full Structured Storage Offloading (SSO). Regathering
                    eliminates snapshot redundancy. Application-managed NVMe
                    storage with partition-wise caching. Cache auto-adapts to
                    available host memory:
                      - layer working set fits -> lru_layer
                      - tight RAM -> partition_lru

    Cache Modes (only used when mode='grinnder'):
        'auto':          Select lru_layer, then partition_lru under pressure.
        'lru_layer':     Evict whole layers in LRU order.
        'partition_lru': Evict individual partitions in LRU order.
    """

    # Training mode
    mode: Literal["hongtu", "grinnder"] = "grinnder"

    # Partitioning (delegates to grdpart)
    num_parts: int = 8
    partitioner: Literal["grinnder", "spinner"] = "grinnder"
    partitioner_kwargs: Dict[str, Any] = field(
        default_factory=lambda: {
            "capacity": 1.1,
            "beta": 1.0,
            "max_iter": 50,
            "num_threads": _default_threads(),
        }
    )

    # Storage (used when mode='grinnder')
    storage_dir: str = "/pci5_nvme/grinnder"

    # Cache replacement policy (used when mode='grinnder')
    cache_mode: Literal["auto", "lru_layer", "partition_lru"] = "auto"
    host_memory_budget_gb: float = 0  # 0 = auto-detect
    runtime_safety_margin_gb: float = 0.0

    # Storage I/O path (used when mode='grinnder'):
    #   'ours': host FTL on the raw device; targeted rows SSD <-> GPU,
    #           host memory only as staging.
    #   'base': original GriNNder; partition files on a filesystem, whole
    #           partitions SSD -> DRAM cache (LRU), gather DRAM -> GPU.
    io_mode: Literal["ours", "base"] = "ours"
    # Base only: DRAM budget (GB) for cached activation partitions, used as is.
    # 0 = derive from available memory (host_memory_budget_gb / safety margin).
    cache_size_gb: float = 0.0

    # Order of the rows inside each partition (io_mode="ours" only; base
    # and other setups always use "original"):
    #   'original': partitioner order.
    #   'grouped':  rows needed by no other partition first, then rows
    #               grouped by which partitions need them, so each boundary
    #               gather reads fewer, larger SSD ranges. Same results;
    #               applied on top of the partition cache at load time.
    row_order: Literal["original", "grouped"] = "original"

    # Ours only: how gradients are kept on the SSD during backward.
    #   False: each partition writes its whole input gradient once (one
    #          sequential write); the owner sums the copies when it reads.
    #          Boundary rows are stored once per partition that uses them.
    #   True:  one gradient row per node: each partition adds its rows into
    #          the owners' gradient tensors, a whole flash page at a time:
    #          pages that already hold partial sums are read, the rows added,
    #          and every page written to a fresh physical page (a flash page is
    #          never programmed twice). --row_order grouped puts the rows of a
    #          partition on fewer pages.
    grad_dedup: bool = False

    # Ours only, either gradient mode: right after partitioning (or loading
    # the partition cache), print which gradient rows and flash pages other
    # partitions add into in one backward layer, and what that costs with
    # grad_dedup (grinnder/stats/grad_profile.py). grad_profile_top: rows listed, ranked
    # by updates; 0 turns the profile off. grad_row_bytes: bytes of one
    # gradient row (hidden width * 4 for fp32); 0 = row counts only, no
    # page counts. flash_page_bytes must match the host FTL's page size.
    # grad_profile_dram_gb: DRAM budgets for the write-back cache table
    # (needs grad_row_bytes); the size that removes every RMW is always added.
    grad_profile_top: int = 20
    grad_row_bytes: int = 0
    flash_page_bytes: int = 16384
    grad_profile_dram_gb: List[float] = field(default_factory=lambda: [1.0, 4.0, 16.0])

    # Ours only: SSD <-> GPU data path of the FTL reads and writes.
    #   False: NVMe passthrough on the raw device + pinned host buffer.
    #   True:  cuFile batch I/O (GPUDirect Storage), with the C++
    #          workarounds the real GDS path needs.
    # Set it with --gds 0|1|2 in the training scripts; nothing else decides it.
    gds: bool = False
    # Ours + gds only (--gds 2): force cuFile into compat mode, so data goes
    # through cuFile's host bounce buffers instead of directly SSD <-> GPU.
    # Everything else is the same as gds alone (--gds 1): cuFile calls,
    # batches, workarounds, batch lock and trace events.
    gds_compat: bool = False

    # Adjacency (mode='grinnder', both io_modes): the Trainer writes every
    # partition's CSR to the SSD at startup and reads it from there on every
    # use. release_host_adjacency=True then drops the graph's in-RAM copy
    # (graph.adj_csr[pid] becomes None), so that graph cannot feed another
    # Trainer; set False to build several Trainers from one graph.
    release_host_adjacency: bool = True

    # System
    device: str = "cuda:0"
    pool_size: int = 2  # Double buffering
    preprocess_workers: int = field(default_factory=_default_threads)

    # Multi-GPU
    num_gpus: int = 1
