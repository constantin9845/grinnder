"""Train GCN or GAT on IGB-Medium (10M nodes, 120M edges) with GriNNder.

This is the real-world benchmark from the paper. With 10M nodes and 1024-dim
features, the intermediate activations exceed GPU memory, requiring GriNNder's
storage offloading.

Usage:
  python examples/train_igb.py --igb_root data/igb_datasets
  python examples/train_igb.py --igb_root data/igb_datasets --mode hongtu
  python examples/train_igb.py --igb_root data/igb_datasets --cache_mode lru_layer --storage_dir /pci5_nvme/grinnder
"""

import argparse
import statistics
import time

import torch

from grinnder import GAT, GCN, GriNNderConfig, Trainer, build_partitioned_graph, build_partitioned_graph_metis
from grinnder.data.datasets import load_igb
from grinnder.utils import fix_seed, get_default_partitioner_threads, report_memory
from grinnder.stats import stat, trace


def parse_size_gb(text: str) -> float:
    """'16GB' / '512MB' / '1TB' / '16' (GB) -> GB."""
    s = text.strip().upper().replace(" ", "")
    for suffix, scale in (("TB", 1024.0), ("GB", 1.0), ("MB", 1 / 1024.0), ("G", 1.0), ("M", 1 / 1024.0)):
        if s.endswith(suffix):
            return float(s[: -len(suffix)]) * scale
    return float(s)


def build_model(args, graph):
    if args.model == "gcn":
        return GCN(
            in_channels=graph.feat_dim,
            hidden_channels=args.hidden,
            out_channels=graph.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout,
            norm=True,
        )
    if args.model == "gat":
        return GAT(
            in_channels=graph.feat_dim,
            hidden_channels=args.hidden,
            out_channels=graph.num_classes,
            num_layers=args.num_layers,
            heads=args.heads,
            dropout=args.dropout,
            norm=True,
        )
    raise ValueError(f"Unsupported model: {args.model}")


def main():
    parser = argparse.ArgumentParser(description="Train GCN or GAT on IGB-Medium with GriNNder")
    parser.add_argument("--igb_root", type=str, default="data/igb_datasets",
                        help="Path to igb_datasets directory")
    parser.add_argument("--igb_size", type=str, default="medium",
                        choices=["tiny", "small", "medium", "large"])
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True,
                        help="Download homogeneous IGB tiny/small/medium if missing")
    parser.add_argument("--confirm_download", action="store_true",
                        help="Skip the interactive prompt for large IGB downloads")
    parser.add_argument("--num_classes", type=int, default=19, choices=[19, 2983])
    parser.add_argument("--mode", type=str, default="grinnder", choices=["hongtu", "grinnder"])
    parser.add_argument("--num_parts", type=int, default=32)
    parser.add_argument("--cache_mode", type=str, default="partition_lru",
                        choices=["auto", "lru_layer", "partition_lru"])
    parser.add_argument("--model", type=str, default="gcn", choices=["gcn", "gat"])
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=1, help="GAT attention heads")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--storage_dir", type=str, default="/mnt/nvme")
    parser.add_argument("--runtime_safety_margin_gb", type=float, default=8.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--pool_size", type=int, default=2)
    parser.add_argument("--partition_cache_dir", type=str, default="data/grinnder_partitions")
    parser.add_argument("--no_save_partition_cache", action="store_true")
    parser.add_argument("--partitioner_threads", type=int, default=get_default_partitioner_threads())
    parser.add_argument("--preprocess_workers", type=int, default=get_default_partitioner_threads())
    parser.add_argument("--materialize_features", action="store_true",
                        help="Load the full IGB feature matrix into RAM instead of using mmap")
    
    parser.add_argument("--io_mode", "--io-mode", dest="io_mode", type=str, default="ours",
                        choices=["base", "ours"],
                        help="ours: host FTL, targeted rows SSD<->GPU. "
                             "base: original GriNNder, partition files + DRAM cache.")
    parser.add_argument("--cache-size", "--cache_size", dest="cache_size", type=str, default=None,
                        help="Base only: DRAM limit for the partition cache, e.g. 16GB, 512MB, 16 "
                             "(GB). Default: available memory minus safety margin.")
    parser.add_argument("--gds", type=int, default=0, choices=[0, 1, 2],
                        help="Ours only. 1: SSD<->GPU reads/writes via cuFile batch I/O "
                             "(GPUDirect Storage). 2: emulates 1 for --trace: same I/Os, "
                             "batches and events, done with NVMe ioctls instead of cuFile. "
                             "0 (default): NVMe passthrough + pinned host buffer. "
                             "Ignored with --io_mode base.")
    parser.add_argument("--trace", action="store_true",
                        help="Write a chronological event log of every epoch to "
                             "<breakdown_json stem>_trace_epoch<N>.jsonl. SSD I/O events "
                             "(each cuFile batch and I/O completion) only with --gds 1 or 2.")
    parser.add_argument("--breakdown_json", type=str, default="time_breakdown.json",
                        help="Where to save the per-epoch time breakdown (SSD / data movement / compute).")
    parser.add_argument("--row_order", type=str, default="original", choices=["original", "grouped"],
                        help="Ours only, off by default. grouped: order rows inside each "
                             "partition by which partitions need them as boundary rows, so "
                             "boundary reads are fewer and larger. Same results. Uses the same "
                             "partition cache. Ignored with --io_mode base.")
    parser.add_argument("--grad_dedup", action="store_true",
                        help="Ours only, off by default. Store one gradient row per node: each "
                             "partition adds its gradient rows into the owners' gradient tensors "
                             "instead of writing its own copy, page by page (read the page if it "
                             "already holds partial sums, add, write it to a fresh flash page; no "
                             "page is programmed twice). Ignored with --io_mode base.")
    args = parser.parse_args()
    if args.row_order == "grouped" and args.io_mode != "ours":
        print("--row_order grouped only applies to io_mode=ours; using original")
        args.row_order = "original"
    if args.grad_dedup and args.io_mode != "ours":
        print("--grad_dedup only applies to io_mode=ours; ignored")
        args.grad_dedup = False
    cache_size_gb = parse_size_gb(args.cache_size) if args.cache_size else 0.0
    if args.io_mode == "base" and args.cache_mode != "partition_lru":
        print(f"io_mode=base uses cache_mode=partition_lru (was {args.cache_mode})")
        args.cache_mode = "partition_lru"

    fix_seed(args.seed)
    device = args.device

    # ---- Load dataset ----
    print(f"\n\nLoading IGB-{args.igb_size} dataset from {args.igb_root}...")
    t0 = time.time()
    data = load_igb(
        args.igb_root,
        size=args.igb_size,
        num_classes=args.num_classes,
        mmap_features=not args.materialize_features,
        download=args.download,
        confirm_download=args.confirm_download,
    )
    t_load = time.time() - t0
    print(f"  Loaded in {t_load:.1f}s")
    print(f"  Nodes: {data.num_nodes:,}, Edges: {data.edge_index.size(1):,}, "
          f"Features: {data.x.size(1)}, Classes: {args.num_classes}")
    print(f"  Train: {data.train_mask.sum():,}, Val: {data.val_mask.sum():,}, "
          f"Test: {data.test_mask.sum():,}")
    print(f"  {report_memory('After load')}")

    # ---- Configure ----
    config = GriNNderConfig(
        mode=args.mode,
        num_parts=args.num_parts,
        partitioner="grinnder",
        partitioner_kwargs={
            "capacity": 1.1,
            "beta": 1.0,
            "max_iter": 50,
            "num_threads": args.partitioner_threads,
        },
        preprocess_workers=args.preprocess_workers,
        storage_dir=args.storage_dir,
        cache_mode=args.cache_mode,
        runtime_safety_margin_gb=args.runtime_safety_margin_gb,
        pool_size=args.pool_size,
        device=device,
        io_mode=args.io_mode,
        cache_size_gb=cache_size_gb,
        gds=bool(args.gds) and args.io_mode == "ours",
        gds_emulate=args.gds == 2 and args.io_mode == "ours",
        row_order=args.row_order,
        grad_dedup=args.grad_dedup,
        # one gradient row of a hidden layer, fp32 (for the gradient access profile)
        grad_row_bytes=args.hidden * (args.heads if args.model == "gat" else 1) * 4,
    )
    print(
        f"\nIO mode: {config.io_mode}"
        + (f", Cache size: {cache_size_gb:.2f}GB" if config.io_mode == "base" and cache_size_gb else "")
        + (f", GDS: {'emulated' if config.gds_emulate else 'on' if config.gds else 'off'}"
           if config.io_mode == "ours" else "")
        + f", Row order: {config.row_order}"
        + (f", Gradient dedup: {'on' if config.grad_dedup else 'off'}" if config.io_mode == "ours" else "")
    )
    print(
        f"\nMode: {config.mode}, Partitions: {config.num_parts}, "
        f"Cache: {args.cache_mode}, Partitioner threads: {args.partitioner_threads}, "
        f"Preprocess workers: {args.preprocess_workers}, "
        f"Pool size: {args.pool_size}, "
        f"Safety margin: {args.runtime_safety_margin_gb:.1f}GB"
    )

    # ---- Partition graph ----
    print("\n\n\nPartitioning...")
    cache_path = None
    if args.partition_cache_dir:
        from pathlib import Path

        cache_path = (
            Path(args.partition_cache_dir)
            / f"igb_{args.igb_size}_grinnder_{args.num_parts}p.pt"
        )
    t0 = time.time()
    graph = build_partitioned_graph_metis(
        edge_index=data.edge_index,
        x=data.x,
        y=data.y,
        train_mask=data.train_mask,
        val_mask=data.val_mask,
        test_mask=data.test_mask,
        config=config,
        cache_path=cache_path,
        save_cache=not args.no_save_partition_cache,
    )

    

    t_part = time.time() - t0
    print(f"  Partitioning: {t_part:.1f}s")
    print(f"  Partition sizes: min={min(graph.partition_sizes):,}, "
          f"max={max(graph.partition_sizes):,}, "
          f"avg={sum(graph.partition_sizes)//len(graph.partition_sizes):,}")
    print(f"  {report_memory('After partition')}\n\n")

    print("\n" + "=" * 80)
    print("      PRUNED PARTITION DEPENDENCY ANALYSIS (FROM GRAPH)")
    print("=" * 80)

    for pid in range(graph.num_parts):
        boundaries = graph.boundaries[pid]
        
        active_deps = []
        if boundaries is not None:
            for src_pid, b in enumerate(boundaries):
                if b is not None and b.numel() > 0:
                    active_deps.append((src_pid, b.numel()))
        
        # Sort by node count descending
        active_deps.sort(key=lambda item: item[1], reverse=True)
        total_ext_nodes = sum(count for _, count in active_deps)
        
        print(
            f"PARTITION {pid:02d} | Own Nodes: {graph.partition_sizes[pid]:,d} "
            f"| Total Ext Boundary Nodes Required: {total_ext_nodes:,d}"
        )
        print(f"Connected to {len(active_deps)}/{graph.num_parts - 1} partitions.")
        print("-" * 80)
        
        dep_strings = []
        for src_pid, count in active_deps:
            pct = (count / total_ext_nodes * 100) if total_ext_nodes > 0 else 0.0
            dep_strings.append(f"P{src_pid:02d}: {count:6,d} ({pct:5.1f}%)")
        
        for i in range(0, len(dep_strings), 4):
            print("   " + "  |  ".join(dep_strings[i:i+4]))
            
        print("=" * 80)

    # Free original metadata container; graph keeps an mmap-backed feature source.
    del data
    torch.cuda.empty_cache()

    # ---- Create model ----
    model = build_model(args, graph).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n\nModel: {args.model.upper()} "
        f"({args.num_layers} layers, {args.hidden} hidden, {n_params:,} params) \n\n"
    )

    # ---- Train ----
    trainer = Trainer(model=model, graph=graph, config=config)
    if trainer.cache is not None:
        plan = trainer.cache.memory_plan
        to_gb = lambda nbytes: nbytes / float(1024**3)
        print(
            "Cache plan: \n"
            f"mode={trainer.cache.mode}, \n"
            f"remaining={to_gb(plan.remaining_cache_bytes):.2f}GB, \n"
            f"activation_budget={to_gb(trainer.cache.activation_cache_budget_bytes):.2f}GB, \n"
            f"all_layer_residency={to_gb(plan.all_layer_residency_bytes):.2f}GB, \n"
            f"layer_working_set={to_gb(plan.layer_working_set_bytes):.2f}GB, \n"
            f"safety_margin={to_gb(plan.safety_margin_bytes):.2f}GB\n\n"
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"\nTraining for {args.epochs} epochs...\n")
    print(f"{'Epoch':>6} | {'Loss':>8} | {'Val Acc':>8} | {'Test Acc':>9} | {'Time':>8}")
    print("-" * 56)

    best_val = 0.0
    best_test = 0.0
    epoch_times = []
    t_start = time.time()

    if args.trace:
        stem = args.breakdown_json[:-5] if args.breakdown_json.endswith(".json") else args.breakdown_json
        trace.start(f"{stem}_trace_epoch{{}}.jsonl")
        if not (args.io_mode == "ours" and args.gds):
            print("[trace] note: no SSD I/O events without --io_mode ours --gds 1 or 2")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        metrics = trainer.train_epoch(optimizer, criterion)
        t_epoch = time.time() - t0
        epoch_times.append(t_epoch)

        stat.print_timeline()
        stat.breakdown.print_epoch(title=f"epoch {epoch}")
        if args.trace and trace.paths:
            print(f"Trace saved to {trace.paths[-1]}")
        print(f"Epoch Time = {t_epoch}")
        

        if metrics["val_acc"] > best_val:
            best_val = metrics["val_acc"]
            best_test = metrics["test_acc"]

        print(
            f"{epoch:6d} | {metrics['loss']:8.4f} | {metrics['val_acc']:7.2%} | "
            f"{metrics['test_acc']:8.2%} | {t_epoch:7.1f}s"
        )

    t_total = time.time() - t_start

    print("-" * 56)
    print(
        f"\nTraining complete in {t_total:.1f}s "
        f"({statistics.median(epoch_times):.1f}s median epoch)"
    )
    print(f"Best Val: {best_val:.2%} | Best Test: {best_test:.2%}")
    print(f"\n{report_memory('Final')}")

    stat.breakdown.print_summary()
    stat.breakdown.save(args.breakdown_json)
    print(f"Time breakdown saved to {args.breakdown_json}")


if __name__ == "__main__":
    main()
