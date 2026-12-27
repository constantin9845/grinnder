"""Train GCN or GAT on a graph prepared by scripts/partition_edge_list.py
(Twitter-2010, Friendster, ...).

These graphs have no features or labels, so both are random: use the runs for
I/O, timing and traces, the accuracy means nothing. Features are generated one
partition at a time and only stored on the SSD.

Before anything is written, the SSD space of the whole run is compared with the
size of the SSD (grinnder/stats/ssd_space.py). With --io_mode ours every epoch
writes new flash pages (no GC), so more epochs need more space.

Usage:
  python scripts/partition_edge_list.py --edges twitter-2010.txt.gz --name twitter
  python examples/train_edge_list.py --partitions data/grinnder_partitions/twitter_metis_64p.pt \
      --hidden 128 --row_order grouped --gds 2 --trace

--row_order grouped rebuilds the adjacencies in RAM (about 12 bytes per edge);
with the original order they are read from the file as needed.
"""

import argparse
import os
import shutil
import statistics
import time

import torch

from grinnder import GriNNderConfig, Trainer
from grinnder.data.partition import _effective_row_order, _graph_from_partition_cache
from grinnder.stats import stat, trace
from grinnder.stats.ssd_space import ssd_space
from grinnder.utils import fix_seed, report_memory
from train_igb_metis import build_model, parse_size_gb

RAW_DEVICE = "/dev/nvme0n1"     # what the host FTL writes to (grinnder/ftl/ftl.py)
FTL_BYTES = 8 * 8 * 1024 * 512 * 16384      # FTL.get_flash_layout


class RandomFeatures:
    """Random input features, made when a partition asks for them. The same
    rows always get the same values."""

    resident_nbytes = 0

    def __init__(self, rows: int, dim: int, seed: int):
        self.shape = (rows, dim)
        self.seed = seed

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def with_permutation(self, perm):
        return self

    def partition(self, start: int, end: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + start)
        return torch.randn(end - start, self.shape[1], generator=g)


def load_graph(path: str, feat_dim: int, num_classes: int, seed: int, config: GriNNderConfig):
    cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "adj_csr" not in cache:
        raise SystemExit(f"{path} has no adjacencies: run scripts/partition_edge_list.py again")
    config.num_parts = cache["num_parts"]
    n = cache["num_nodes"]
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    y[0] = num_classes - 1                  # num_classes is taken from the largest label
    r = torch.rand(n, generator=g)
    return _graph_from_partition_cache(
        cache, RandomFeatures(n, feat_dim, seed), y, r < 0.6, (r >= 0.6) & (r < 0.8), r >= 0.8,
        backend=None, row_order=_effective_row_order(config), config=config)


def ssd_bytes(io_mode: str, storage_dir: str) -> int:
    if io_mode == "base":
        return shutil.disk_usage(storage_dir).total
    fd = os.open(RAW_DEVICE, os.O_RDONLY)
    try:
        return min(os.lseek(fd, 0, os.SEEK_END), FTL_BYTES)
    finally:
        os.close(fd)


def check_space(args, graph, dims) -> None:
    s = ssd_space(graph.partition_sizes, graph.expanded_sizes,
                  [a[1].numel() for a in graph.adj_csr], dims, args.io_mode)
    need = s["once"] + s["epoch"] * (args.epochs if args.io_mode == "ours" else 1)
    have = ssd_bytes(args.io_mode, args.storage_dir)
    if args.ssd_limit_gb:
        have = min(have, args.ssd_limit_gb * 1e9)
    gb = lambda b: f"{b / 1e9:.1f} GB"
    print(f"\nSSD space: needs {gb(need)} of {gb(have)} (adjacency {gb(s['adjacency'])}, "
          f"features {gb(s['features'])}, per epoch: activations {gb(s['activations'])}, "
          f"gradients {gb(s['gradients'])})")
    if need > have:
        raise SystemExit("Does not fit on the SSD: use a smaller --hidden or --feat_dim, fewer "
                         "--epochs, or partition into fewer parts. Nothing was written.")
    if args.grad_dedup:
        print("  not counted: --grad_dedup rewrites whole pages and may need more or less")


def main():
    p = argparse.ArgumentParser(description="Train on a graph from scripts/partition_edge_list.py")
    p.add_argument("--partitions", required=True, help=".pt file from partition_edge_list.py")
    p.add_argument("--feat_dim", type=int, default=128)
    p.add_argument("--num_classes", type=int, default=16)
    p.add_argument("--model", default="gcn", choices=["gcn", "gat"])
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=1, help="GAT attention heads")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--storage_dir", default="/mnt/nvme")
    p.add_argument("--ssd_limit_gb", type=float, default=0,
                   help="stop if the run needs more than this many GB (10^9 bytes); the size of "
                        "the SSD is always checked")
    p.add_argument("--runtime_safety_margin_gb", type=float, default=8.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pool_size", type=int, default=2)
    p.add_argument("--io_mode", "--io-mode", dest="io_mode", default="ours",
                   choices=["base", "ours"])
    p.add_argument("--cache-size", "--cache_size", dest="cache_size", default=None,
                   help="base only: DRAM limit for the partition cache, e.g. 16GB")
    p.add_argument("--gds", type=int, default=0, choices=[0, 1, 2],
                   help="ours only, as in train_igb_metis.py")
    p.add_argument("--trace", action="store_true",
                   help="write <breakdown_json stem>_trace_epoch<N>.jsonl")
    p.add_argument("--breakdown_json", default="time_breakdown.json")
    p.add_argument("--row_order", default="original", choices=["original", "grouped"])
    p.add_argument("--grad_dedup", action="store_true")
    args = p.parse_args()
    ours = args.io_mode == "ours"
    args.grad_dedup = args.grad_dedup and ours

    fix_seed(args.seed)
    config = GriNNderConfig(
        mode="grinnder",
        storage_dir=args.storage_dir,
        cache_mode="partition_lru",
        runtime_safety_margin_gb=args.runtime_safety_margin_gb,
        pool_size=args.pool_size,
        device=args.device,
        io_mode=args.io_mode,
        cache_size_gb=parse_size_gb(args.cache_size) if args.cache_size else 0.0,
        gds=bool(args.gds) and ours,
        gds_emulate=args.gds == 2 and ours,
        row_order=args.row_order,
        grad_dedup=args.grad_dedup,
        grad_row_bytes=args.hidden * (args.heads if args.model == "gat" else 1) * 4,
    )

    print(f"Loading {args.partitions}...")
    t0 = time.time()
    graph = load_graph(args.partitions, args.feat_dim, args.num_classes, args.seed, config)
    print(f"  {graph.num_nodes:,} nodes, {graph.num_edges:,} edges with self-loops, "
          f"{graph.num_parts} partitions, {sum(graph.expanded_sizes) / graph.num_nodes:.2f} rows "
          f"per node with boundary rows, {time.time() - t0:.1f}s")
    print(f"  {report_memory('After load')}")

    model = build_model(args, graph)
    check_space(args, graph, model.layer_dims())    # before the Trainer: it writes to the SSD
    model = model.to(args.device)
    trainer = Trainer(model=model, graph=graph, config=config)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()

    if args.trace:
        stem = args.breakdown_json
        stem = stem[:-5] if stem.endswith(".json") else stem
        trace.start(f"{stem}_trace_epoch{{}}.jsonl")
        if ours and not args.gds:
            print("[trace] note: no SSD I/O events with --io_mode ours --gds 0; use --gds 1 or 2")

    times = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        metrics = trainer.train_epoch(optimizer, criterion)
        times.append(time.time() - t0)
        stat.print_timeline()
        stat.breakdown.print_epoch(title=f"epoch {epoch}")
        if args.trace and trace.paths:
            print(f"Trace saved to {trace.paths[-1]}")
        print(f"epoch {epoch}: loss {metrics['loss']:.4f}, {times[-1]:.1f}s")

    print(f"\nMedian epoch {statistics.median(times):.1f}s. {report_memory('Final')}")
    stat.breakdown.print_summary()
    stat.breakdown.save(args.breakdown_json)
    print(f"Time breakdown saved to {args.breakdown_json}")


if __name__ == "__main__":
    main()
