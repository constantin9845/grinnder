#!/usr/bin/env python3
"""Share of training time spent reading neighbor (boundary) features, base mode.

Reads the time breakdown a run saves (--breakdown_json, default
time_breakdown.json) and prints, per run:

    [neighbor feature read X% | other IO Y% | rest Z%]

  neighbor feature read  waiting for SSD reads of input-feature partition files
                         (layer 0) that are loaded only because the target
                         partition needs some of their rows as boundary rows,
                         in the forward gather and the backward regather
  other IO               all other SSD waiting: the target partition's own
                         file, hidden-layer activations (incl. their neighbor
                         partitions), gradients, writes
  rest                   everything else: compute, host<->GPU copies, CPU
                         gather of rows, Python, ...

All three are exposed (waited-for) time as a share of the epochs' wall time;
they add up to 100%. Preprocessing and graph loading are not included.

Base mode reads whole partition files, so "neighbor feature read" is the time
for those whole files, not only for the rows used. With --activations, the
neighbor reads of hidden-layer activations move from "other IO" into the
first column.

--details also prints the neighbor read amplification: bytes of neighbor
partition files read from the SSD / bytes of boundary rows the gathers used.
Partitions already in the DRAM cache cost no read, so it can be below 1x.

Needs a run made with this version of GriNNder (it records the neighbor
reads under ssd.host.read.neighbor_*).

Examples:
  python scripts/neighbor_read_share.py time_breakdown.json
  python scripts/neighbor_read_share.py medium_64p.json medium_256p.json --skip-first
"""

import argparse
import json
import sys

NEIGHBOR_FEATURES = "ssd.host.read.neighbor_features"
NEIGHBOR_ACTIVATIONS = "ssd.host.read.neighbor_activations"


def load(path):
    with open(path) as f:
        data = json.load(f)
    if "epochs" not in data or not data["epochs"]:
        raise SystemExit(f"{path}: no epochs recorded")
    return data


def shares(data, skip_first, with_activations):
    epochs = data["epochs"]
    if skip_first and len(epochs) > 1:
        epochs = epochs[1:]
    wall = sum(e["wall_s"] for e in epochs)
    ssd = sum(e["detail_totals"].get("ssd", 0.0) for e in epochs)
    neigh = sum(e["detail_totals"].get(NEIGHBOR_FEATURES, 0.0) for e in epochs)
    neigh_act = sum(e["detail_totals"].get(NEIGHBOR_ACTIVATIONS, 0.0) for e in epochs)
    if with_activations:
        neigh += neigh_act
    counts = {}
    for e in epochs:
        for k, v in e.get("count_totals", {}).items():
            counts[k] = counts.get(k, 0) + v
    return {
        "epochs": len(epochs),
        "wall": wall,
        "neighbor": neigh,
        "other_io": max(0.0, ssd - neigh),
        "rest": max(0.0, wall - ssd),
        "neighbor_act": neigh_act,
        "counts": counts,
    }


def pct(x, wall):
    return 100.0 * x / wall if wall > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="+", help="time_breakdown.json files (one per run)")
    ap.add_argument("--skip-first", action="store_true",
                    help="leave out the first epoch (warm-up) when a run has more than one")
    ap.add_argument("--activations", action="store_true",
                    help="also count neighbor reads of hidden-layer activations as neighbor reads")
    ap.add_argument("--details", action="store_true", help="also print seconds and read counts")
    args = ap.parse_args()

    status = 0
    for path in args.files:
        data = load(path)
        meta = data.get("meta", {})
        if meta.get("io_mode") not in (None, "base"):
            print(f"{path}: io_mode={meta.get('io_mode')}, this script is for base mode; skipped",
                  file=sys.stderr)
            status = 1
            continue
        s = shares(data, args.skip_first, args.activations)
        if s["neighbor"] == 0.0 and s["neighbor_act"] == 0.0:
            print(f"{path}: no neighbor reads recorded (run made with an older version, "
                  f"or every dependency stayed cached)", file=sys.stderr)
        w = s["wall"]
        label = "neighbor feature+activation read" if args.activations else "neighbor feature read"
        print(f"{path}: [{label} {pct(s['neighbor'], w):.1f}% | "
              f"other IO {pct(s['other_io'], w):.1f}% | rest {pct(s['rest'], w):.1f}%]")
        if args.details:
            c = s["counts"]
            print(f"    {s['epochs']} epoch(s), wall {w:.1f}s: neighbor {s['neighbor']:.1f}s, "
                  f"other IO {s['other_io']:.1f}s, rest {s['rest']:.1f}s")
            for kind in ("features", "activations"):
                loads = c.get(f"base.neighbor_{kind}.loads", 0)
                nbytes = c.get(f"base.neighbor_{kind}.bytes", 0)
                needed = c.get(f"base.neighbor_{kind}.needed_bytes", 0)
                if not (loads or needed):
                    continue
                amp = f"{nbytes / needed:.2f}x" if needed else "-"
                print(f"    neighbor {kind}: {needed / 1e9:.1f} GB of boundary rows used, "
                      f"{nbytes / 1e9:.1f} GB read from SSD in {loads:,} partition loads "
                      f"-> read amplification {amp}")
            meta_s = ", ".join(f"{k}={v}" for k, v in meta.items())
            if meta_s:
                print(f"    run: {meta_s}")
    sys.exit(status)


if __name__ == "__main__":
    main()
