#!/usr/bin/env python3
"""Measure replay_trace.py's host-side NVMe parameters on a real machine.

    sudo python3 scripts/measure_device.py /dev/nvme0n1

Read-only; nothing on the device is changed.
    --q          NVMe I/O queue entries - 1            (sysfs, no I/O)
    --mdts       max bytes per command                 (sysfs, no I/O)
    --c-sub-ns   host cost to submit one I/O: fio's submission latency (slat),
                 16 KiB random reads, one I/O per submit call, so an upper
                 bound for a path that submits a whole job at once

The die model's latencies and geometry stay at the FEMU defaults. The bounce
copy cost comes from scripts/bench_copy.cu.

Needs fio and root. Python 3.7+, standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import List, Optional


def read_file(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def parse_fio(stdout: str) -> dict:
    """fio --output-format=json; fio may print warnings before the JSON."""
    return json.loads(stdout[stdout.index("{"):])["jobs"][0]


def slat(side: dict) -> dict:
    s = side["slat_ns"]
    return {"mean": float(s["mean"]),
            "p50": float(s.get("percentile", {}).get("50.000000", s["mean"]))}


def run_fio(dev: str, engine: str, depth: int, runtime: int) -> dict:
    cmd = ["fio", "--name=submit", f"--filename={dev}", "--direct=1", "--readonly",
           f"--ioengine={engine}", "--rw=randread", "--bs=16k", "--norandommap",
           "--randrepeat=0", f"--iodepth={depth}", "--iodepth_batch_submit=1",
           "--size=1g", "--time_based", f"--runtime={runtime}", "--ramp_time=2",
           "--slat_percentiles=1", "--output-format=json"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if r.returncode != 0:
        sys.exit(f"fio failed: {' '.join(cmd)}\n{r.stderr}")
    return parse_fio(r.stdout)["read"]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("device", help="raw NVMe namespace, e.g. /dev/nvme0n1")
    ap.add_argument("--ioengine", default="io_uring", help="io_uring or libaio")
    ap.add_argument("--depth", type=int, default=32)
    ap.add_argument("--runtime", type=int, default=10, help="seconds")
    a = ap.parse_args(argv)

    dev = os.path.realpath(a.device)
    name = os.path.basename(dev)
    if not os.path.exists(f"/sys/block/{name}"):
        sys.exit(f"{dev}: not a whole block device (want e.g. /dev/nvme0n1, not a partition)")

    hw_kb = read_file(f"/sys/block/{name}/queue/max_hw_sectors_kb")
    qdepth = read_file("/sys/module/nvme/parameters/io_queue_depth")
    mdts = int(hw_kb) * 1024 if hw_kb else None
    q = int(qdepth) - 1 if qdepth else None   # one slot of an NVMe queue stays empty

    r = run_fio(dev, a.ioengine, a.depth, a.runtime)
    s = slat(r)

    print(f"device       {dev}")
    print(f"queue        {qdepth} entries per I/O queue" if qdepth else
          "queue        unknown (/sys/module/nvme/parameters/io_queue_depth missing)")
    print(f"max transfer {mdts} B" if mdts else "max transfer unknown")
    print(f"submission   {s['p50']:.0f} ns p50, {s['mean']:.0f} ns mean per I/O "
          f"({a.ioengine}, depth {a.depth}, {r['iops']:.0f} IOPS)")

    flags = []
    if q:
        flags.append(f"--q {q}")
    if mdts:
        flags.append(f"--mdts {mdts}")
    flags.append(f"--c-sub-ns {s['p50']:.0f}")
    print("\nreplay flags:  " + " ".join(flags))
    print("bounce copy:   nvcc -O2 -o bench_copy scripts/bench_copy.cu && ./bench_copy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
