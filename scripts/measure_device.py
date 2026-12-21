#!/usr/bin/env python3
"""Measure replay_trace.py's host-side NVMe parameters on a real machine.

    sudo python3 scripts/measure_device.py /dev/nvme0n1

Read-only; nothing on the device is changed.
    --q          NVMe I/O queue entries - 1            (sysfs, no I/O)
    --mdts       max bytes per command                 (sysfs, no I/O)
    --c-sub-ns   cost of one submit call carrying --sub-batch I/Os: the time
                 io_submit() takes to hand N 16 KiB O_DIRECT reads to the
                 kernel (Linux native AIO), N = 1, 32, 128. The reads are reaped
                 between calls and not timed.

The kernel's batched submit stands in for cuFile's (cuFileBatchIOSubmit cannot
be measured without a working GDS setup). Times include Python's call overhead
(about 1 us), which matters only for small batches.

The die model's latencies and geometry stay at the FEMU defaults. The bounce
copy cost comes from scripts/bench_copy.cu.

Needs root and Linux (x86_64 or aarch64). Python 3.7+, standard library only.
"""

from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import platform
import random
import statistics
import sys
import time
from typing import Dict, List, Optional

PAGE = 16384
BATCHES = (1, 32, 128)

# Native AIO syscall numbers.
_NR = {
    "x86_64": {"io_setup": 206, "io_destroy": 207, "io_getevents": 208, "io_submit": 209},
    "aarch64": {"io_setup": 0, "io_destroy": 1, "io_submit": 2, "io_getevents": 4},
}
IOCB_CMD_PREAD = 0


class Iocb(ctypes.Structure):
    """struct iocb from <linux/aio_abi.h> (little-endian), 64 bytes."""
    _fields_ = [
        ("aio_data", ctypes.c_uint64),
        ("aio_key", ctypes.c_uint32),
        ("aio_rw_flags", ctypes.c_int32),
        ("aio_lio_opcode", ctypes.c_uint16),
        ("aio_reqprio", ctypes.c_int16),
        ("aio_fildes", ctypes.c_uint32),
        ("aio_buf", ctypes.c_uint64),
        ("aio_nbytes", ctypes.c_uint64),
        ("aio_offset", ctypes.c_int64),
        ("aio_reserved2", ctypes.c_uint64),
        ("aio_flags", ctypes.c_uint32),
        ("aio_resfd", ctypes.c_uint32),
    ]


class IoEvent(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64), ("obj", ctypes.c_uint64),
                ("res", ctypes.c_int64), ("res2", ctypes.c_int64)]


def read_file(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


class Aio:
    def __init__(self, fd: int, max_batch: int, region: int):
        nr = _NR.get(platform.machine())
        if nr is None:
            sys.exit(f"unsupported CPU {platform.machine()} (want x86_64 or aarch64)")
        self.nr = nr
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.syscall.restype = ctypes.c_long
        self.fd = fd
        self.region = region
        self.ctx = ctypes.c_ulong(0)
        self._call("io_setup", ctypes.c_long(max_batch), ctypes.byref(self.ctx))
        # page-aligned buffers for O_DIRECT, one per I/O of the largest batch
        self.buf = mmap.mmap(-1, max_batch * PAGE)
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.iocbs = (Iocb * max_batch)()
        self.ptrs = (ctypes.POINTER(Iocb) * max_batch)(
            *[ctypes.pointer(c) for c in self.iocbs])
        self.events = (IoEvent * max_batch)()

    def _call(self, name: str, *args) -> int:
        r = self.libc.syscall(ctypes.c_long(self.nr[name]), *args)
        if r < 0:
            e = ctypes.get_errno()
            sys.exit(f"{name} failed: {os.strerror(e)}")
        return r

    def submit_ns(self, n: int) -> int:
        """One io_submit() of n reads (timed), then reap them (not timed)."""
        for i in range(n):
            c = self.iocbs[i]
            c.aio_data = i
            c.aio_lio_opcode = IOCB_CMD_PREAD
            c.aio_fildes = self.fd
            c.aio_buf = self.base + i * PAGE
            c.aio_nbytes = PAGE
            c.aio_offset = random.randrange(self.region // PAGE) * PAGE
        nr_submit = ctypes.c_long(self.nr["io_submit"])
        ctx, cnt = ctypes.c_ulong(self.ctx.value), ctypes.c_long(n)
        t0 = time.perf_counter_ns()
        r = self.libc.syscall(nr_submit, ctx, cnt, self.ptrs)
        t1 = time.perf_counter_ns()
        if r != n:
            sys.exit(f"io_submit returned {r} for {n} reads "
                     f"({os.strerror(ctypes.get_errno()) if r < 0 else 'partial'})")
        got = 0
        while got < n:
            got += self._call("io_getevents", ctypes.c_ulong(self.ctx.value),
                              ctypes.c_long(n - got), ctypes.c_long(n - got),
                              self.events, None)
        return t1 - t0

    def close(self) -> None:
        self._call("io_destroy", ctypes.c_ulong(self.ctx.value))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("device", help="raw NVMe namespace, e.g. /dev/nvme0n1")
    ap.add_argument("--calls", type=int, default=2000, help="timed calls per batch size")
    ap.add_argument("--region-gib", type=float, default=1.0, help="reads land in the first N GiB")
    a = ap.parse_args(argv)

    dev = os.path.realpath(a.device)
    name = os.path.basename(dev)
    if not os.path.exists(f"/sys/block/{name}"):
        sys.exit(f"{dev}: not a whole block device (want e.g. /dev/nvme0n1, not a partition)")

    hw_kb = read_file(f"/sys/block/{name}/queue/max_hw_sectors_kb")
    qdepth = read_file("/sys/module/nvme/parameters/io_queue_depth")
    mdts = int(hw_kb) * 1024 if hw_kb else None
    q = int(qdepth) - 1 if qdepth else None   # one slot of an NVMe queue stays empty

    fd = os.open(dev, os.O_RDONLY | os.O_DIRECT)
    aio = Aio(fd, max(BATCHES), int(a.region_gib * 2**30))
    per_call: Dict[int, float] = {}
    try:
        for n in BATCHES:
            for _ in range(50):                      # warm-up
                aio.submit_ns(n)
            per_call[n] = statistics.median(aio.submit_ns(n) for _ in range(a.calls))
    finally:
        aio.close()
        os.close(fd)

    print(f"device       {dev}")
    print(f"queue        {qdepth} entries per I/O queue" if qdepth else
          "queue        unknown (/sys/module/nvme/parameters/io_queue_depth missing)")
    print(f"max transfer {mdts} B" if mdts else "max transfer unknown")
    print("\nsubmit call (io_submit, 16 KiB O_DIRECT reads), median of "
          f"{a.calls} calls")
    print(f"  {'I/Os per call':>14} {'per call':>12} {'per I/O':>10}")
    for n in BATCHES:
        print(f"  {n:14d} {per_call[n] / 1e3:9.2f} us {per_call[n] / n:7.0f} ns")

    flags = []
    if q:
        flags.append(f"--q {q}")
    if mdts:
        flags.append(f"--mdts {mdts}")
    flags.append(f"--c-sub-ns {per_call[128]:.0f} --sub-batch 128")
    print("\nreplay flags:  " + " ".join(flags))
    print("bounce copy:   nvcc -O2 -o bench_copy scripts/bench_copy.cu && ./bench_copy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
