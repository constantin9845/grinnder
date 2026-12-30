#!/usr/bin/env python3
"""Replay one --trace epoch (io_mode=ours with --gds 1 or 2, or io_mode=base) on a
flash die model.

    python scripts/replay_trace.py time_breakdown_trace_epoch1.jsonl

Estimates the epoch as if GDS ran at device speed. No measured I/O time is
used: GDS on FEMU is far slower than real hardware, so every GDS wait in the
trace is replaced by the time the die model needs for the job. Only timings
that do not involve cuFile are taken from the trace:
    - the caller's compute / CPU time between its SSD calls
    - per job: thread spawn + wait for the GPU to reach the job (ready_delay),
      for writes the I/O list build + padded-tail prep (pre), for reads with a
      padded tail the scratch -> dst copy (post)

Die model: default FEMU black-box timing. One timeline per LUN, read 40 us /
program 200 us per page, no channel or PCIe cost, no erases (the host FTL has
no GC). A device byte offset maps to a die exactly like the host FTL
(page index = dev_off // PAGE, channel first, then LUN). All I/Os of a job are
submitted at once (at most Q in flight); jobs hold the SSD one at a time, as
with the global cuFile batch lock.

Base traces (--io_mode base: files + DRAM cache, io_uring) use the same die
model and the same rule: every measured SSD wait is replaced. Differences:
    - Requests are the engine's: 8 MiB each, at most 64 in flight; a submit call
      blocks while the ring is full. They are split at --mdts and share the
      --q NVMe queue. Calls can overlap: there is no lock as for GDS jobs.
      The CPU cost of the submit calls is left out, like cuFile's for ours.
    - Files are contiguous on the flash and start on a fresh page run each time
      they are rewritten (no fragmentation, metadata or journal: favors base).
    - DRAM <-> GPU copies that run behind the SSD I/O (gather, gradient scatter,
      uploads) keep their measured duration but are started again on the
      replay's clock. A faster SSD hides less of them, and the rest shows up in
      the "copy wait" row. Only what a wait lasted beyond those copies
      (kernels) stays in "compute".
    - Kernels still running when an SSD call starts are not modeled that way.
      The output gives an upper bound for the time this can hide.
--bounce and --c-sub-ns do not apply to base.

--bounce adds a second replay of the same trace without GDS: the data goes
through a host bounce buffer, so every I/O gets one extra copy (reads: host ->
GPU after the I/O completes; writes: GPU -> host before the write starts).
Each copy costs --copy-ns + bytes / --copy-gbps on one copy engine per
direction, one copy per I/O (roughly what cuFile's compat mode does). Everything else is
the same (die model, all-at-once submission, caller timeline), so the gap
between the two columns is the copy alone. The SSD-side DMA is the same in both
paths and is left out of both.

--ssd-dram SIZE adds a second replay in which the SSD keeps the gradients of the
hottest rows in its own DRAM and adds them up there (ours, duplicated gradients
only; needs --partition-cache, the .pt file of the same graph and partitions).
    - k of a row = other partitions that write a partial gradient for it. Rows
      with k >= a cutoff are hot. The cutoff is the lowest one whose rows fit:
      one running sum per row, for two layers at once (one is read while the
      next is added up) if the trace has more than one gradient layer.
    - Hot rows never reach the flash: every partition's part, the owner's too,
      is added in DRAM, and the owner reads one sum. The other rows are stored
      as before, packed without the hot ones, on the first pages of the same
      tensor.
    - DRAM time is 0 unless --ssd-dram-gbps is given (like channels and PCIe,
      which are not modeled either). With it, an add costs a read and a write
      of the row, a sum one read, next to the job's flash I/Os.
    - The caller's time stays as traced: no host cost for splitting the rows,
      and no gain from adding fewer rows on the GPU.
Die balance and LUN parallelism then describe the replay with the SSD DRAM.

The gradient I/O section counts what the die model charges for the gradient jobs,
per kind and in total: NVMe commands (I/Os after the MDTS split), flash page
reads and flash page programs (one per page an I/O touches, as in the die model),
and their share of all jobs. With --ssd-dram it is shown for both replays.
Ours: the jobs of the gradient "job" events. Base: the reads and writes of the
grad_* files, i.e. gradient partitions the partition cache spilled and read back
(a cache big enough to hold every gradient has none).

The die-balance section shows where the die-model time comes from: page ops vs
distinct pages (I/Os touching the same page again), and the busiest die vs the
same ops spread evenly over all dies (the headroom for placement).

The LUN parallelism section uses the format of FEMU's read statistics (one die =
one LUN, one command = one I/O after the MDTS split), for reads and for writes:
    latency split      command reaching the SSD -> last page done: one page
                       (service), own pages queued on one LUN (self-conflict),
                       LUN busy with other commands (other I/O)
    LUN concurrency    LUNs busy on average while the op has commands in flight;
                       utilization = the same over the whole replayed epoch
    host in flight     commands in flight on average over the whole epoch
All I/Os of a job are submitted at once here, so queueing and concurrency are
higher than FEMU measures for a host that keeps fewer commands in flight.

Options:
    --q 1023               per-queue NVMe depth (I/Os in flight)
    --mdts 131072          max transfer size in bytes; larger I/Os are split
    --c-sub-ns 0           host cost of one submit call (syscall, doorbell)
    --sub-batch 128        I/Os per submit call (cuFile's batch size); a job's
                           I/Os reach the SSD in groups of this many, group b
                           after (b + 1) calls. 1 = one call per I/O
    --read-lat-ns 40000    page read latency
    --write-lat-ns 200000  page program latency
    --link-gbps 7.88       SSD link bandwidth per direction, GB/s (0 = unlimited)
    --page 16384 --nch 8 --nlun 8 --pages-per-block 512 --blocks 1024
                           flash geometry (must match FEMU and the host FTL)
    --allow-orphan-waits   a wait on a job submitted before this epoch counts
                           as already complete, instead of stopping with an error
    --copy-gbps 25         bounce copy bandwidth, GB/s (PCIe Gen4 x16 ~ 25)
    --copy-ns 3000         fixed cost per bounce copy; measure both with
                           scripts/bench_copy.cu on the GPU machine
    --ssd-dram 512MB       also replay with hot gradient rows summed in SSD DRAM
    --partition-cache P    partition cache .pt file, for --ssd-dram
    --ssd-dram-gbps 0      SSD DRAM bandwidth, GB/s; 0 = not modeled
    --compute              split the caller's time outside SSD waits (the
                           "compute" row) by phase and by breakdown timer
    --json                 print the result as one JSON object
    --quiet                no progress output

Progress goes to stderr, one line per stage ([stage/stages] done/total, %,
elapsed, time left): updated in place on a terminal, a new line every 30 s
when stderr is a file or pipe (nohup, 2> log).

Python 3.8+, standard library only (--ssd-dram: numpy, torch to load the cache).
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Progress (stderr)
# ---------------------------------------------------------------------------

class Progress:
    """Progress of one stage on stderr. Off unless main() turns it on, so
    the functions stay quiet when called from tests or other scripts.

    A terminal gets one line rewritten about twice a second; a file or pipe
    gets a new line every 30 s. Every stage ends with a "done in" line."""

    enabled = False
    stages = 0          # set by main(): number of stages in this run
    stage = 0
    _open = False       # a terminal line without its newline yet

    def __init__(self, label: str, total: float, unit: str = "", scale: float = 1.0):
        Progress.stage += 1
        self.label = f"[{Progress.stage}/{Progress.stages}] {label}" if Progress.stages else label
        self.total = max(float(total), 0.0)
        self.unit = unit
        self.scale = scale          # shown value = count / scale (bytes -> MiB)
        self.done = 0.0
        self.tty = sys.stderr.isatty()
        self.every = 0.5 if self.tty else 30.0
        self.t0 = monotonic()
        self.next = self.t0 + self.every

    def add(self, n: float = 1) -> None:
        self.done += n
        if Progress.enabled:
            now = monotonic()
            if now >= self.next:
                self.next = now + self.every
                self._show(now)

    def _show(self, now: float) -> None:
        el = now - self.t0
        if self.total > 0:
            frac = min(self.done / self.total, 1.0)
            left = f", ~{fmt_s(el * (1 - frac) / frac)} left" if frac > 0 else ""
            msg = (f"{self.label}  {fmt_n(self.done / self.scale)}/{fmt_n(self.total / self.scale)}"
                   f" {self.unit}  {frac:6.1%}  {fmt_s(el)} elapsed{left}")
        else:
            msg = f"{self.label}  {fmt_n(self.done / self.scale)} {self.unit}  {fmt_s(el)} elapsed"
        self._emit(msg, final=False)

    def _emit(self, msg: str, final: bool) -> None:
        if self.tty:
            sys.stderr.write("\r" + msg.ljust(100) + ("\n" if final else ""))
            Progress._open = not final
        else:
            sys.stderr.write(msg + "\n")
        sys.stderr.flush()

    def close(self) -> None:
        if Progress.enabled:
            self._emit(f"{self.label}  done in {fmt_s(monotonic() - self.t0)}", final=True)

    @staticmethod
    def end_line() -> None:
        """Finish a half-written terminal line (before printing an error)."""
        if Progress._open:
            sys.stderr.write("\n")
            sys.stderr.flush()
            Progress._open = False


def fmt_s(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s_ = divmod(rem, 60)
    return f"{h}:{m:02d}:{s_:02d}" if h else f"{m}:{s_:02d}"


def fmt_n(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.2f}M"
    if x >= 1e4:
        return f"{x / 1e3:.1f}K"
    return f"{x:.0f}"


CALLER_GDS = ("gds.submit", "gds.wait_begin", "gds.wait_end")
EPOCH_MARKS = ("epoch.begin", "epoch.end")

# Python "job" events of gradient I/O, duplicated (default) and --grad_dedup
GRAD_JOBS = ("write.gradient", "gradient.own", "gradient.others")
GRAD_DEDUP_JOBS = ("write.gradient.rows", "gradient.rmw_read")
HOST_IO_BYTES = 128 * 1024   # GPU_WRITE_MAX_IO in async_transfer.cu
NVME_WINDOW = 64 << 20       # 64mb staging window for bounce-path nvme reads

# Base file I/O: constants of csrc/cpu/io_uring_engine.cpp and StorageBackend
FILE_REQ_BYTES = 8 << 20     # kChunk
FILE_DEPTH = 64              # requests in flight (queue_depth)
FILE_BLOCK = 4096            # kAlign: a partial last block is its own request
FILE_ALIGN = 64 * 1024       # files start at a multiple of this (whole flash pages)
# Base gradient files: HostBuffer(file_prefix="grad_l<l>") -> grad_l<l>_p<pid>.pt, written
# when the partition cache spills a partly summed gradient and read when it comes back
BASE_GRAD_PREFIX = "grad_"
BASE_GRAD_JOBS = ("file.write.gradient", "file.read.gradient")

FTL_PARALLEL_PREFIXES = ("ftl.translate", "ftl.runs")


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class Params:
    q: int = 1023
    mdts: int = 128 * 1024 * 2
    c_sub_ns: float = 870.0      # per submit call
    sub_batch: int = 128         # I/Os per submit call
    read_lat_ns: float = 80_000.0
    write_lat_ns: float = 1_200_000.0
    link_gbps: float = 7.88       # SSD link bandwidth per direction; 1 GB/s = 1 byte/ns
    page: int = 16384
    nch: int = 8
    nlun: int = 8
    pages_per_block: int = 512
    blocks: int = 1024
    bounce_mode: Optional[str] = None          # worst --> 1 bounce per IO / best --> uses 64 min bounce buffer with coalesced ios
    copy_gbps: float = 25.0
    copy_ns: float = 1629.0
    ssd_dram_gbps: float = 0.0   # 0: SSD DRAM accesses take no time
    ftl_threads: int = 1 

    @property
    def ndies(self) -> int:
        return self.nch * self.nlun

    @property
    def capacity(self) -> int:
        # one plane per LUN
        return self.ndies * self.pages_per_block * self.blocks * self.page

    def lat(self, op: str) -> float:
        return self.write_lat_ns if op == "write" else self.read_lat_ns

    def copy_cost(self, nbytes: int) -> float:
        return self.copy_ns + nbytes / self.copy_gbps    # 1 GB/s = 1 byte/ns


# ---------------------------------------------------------------------------
# Trace -> jobs (pass 1)
# ---------------------------------------------------------------------------

@dataclass
class Io:
    io: int          # index in the job's I/O list = submission order
    dev_off: int
    bytes: int
    op: str = "read"


@dataclass
class Batch:
    ios: List[Io] = field(default_factory=list)


@dataclass
class Job:
    id: int
    op: Optional[str] = None
    submit_t: Optional[int] = None
    start_t: Optional[int] = None
    ios_t: Optional[int] = None
    tail_t: Optional[int] = None
    end_t: Optional[int] = None
    batches: Dict[int, Batch] = field(default_factory=dict)
    # derived (no cuFile time in any of them)
    ready_delay: float = 0.0
    pre: float = 0.0
    post: float = 0.0
    setup: float = 0.0
    # base: one file read or write; I/Os = io_uring requests, dev_off is virtual
    file: bool = False
    gpu_busy: bool = False       # kernels were running when it was submitted
    grad: Optional[dict] = None  # args of its "job" event, gradient jobs only
    dram_bytes: int = 0          # SSD DRAM reads + writes (--ssd-dram)
    # replay state
    submitted: bool = False
    ready: float = 0.0
    enq: float = 0.0
    end: float = 0.0
    complete: bool = False
    what: str = ""

    def batch(self, b: int) -> Batch:
        bt = self.batches.get(b)
        if bt is None:
            bt = self.batches[b] = Batch()
        return bt


@dataclass
class Copy:
    """Base: one DRAM <-> GPU copy running behind the caller."""
    id: object
    queue: object                # copies of one queue run one after another
    holds: bool                  # the queue is busy until the copy is done
    stream: Optional[int]
    submit_t: int
    done_t: Optional[float] = None
    start_t: float = 0.0         # as measured: submitted and the queue was free
    cost: Optional[float] = None # measured duration; None: unknown, not modeled
    # replay state
    submitted: bool = False
    start: float = 0.0
    end: float = 0.0


@dataclass
class CopyWait:
    """Base: the caller blocked on copies."""
    begin_t: int
    stream: object = None                                 # stream id or "all"
    copies: List[Copy] = field(default_factory=list)      # waited for until done
    queued: List[Copy] = field(default_factory=list)      # ... until started
    rest: float = 0.0            # measured wait after the copies were done (kernels)


# (seq, t_ns, ev, job id | Copy | CopyWait)
CallerEvent = Tuple[int, int, str, object]


def load_trace(path: str) -> Tuple[Dict[int, Job], List[CallerEvent]]:
    """Read a trace file: jobs from the gds.* events, plus the caller events.

    Only gds.submit / gds.wait_begin / gds.wait_end and the epoch marks are
    kept as caller events. Keeping the other Python events would not change
    the replay: outside a wait the caller's time is the sum of consecutive
    gaps, which only depends on the first and last event of the stretch.
    """
    jobs: Dict[int, Job] = {}
    caller: List[CallerEvent] = []
    base_evs: List[Tuple[int, int, str, dict]] = []
    grads: Dict[int, dict] = {}
    prog = Progress("load trace", os.path.getsize(path), "MiB", 2**20)
    with open(path) as f:
        for line in f:
            prog.add(len(line))
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            ev = e["ev"]
            t = e["t_ns"]
            a = e.get("args") or {}
            if ev.startswith("gds."):
                jid = a.get("job")
                if jid is None or jid < 0:
                    continue
                job = jobs.get(jid)
                if job is None:
                    job = jobs[jid] = Job(jid)
                if ev == "gds.submit":
                    job.submit_t = t
                    job.op = a.get("op")
                elif ev == "gds.job_start":
                    job.start_t = t
                elif ev == "gds.ios":
                    job.ios_t = t
                elif ev == "gds.io_done":
                    job.batch(a["batch"]).ios.append(Io(a["io"], a["dev_off"], a["bytes"]))
                elif ev == "gds.tail_copy":
                    job.tail_t = t
                elif ev == "gds.job_end":
                    job.end_t = t
                if ev in CALLER_GDS:
                    caller.append((e["seq"], t, ev, jid))
            elif ev == "job":
                if a.get("what") in GRAD_JOBS or a.get("what") in GRAD_DEDUP_JOBS:
                    grads[a["job"]] = a
            elif ev.startswith(("file.", "copy.")):
                base_evs.append((e["seq"], t, ev, a))
            elif ev in EPOCH_MARKS:
                caller.append((e["seq"], t, ev, None))
            elif ev in ("begin", "end"):
                key = a.get("key") or ""
                if key.startswith(FTL_PARALLEL_PREFIXES):
                    caller.append((e["seq"], t, "ftl_begin" if ev == "begin" else "ftl_end", key))

            elif ev == "phase":
                caller.append((e["seq"], t, "phase", a.get("phase")))
            elif ev == "job":
                if a.get("what") in GRAD_JOBS or a.get("what") in GRAD_DEDUP_JOBS:
                    grads[a["job"]] = a
                if "job" in a and a.get("what"):
                    caller.append((e["seq"], t, "job_meta", (a["job"], a["what"])))


    if any(ev == "file.submit" for _, _, ev, _ in base_evs):
        load_base(sorted(base_evs, key=lambda x: x[0]), jobs, caller)
    caller.sort(key=lambda x: x[0])
    for jid, a in grads.items():
        if jid in jobs:
            jobs[jid].grad = a
    derive(jobs)
    prog.close()
    return jobs, caller


def file_requests(dev_off: int, nbytes: int) -> List[Io]:
    """The io_uring requests of one file read or write."""
    bulk = nbytes - nbytes % FILE_BLOCK
    reqs = [Io(k, dev_off + off, min(FILE_REQ_BYTES, bulk - off))
            for k, off in enumerate(range(0, bulk, FILE_REQ_BYTES))]
    if bulk < nbytes:
        reqs.append(Io(len(reqs), dev_off + bulk, FILE_BLOCK))
    return reqs


def load_base(evs: List[Tuple[int, int, str, dict]], jobs: Dict[int, Job],
              caller: List[CallerEvent]) -> None:
    """Base: jobs, copies and caller events from the file.* and copy.* events."""
    size: Dict[str, int] = {}
    for _, _, ev, a in evs:
        if ev == "file.submit":
            size[a["file"]] = max(size.get(a["file"], 0), a["offset"] + a["bytes"])
    addr: Dict[str, int] = {}               # file -> where it is on the flash
    free = 0
    copies: Dict[object, Copy] = {}         # in submission order
    loose: List[Copy] = []                  # done only when their stream is waited for
    waits: List[Tuple[CopyWait, int]] = []
    wait: Optional[CopyWait] = None

    for seq, t, ev, a in evs:
        if ev == "file.submit":
            f, off = a["file"], a["offset"]
            if f not in addr or (a["op"] == "write" and off == 0):   # new or replaced file
                addr[f] = free
                free += -(-size[f] // FILE_ALIGN) * FILE_ALIGN
            job = Job(a["io"], op=a["op"], submit_t=t, file=True, gpu_busy=bool(a.get("gpu_busy")))
            job.batch(0).ios = file_requests(addr[f] + off, a["bytes"])
            if f.startswith(BASE_GRAD_PREFIX):     # spilled gradient partition
                job.grad = {"what": f"file.{a['op']}.gradient", "file": f}
            jobs[job.id] = job
            caller.append((seq, t, ev, job.id))
        elif ev in ("file.submit_end", "file.wait_begin", "file.wait_end"):
            caller.append((seq, t, ev, a["io"]))
        elif ev == "copy.submit":
            c = Copy(a["copy"], a["queue"], bool(a["holds"]), a.get("stream"), t)
            copies[c.id] = c
            if not c.holds:
                loose.append(c)
            caller.append((seq, t, ev, c))
        elif ev == "copy.done":
            if a["copy"] in copies:
                copies[a["copy"]].done_t = t
        elif ev == "copy.time":
            if a["copy"] in copies:
                copies[a["copy"]].cost = float(a["ns"])
        elif ev == "copy.wait_begin":
            wait = CopyWait(t, a.get("stream"),
                            [copies[i] for i in a.get("copies", ()) if i in copies])
            caller.append((seq, t, ev, wait))
        elif ev == "copy.synced":
            c = copies.get(a["copy"])
            if wait is not None and c is not None:
                # A task that holds the pool thread is done; another one has
                # only been put on its stream.
                (wait.copies if c.holds else wait.queued).append(c)
        elif ev == "copy.wait_end" and wait is not None:
            if wait.stream is not None:
                mine = [c for c in loose if wait.stream in ("all", c.stream)]
                wait.copies += mine
                loose = [c for c in loose if c not in mine]
            waits.append((wait, t))
            caller.append((seq, t, ev, wait))
            wait = None

    # Durations without the time queued behind earlier copies
    queue_free: Dict[object, float] = {}
    for c in copies.values():
        c.start_t = max(float(c.submit_t), queue_free.get(c.queue, 0.0))
        if c.cost is not None:
            c.done_t = c.start_t + c.cost
        elif c.done_t is not None:
            c.cost = max(0.0, c.done_t - c.start_t)
        if c.holds and c.done_t is not None:
            queue_free[c.queue] = c.done_t
    for w, end_t in waits:
        copied = max([w.begin_t] + [c.done_t for c in w.copies if c.done_t is not None]
                     + [c.start_t for c in w.queued])
        w.rest = max(0.0, end_t - copied)


def derive(jobs: Dict[int, Job]) -> None:
    """Per-job worker overheads that do not involve cuFile."""
    for job in jobs.values():
        op = job.op or "read"
        for b in job.batches.values():
            for io in b.ios:
                io.op = op
        if job.submit_t is not None and job.start_t is not None:
            job.ready_delay = max(0, job.start_t - job.submit_t)   # thread spawn + GPU ready wait
        if op == "write" and job.ios_t is not None and job.start_t is not None:
            job.pre = max(0, job.ios_t - job.start_t)               # I/O list build + tail prep
        if job.tail_t is not None and job.end_t is not None:
            # read tail copy only: gds.tail_copy comes after cuFileBatchIODestroy
            job.post = max(0, job.end_t - job.tail_t)
        job.setup = 0.0


# ---------------------------------------------------------------------------
# Die model
# ---------------------------------------------------------------------------

def pages(io: Io, page: int) -> range:
    return range(io.dev_off // page, -(-(io.dev_off + io.bytes) // page))


def die(pg: int, p: Params) -> int:
    return (pg % p.nch) + p.nch * ((pg // p.nch) % p.nlun)   # channel first, then LUN


def split_to_mdts(ios: List[Io], mdts: int) -> List[Io]:
    if all(io.bytes <= mdts for io in ios):
        return ios
    out = []
    for io in ios:
        for off in range(0, io.bytes, mdts):
            out.append(Io(io.io, io.dev_off + off, min(mdts, io.bytes - off), io.op))
    return out


def all_ios(job: Job, p: Params) -> List[Io]:
    """All I/Os of the job in submission order."""
    ios: List[Io] = []
    for b in sorted(job.batches):
        ios += sorted(job.batches[b].ios, key=lambda io: io.io)   # io_done is completion order
    for io in ios:
        if not job.file and (io.dev_off < 0 or io.dev_off + io.bytes > p.capacity):
            raise ValueError(
                f"job {job.id}: I/O at dev_off={io.dev_off} ({io.bytes} B) is outside the "
                f"device ({p.capacity} B); check --page/--nch/--nlun/--pages-per-block/--blocks"
            )
    return split_to_mdts(ios, p.mdts)


# ---------------------------------------------------------------------------
# --ssd-dram: hot gradient rows added up in the SSD's DRAM
# ---------------------------------------------------------------------------

class HotRowError(RuntimeError):
    pass


def parse_size(text: str) -> int:
    """'512MB' / '1.5GB' / '2G' / '1' (GB) -> bytes, 1 GB = 2^30 like --cache-size."""
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(?:([KMGT])(?:I?B)?)?", text.strip().upper())
    if not m:
        raise ValueError(f"not a size: {text!r} (use e.g. 512MB or 1GB)")
    return int(float(m[1]) * 2 ** {"K": 10, "M": 20, "G": 30, "T": 40}[m[2] or "G"])


def load_partitions(path: str):
    """(partition sizes, bounds) from a partition cache.
    bounds[w][p]: rows of partition p that w needs, i.e. the partial gradients
    w writes for p (numpy array; None if there are none)."""
    import numpy as np
    import torch
    cache = None
    for kwargs in (dict(weights_only=False, mmap=True), dict(weights_only=False), {}):
        try:
            cache = torch.load(path, map_location="cpu", **kwargs)
            break
        except (TypeError, RuntimeError):     # old torch, or a file that cannot be mapped
            continue
    if cache is None:
        raise HotRowError(f"could not load the partition cache {path}")
    sizes = [int(s) for s in cache["partition_sizes"]]
    prog = Progress("partition cache", len(sizes), "partitions")
    bounds = []
    for w, row in enumerate(cache["boundaries"]):
        bounds.append([None if p == w or b is None or len(b) == 0 else np.asarray(b)
                       for p, b in enumerate(row)])
        prog.add()
    prog.close()
    return sizes, bounds


def choose_hot_rows(sizes: List[int], bounds, max_rows: int) -> dict:
    """The lowest cutoff whose rows (k >= cutoff) are at most max_rows, with
    hot[p][w] / cold[p][w] = rows of p in partition w's gradient (p == w: its
    own rows). cutoff None: not even the rows with the highest k fit."""
    import numpy as np
    P = len(sizes)
    k = [np.zeros(s, dtype=np.int64) for s in sizes]
    for w in range(P):
        for p in range(P):
            if bounds[w][p] is not None:
                k[p][bounds[w][p]] += 1
    hist = np.bincount(np.concatenate(k)).tolist()
    cutoff, rows, n = None, 0, 0
    for t in range(len(hist) - 1, 0, -1):
        n += hist[t]
        if n > max_rows:
            break
        cutoff, rows = t, n
    top = len(hist) - 1
    out = {"cutoff": cutoff, "rows": rows, "all_rows": sum(sizes), "max_k": top,
           "max_k_rows": hist[top] if top else 0,
           "copies": sum(t * hist[t] for t in range(cutoff, top + 1)) if cutoff else 0,
           "all_copies": sum(t * h for t, h in enumerate(hist))}
    hot = [[0] * P for _ in range(P)]
    cold = [[0] * P for _ in range(P)]
    for p in range(P):
        is_hot = k[p] >= cutoff if cutoff else np.zeros(sizes[p], dtype=bool)
        for w in range(P):
            if w == p:
                n, h = sizes[p], int(is_hot.sum())
            elif bounds[w][p] is None:
                continue
            else:
                n, h = len(bounds[w][p]), int(is_hot[bounds[w][p]].sum())
            hot[p][w], cold[p][w] = h, n - h
    out["hot"], out["cold"] = hot, cold
    return out


class TensorMap:
    """Where the bytes of a gradient tensor are on the device, from its write
    job (its I/Os are in tensor order)."""

    def __init__(self, job: Job):
        self.start: List[int] = []           # tensor offset of each run
        self.dev: List[int] = []
        self.size = 0
        for b in sorted(job.batches):
            for io in sorted(job.batches[b].ios, key=lambda io: io.io):
                if not self.dev or self.dev[-1] + self.size - self.start[-1] != io.dev_off:
                    self.start.append(self.size)
                    self.dev.append(io.dev_off)
                self.size += io.bytes

    def ios(self, lo: int, hi: int, op: str, out: List[Io]) -> None:
        """Append the I/Os for tensor bytes [lo, hi), at most 128 KiB each."""
        i = bisect_right(self.start, lo) - 1
        while lo < hi:
            run_end = self.start[i + 1] if i + 1 < len(self.start) else self.size
            end = min(hi, run_end)
            while lo < end:
                n = min(HOST_IO_BYTES, end - lo)
                out.append(Io(len(out), self.dev[i] + lo - self.start[i], n, op))
                lo += n
            i += 1


def cache_hot_rows(jobs: Dict[int, Job], sizes: List[int], bounds, dram_bytes: int,
                   page: int) -> Tuple[Dict[int, Job], dict]:
    """The same jobs with the hot gradient rows in SSD DRAM: gradient jobs get
    the I/Os of the remaining rows plus their DRAM traffic. The input jobs are
    not changed. Also returns what was cached."""
    P = len(sizes)
    grad = sorted((j for j in jobs.values() if j.grad and j.submit_t is not None),
                  key=lambda j: (j.submit_t, j.id))
    if any(j.grad["what"] in GRAD_DEDUP_JOBS for j in grad):
        raise HotRowError("--ssd-dram is for duplicated gradients; this trace used --grad_dedup")
    writes = [j for j in grad if j.grad["what"] == "write.gradient"]
    if not writes:
        raise HotRowError("no gradient writes in this trace")

    mismatch = HotRowError("the partition cache does not match the trace (different graph, "
                           "number of partitions or partitioning?)")

    def writer(file: str) -> int:
        w = int(file.rsplit("_from", 1)[1])
        if w >= P:
            raise mismatch
        return w

    # Row size: tensor bytes / rows, the same for every gradient tensor
    row_bytes = 0
    for j in writes:
        w = writer(j.grad["file"])
        n = sizes[w] + sum(len(b) for b in bounds[w] if b is not None)
        rb, rem = divmod(j.grad["bytes"], n)
        if rem or (row_bytes and rb != row_bytes):
            raise mismatch
        row_bytes = rb

    layers = len({j.grad["file"].rsplit("_from", 1)[0] for j in writes})
    sets = min(2, layers)
    info = choose_hot_rows(sizes, bounds, dram_bytes // (row_bytes * sets))
    info.update(dram_bytes=dram_bytes, row_bytes=row_bytes, grad_layers=layers, layer_sets=sets,
                used_bytes=info["rows"] * row_bytes * sets)
    hot, cold = info.pop("hot"), info.pop("cold")
    if info["cutoff"] is None:
        raise HotRowError(
            f"--ssd-dram is too small: the {info['max_k_rows']} rows with the highest k "
            f"({info['max_k']}) need {info['max_k_rows'] * row_bytes * sets} bytes")

    # Packed tensor of w: [own rows | rows of p0 | rows of p1 | ...], cold only
    first = [[0] * P for _ in range(P)]      # first[w][p]: first row of p's block
    total = [0] * P
    for w in range(P):
        at = cold[w][w]
        for p in range(P):
            if p != w:
                first[w][p] = at
                at += cold[p][w]
        total[w] = at

    new = dict(jobs)
    maps: Dict[str, TensorMap] = {}
    moved = {"write": [0, 0], "read": [0, 0]}     # gradient bytes on the flash: before, after
    dram = {"add": 0, "read": 0}                  # rows
    for j in grad:
        a, ios, dram_io = j.grad, [], 0
        if a["what"] == "write.gradient":
            w = writer(a["file"])
            m = maps[a["file"]] = TensorMap(j)
            if m.size != -(-a["bytes"] // page) * page:
                raise HotRowError(f"job {j.id}: its I/Os cover {m.size} bytes of a "
                                  f"{a['bytes']} byte gradient; is --page right?")
            m.ios(0, -(-total[w] * row_bytes // page) * page, "write", ios)
            n = sum(hot[p][w] for p in range(P))
            dram["add"] += n
            dram_io = 2 * n * row_bytes            # read the sum, write it back
        else:
            p = a["pid"]
            own = a["what"] == "gradient.own"
            files = [a["file"]] if own else a["files"]
            n = 0
            for f in files:
                w = writer(f)
                if f not in maps or p >= P or (w == p) != own:
                    raise mismatch
                n += hot[p][w] + cold[p][w]
                lo = first[w][p] * row_bytes       # own block: 0
                maps[f].ios(lo, lo + cold[p][w] * row_bytes, "read", ios)
            if n != a["rows"]:
                raise mismatch
            if own:                                # the finished sums of all hot rows of p
                dram["read"] += hot[p][p]
                dram_io = hot[p][p] * row_bytes
        op = "write" if a["what"] == "write.gradient" else "read"
        moved[op][0] += sum(io.bytes for b in j.batches.values() for io in b.ios)
        moved[op][1] += sum(io.bytes for io in ios)
        new[j.id] = replace(j, batches={0: Batch(ios)}, dram_bytes=dram_io)
    info["flash_bytes"] = moved
    info["dram_rows"] = dram
    return new, info


@dataclass
class LunStats:
    """LUN use of one op (read or write), added up over the replayed commands.
    A command is one I/O after the MDTS split; one die = one LUN."""
    ops: List[int]              # page ops per LUN
    cmds: int = 0
    pages: int = 0
    luns: int = 0               # different LUNs per command
    ideal_luns: int = 0         # min(pages, all LUNs) per command
    depth: int = 0              # pages on the command's most loaded LUN
    ideal_depth: int = 0        # ceil(pages / all LUNs) per command
    above_ideal: int = 0        # commands with depth > ideal
    # Command latency (reaches the SSD -> last page done) =
    #   service (one page) + self_ns (own pages queued on one LUN)
    #   + other_ns (LUN busy with other commands)
    service_ns: float = 0.0
    self_ns: float = 0.0
    other_ns: float = 0.0
    busy_ns: float = 0.0        # LUN busy time, summed over LUNs
    active_ns: float = 0.0      # time with at least one command in flight
    busy_until: float = 0.0     # last completion so far

    def summary(self, p: Params, elapsed_ns: float) -> dict:
        n = self.cmds
        latency = self.service_ns + self.self_ns + self.other_ns
        return {
            "pages_per_lun": self.ops,
            "cmds": n,
            "pages": self.pages,
            "pages_per_cmd": self.pages / n,
            "luns_per_cmd": self.luns / n,
            "fanout_eff": self.luns / self.ideal_luns,
            "worst_lun_depth": self.depth / n,
            "ideal_depth": self.ideal_depth / n,
            "above_ideal_frac": self.above_ideal / n,
            "service_ns": self.service_ns / n,
            "self_conflict_ns": self.self_ns / n,
            "other_io_ns": self.other_ns / n,
            "luns_busy_while_active": self.busy_ns / self.active_ns if self.active_ns else 0.0,
            "utilization": self.busy_ns / (p.ndies * elapsed_ns) if elapsed_ns else 0.0,
            "in_flight": latency / elapsed_ns if elapsed_ns else 0.0,   # Little's law
        }


class DieModel:
    def __init__(self, p: Params):
        self.p = p
        self.next_avail = [0.0] * p.ndies   # die timelines, global for the whole replay
        # PCIe is full duplex: reads and writes have independent link timelines.
        # Each timeline is shared by all I/Os in that direction.
        self.link_free = {"read": 0.0, "write": 0.0}
        self.link_busy = {"read": 0.0, "write": 0.0}
        self.stats: Dict[str, LunStats] = {}   # op -> LUN use

    def run(self, ios: List[Io], t: float, q: int, c_sub: float,
            ready: Optional[List[float]] = None,
            done: Optional[List[float]] = None,
            inflight: Optional[List[float]] = None) -> float:
        """Run ios submitted from t; returns the last completion.
        ready[k]: I/O k cannot start before it (bounce writes: copy done).
        done: filled with each I/O's completion time.
        inflight: completion times in the NVMe queue, kept by the caller when
        calls overlap (base). Entries already completed do not delay anything."""
        p = self.p
        nxt = self.next_avail
        if inflight is None:
            inflight = []
        end = t
        if not ios:
            return end
        st = self.stats.get(ios[0].op)      # a job's I/Os all have the same op
        if st is None:
            st = self.stats[ios[0].op] = LunStats([0] * p.ndies)
        nd = p.ndies
        for k, io in enumerate(ios):        # submission order
            arrive = t + (k // p.sub_batch + 1) * c_sub if c_sub else t
            if ready is not None and ready[k] > arrive:
                arrive = ready[k]
            if len(inflight) >= q:
                arrive = max(arrive, heapq.heappop(inflight))   # queue full: wait for a slot
            lat = p.lat(io.op)
            # Writes cross the SSD link before flash programming; reads cross
            # it after the last requested page has been read.
            flash_arrive = arrive
            if p.link_gbps > 0 and io.op == "write":
                link_start = max(arrive, self.link_free["write"])
                link_end = link_start + io.bytes / p.link_gbps
                self.link_free["write"] = link_end
                self.link_busy["write"] += io.bytes / p.link_gbps
                flash_arrive = link_end

            flash_end = flash_arrive
            dies = [die(pg, p) for pg in pages(io, p.page)]
            for d in dies:
                s = nxt[d] if nxt[d] > flash_arrive else flash_arrive
                s += lat
                nxt[d] = s
                st.ops[d] += 1
                if s > flash_end:
                    flash_end = s

            io_end = flash_end
            if p.link_gbps > 0 and io.op == "read":
                link_start = max(flash_end, self.link_free["read"])
                link_end = link_start + io.bytes / p.link_gbps
                self.link_free["read"] = link_end
                self.link_busy["read"] += io.bytes / p.link_gbps
                io_end = link_end
            heapq.heappush(inflight, io_end)
            if done is not None:
                done.append(io_end)

            # LUN use of this command
            n = len(dies)
            luns = n if n == 1 else len(set(dies))
            depth = 1 if luns == n else max(dies.count(d) for d in set(dies))
            ideal = -(-n // nd)
            st.cmds += 1
            st.pages += n
            st.luns += luns
            st.ideal_luns += min(n, nd)
            st.depth += depth
            st.ideal_depth += ideal
            st.above_ideal += depth > ideal
            st.service_ns += lat
            st.self_ns += (depth - 1) * lat
            st.other_ns += flash_end - flash_arrive - depth * lat
            st.busy_ns += n * lat
            # Commands arrive in order, so busy_until is how far the op has
            # kept the SSD busy so far.
            if flash_end > st.busy_until:
                st.active_ns += flash_end - max(flash_arrive, st.busy_until)
                st.busy_until = flash_end
            if io_end > end:
                end = io_end
        return end


def is_base(jobs: Dict[int, Job]) -> bool:
    return any(j.file for j in jobs.values())


def io_groups(ios: List[Io]) -> List[List[int]]:
    """Positions of the MDTS pieces of each original I/O (pieces are adjacent)."""
    groups: List[List[int]] = []
    last = None
    for k, io in enumerate(ios):
        if io.io != last:
            groups.append([])
            last = io.io
        groups[-1].append(k)
    return groups


def window_groups(ios: List[Io], window_bytes: int = NVME_WINDOW) -> List[List[int]]:
    """Group adjacent MDTS pieces into contiguous staging windows up to window_bytes,
    matching gather_partitions_nvme_async's 64 MiB NVME_WINDOW coalescing."""
    groups: List[List[int]] = []
    cur: List[int] = []
    used = 0
    for k, io in enumerate(ios):
        if cur and used + io.bytes > window_bytes:
            groups.append(cur)
            cur = []
            used = 0
        cur.append(k)
        used += io.bytes
    if cur:
        groups.append(cur)
    return groups



# ---------------------------------------------------------------------------
# Simulator + replay (pass 2)
# ---------------------------------------------------------------------------

class OrphanWait(RuntimeError):
    pass


class Simulator:
    def __init__(self, jobs: Dict[int, Job], p: Params):
        self.jobs = jobs
        self.p = p
        self.dies = DieModel(p)
        self.lock_free_at = 0.0
        self.pending: List[Tuple[float, int]] = []   # (enq, job id)
        # bounce: one copy engine per direction, shared by all jobs
        self.h2d_free = self.d2h_free = 0.0
        self.h2d_busy = self.d2h_busy = 0.0
        self.dram_busy = 0.0
        self.prog: Optional[Progress] = None    # counts I/Os of jobs run

    def submit(self, job: Job, t: float) -> None:
        job.ready = t + job.ready_delay      # wait for the GPU (reads: dst free, writes: src done)
        job.enq = job.ready + job.pre        # starts asking for the SSD lock
        job.submitted = True
        heapq.heappush(self.pending, (job.enq, job.id))

    def run_next(self) -> None:
        enq, jid = heapq.heappop(self.pending)
        job = self.jobs[jid]
        start = max(enq, self.lock_free_at)
        p = self.p
        ios = all_ios(job, p)
        if not p.bounce_mode:
            t = self.dies.run(ios, start + job.setup, p.q, p.c_sub_ns)
            if job.dram_bytes and p.ssd_dram_gbps:
                # Next to the flash I/Os. Only one job uses the SSD at a time.
                cost = job.dram_bytes / p.ssd_dram_gbps
                self.dram_busy += cost
                t = max(t, start + job.setup + cost)
            data = t
        elif job.op == "write":
            # worst : D2H copy per IO, best : 1 coalesced D2H copy per 64mb buffer
            groups = io_groups(ios) if p.bounce_mode == "worst" else window_groups(ios)
            ready = [0.0] * len(ios)
            for g in groups:
                cost = p.copy_cost(sum(ios[k].bytes for k in g))
                s = max(enq, self.d2h_free)
                self.d2h_free = s + cost
                self.d2h_busy += cost
                for k in g:
                    ready[k] = self.d2h_free
            t = self.dies.run(ios, start + job.setup, p.q, p.c_sub_ns, ready=ready)
            data = t
        else:
            # worst : D2H copy per IO, best : 1 coalesced D2H copy per 64mb buffer
            done: List[float] = []
            t = self.dies.run(ios, start + job.setup, p.q, p.c_sub_ns, done=done)
            data = t
            groups = io_groups(ios) if p.bounce_mode == "worst" else window_groups(ios)
            per_chunk = sorted((max(done[k] for k in g), sum(ios[k].bytes for k in g)) for g in groups)

            if p.bounce_mode == "worst":
                per_chunk.sort()

            for c, nbytes in per_chunk:
                cost = p.copy_cost(nbytes)
                s = max(c, self.h2d_free)
                self.h2d_free = s + cost
                self.h2d_busy += cost
                data = max(data, self.h2d_free)

        self.lock_free_at = t                # the SSD is free once the flash is done
        job.end = data + job.post
        job.complete = True
        if self.prog is not None:
            self.prog.add(sum(len(b.ios) for b in job.batches.values()))

    def advance(self, time: float) -> None:
        while self.pending and max(self.pending[0][0], self.lock_free_at) < time:
            self.run_next()

    def finish(self, job: Job) -> float:
        while not job.complete:
            if not self.pending:
                raise RuntimeError(f"job {job.id} never completes: nothing pending")
            self.run_next()
        return job.end


class FileSimulator(Simulator):
    """Base: file reads/writes through one io_uring, no lock between them, and
    the DRAM <-> GPU copies running behind the caller."""

    def __init__(self, jobs: Dict[int, Job], p: Params):
        super().__init__(jobs, p)
        self.ring: List[float] = []         # completion times of the requests
        self.nvme: List[float] = []         # ... of the NVMe commands
        self.queue_free: Dict[object, float] = {}

    def submit_file(self, job: Job, t: float) -> float:
        """Submit the job's requests from t. Returns when the submit call
        returns: once the last request has a free slot in the ring."""
        job.enq = job.end = t
        for req in job.batch(0).ios:
            if len(self.ring) >= FILE_DEPTH:
                t = max(t, heapq.heappop(self.ring))
            end = self.dies.run(split_to_mdts([req], self.p.mdts), t, self.p.q, 0.0,
                                inflight=self.nvme)
            heapq.heappush(self.ring, end)
            job.end = max(job.end, end)
        job.submitted = job.complete = True
        self.lock_free_at = max(self.lock_free_at, job.end)
        if self.prog is not None:
            self.prog.add(len(job.batch(0).ios))
        return t

    def submit_copy(self, c: Copy, t: float) -> None:
        c.start = max(t, self.queue_free.get(c.queue, 0.0))
        c.end = c.start + (c.cost or 0.0)
        c.submitted = True
        if c.holds:
            self.queue_free[c.queue] = c.end

    def copies_done(self, w: CopyWait) -> float:
        """When the copies of the wait are done. Copies of unknown duration are
        left out: their measured wait is still in w.rest."""
        return max([c.end for c in w.copies if c.submitted and c.cost is not None]
                   + [c.start for c in w.queued if c.submitted], default=0.0)


def replay(jobs: Dict[int, Job], caller: List[CallerEvent], p: Params,
           allow_orphans: bool = False, label: str = "replay") -> dict:
    for j in jobs.values():                     # replay state, so replay() can run again
        j.submitted = j.complete = False
        j.ready = j.enq = j.end = 0.0
    base = is_base(jobs)
    sim = FileSimulator(jobs, p) if base else Simulator(jobs, p)
    sim.prog = Progress(label, sum(len(b.ios) for j in jobs.values() if j.submit_t is not None
                                   for b in j.batches.values()), "I/Os")
    time = 0.0
    exposed = 0.0
    exposed_op: Dict[str, float] = {}
    copy_wait = 0.0             # base: blocked on DRAM <-> GPU copies
    hidden_max = 0.0            # base: SSD time saved while kernels were running
    block_t, block_stall = 0, 0.0   # base: the SSD call the caller is in
    in_wait = False
    ftl_depth = 0
    ftl_saved_ns = 0.0
    phase = "other"
    phase_ns: Dict[str, float] = {}
    phase_sub: Dict[str, Dict[str, float]] = {}
    in_ftl = 0

    def add_phase(ph: str, bucket: str, amount: float) -> None:
        if amount <= 0:
            return
        phase_ns[ph] = phase_ns.get(ph, 0.0) + amount
        d = phase_sub.setdefault(ph, {})
        d[bucket] = d.get(bucket, 0.0) + amount

    prev_t: Optional[int] = None
    n_waits = n_orphans = n_overlap = 0
    replay_epoch: Optional[float] = None

    for _seq, t, ev, jid in caller:
        if not in_wait and prev_t is not None:
            dt = t - prev_t
            if ftl_depth > 0 and p.ftl_threads > 1:
                scaled = dt / p.ftl_threads
                ftl_saved_ns += dt - scaled
                dt = scaled
            time += dt                          # caller not blocked: compute / CPU, as measured
            add_phase(phase, "ftl" if in_ftl > 0 else "compute", dt)
        prev_t = t                              # at wait_end this drops the measured wait

        if ev == "phase":
            phase = jid or "other"
        elif ev == "job_meta":
            j_idx, j_what = jid
            if j_idx in jobs:
                jobs[j_idx].what = j_what

        elif ev == "ftl_begin":
            ftl_depth += 1
            in_ftl += 1
        elif ev == "ftl_end":
            ftl_depth = max(0, ftl_depth - 1)
            in_ftl = max(0, in_ftl - 1)
            

        if ev == "gds.submit":
            sim.advance(time)
            sim.submit(jobs[jid], time)

        elif ev == "gds.wait_begin":
            if in_wait:
                n_overlap += 1
            n_waits += 1
            in_wait = True
            job = jobs[jid]
            op = job.op or "other"
            exposed_op.setdefault(op, 0.0)
            if not job.submitted:
                if not allow_orphans:
                    raise OrphanWait(
                        f"wait on job {jid}, which was not submitted in this trace "
                        "(submitted in an earlier epoch?). Use an epoch-1 trace or "
                        "--allow-orphan-waits."
                    )
                n_orphans += 1                  # counted as already complete: no stall
            else:
                end = sim.finish(job)
                stall = max(0.0, end - time)
                exposed += stall
                exposed_op[op] += stall
                time = max(time, end)

                if op == "write":
                    bucket = "write"
                elif "gradient" in job.what or (job.grad is not None):
                    bucket = "read_grad"
                else:
                    bucket = "read_feat"
                add_phase(phase, bucket, stall)

        elif ev == "gds.wait_end":
            in_wait = False

        elif ev in ("file.submit", "file.wait_begin"):
            if in_wait:
                n_overlap += 1
            in_wait = True
            if ev == "file.submit":
                op = jobs[jid].op
                until = sim.submit_file(jobs[jid], time)
            else:
                n_waits += 1
                waited = [jobs[jid]] if jid >= 0 else [j for j in jobs.values() if j.submitted]
                op = waited[0].op if jid >= 0 else "other"
                until = max((j.end for j in waited), default=time)
            block_t, block_stall = t, max(0.0, until - time)
            exposed += block_stall
            exposed_op[op] = exposed_op.get(op, 0.0) + block_stall
            time += block_stall

        elif ev in ("file.submit_end", "file.wait_end"):
            in_wait = False
            if jid >= 0 and jobs[jid].gpu_busy:
                hidden_max += max(0.0, (t - block_t) - block_stall)

        elif ev == "copy.submit":
            sim.submit_copy(jid, time)

        elif ev == "copy.wait_begin":
            if in_wait:
                n_overlap += 1
            in_wait = True
            stall = max(0.0, sim.copies_done(jid) - time)
            copy_wait += stall
            time += stall

        elif ev == "copy.wait_end":
            in_wait = False
            time += jid.rest                    # not the copies: kernels, as measured

        elif ev == "epoch.end":
            replay_epoch = time

    if replay_epoch is None:
        replay_epoch = time
    while sim.pending:                          # jobs never waited on (job time only)
        sim.run_next()
    sim.prog.close()
    done_jobs = [j for j in jobs.values() if j.complete]
    elapsed = max(replay_epoch, sim.lock_free_at)   # incl. jobs that end after the epoch

    n_ios = sum(len(b.ios) for j in jobs.values() for b in j.batches.values())
    n_bytes = sum(io.bytes for j in jobs.values() for b in j.batches.values() for io in b.ios)
    return {
        "io_mode": "base" if base else "ours",
        "jobs": len(jobs),
        "reads": sum(1 for j in jobs.values() if j.op == "read"),
        "writes": sum(1 for j in jobs.values() if j.op == "write"),
        "ios": n_ios,
        "bytes": n_bytes,
        "waits": n_waits,
        "orphan_waits": n_orphans,
        "overlapping_waits": n_overlap,
        "ssd_wait_ns": exposed,
        "ssd_wait_by_op": exposed_op,
        "copy_wait_ns": copy_wait,              # base: DRAM <-> GPU copies the SSD did not hide
        "kernels_hidden_max_ns": hidden_max,    # base: at most this much is missing
        "compute_ns": replay_epoch - exposed - copy_wait,   # caller time outside waits, from the trace
        "epoch_ns": replay_epoch,
        # per job: ready to go (enq) -> data in place, mean
        "job_ns_mean": (sum(j.end - j.enq for j in done_jobs) / len(done_jobs)) if done_jobs else 0.0,
        "copy_busy_ns": {"h2d": sim.h2d_busy, "d2h": sim.d2h_busy},
        "ssd_dram_busy_ns": sim.dram_busy,
        "link_busy_ns": dict(sim.dies.link_busy),
        "lun": {op: st.summary(p, elapsed) for op, st in sim.dies.stats.items()},
    }


# ---------------------------------------------------------------------------
# Die balance: where the die-model time comes from
# ---------------------------------------------------------------------------

def die_balance(jobs: Dict[int, Job], p: Params) -> dict:
    """Per job, all its I/Os at once on idle dies, summed over jobs.

    page_ops       page reads/programs charged (an I/O that touches a page
                   costs one op, even if another I/O of the job touched it too)
    distinct_pages different pages per job
    busiest_die_ns LAT x ops on the job's busiest die  (what all-at-once costs)
    spread_ns      LAT x ceil(page_ops / dies)         (perfectly spread ops)
    distinct_spread_ns LAT x ceil(distinct_pages / dies) (spread, each page once)
    """
    out = {}
    nd = p.ndies
    prog = Progress("die balance", 2 * len(jobs), "jobs")
    for op in ("read", "write"):
        n_jobs = ops_total = distinct_total = 0
        busiest = spread = dspread = 0.0
        lat = p.lat(op)
        for job in jobs.values():
            prog.add()
            if (job.op or "read") != op or not job.batches:
                continue
            load = [0] * nd
            seen = set()
            n_ops = 0
            for io in all_ios(job, p):
                for pg in pages(io, p.page):
                    load[die(pg, p)] += 1
                    seen.add(pg)
                    n_ops += 1
            if not n_ops:
                continue
            n_jobs += 1
            ops_total += n_ops
            distinct_total += len(seen)
            busiest += lat * max(load)
            spread += lat * -(-n_ops // nd)
            dspread += lat * -(-len(seen) // nd)
        out[op] = {"jobs": n_jobs, "page_ops": ops_total, "distinct_pages": distinct_total,
                   "busiest_die_ns": busiest, "spread_ns": spread, "distinct_spread_ns": dspread}
    prog.close()
    return out


# ---------------------------------------------------------------------------
# Gradient I/O: commands and flash pages of the gradient jobs
# ---------------------------------------------------------------------------

def grad_io(jobs: Dict[int, Job], p: Params) -> dict:
    """What the die model charges for the gradient jobs, per kind (the "what"
    of their "job" event) and in total, plus the same totals over all jobs.

    commands          I/Os after the MDTS split (one NVMe command each)
    pages_read        page reads: an I/O costs one per page it touches, even
                      if another I/O touched that page too (like the die model)
    pages_programmed  page programs, counted the same way
    """
    def zero() -> dict:
        return {"jobs": 0, "commands": 0, "pages_read": 0, "pages_programmed": 0}

    kinds: Dict[str, dict] = {}
    total, every = zero(), zero()
    prog = Progress("gradient I/O", len(jobs), "jobs")
    for job in jobs.values():
        prog.add()
        if not job.batches:
            continue
        ios = all_ios(job, p)
        n_pages = sum(len(pages(io, p.page)) for io in ios)
        key = "pages_programmed" if (job.op or "read") == "write" else "pages_read"
        into = [every]
        if job.grad:
            into += [total, kinds.setdefault(job.grad["what"], zero())]
        for d in into:
            d["jobs"] += 1
            d["commands"] += len(ios)
            d[key] += n_pages
    prog.close()
    return {"by_kind": kinds, "total": total, "all": every}


# ---------------------------------------------------------------------------
# --compute: what the caller does outside the SSD waits
# ---------------------------------------------------------------------------

WAIT_BEGIN = ("gds.wait_begin", "file.submit", "file.wait_begin", "copy.wait_begin")
WAIT_END = ("gds.wait_end", "file.submit_end", "file.wait_end", "copy.wait_end")


def compute_breakdown(path: str, caller: Optional[List[CallerEvent]] = None) -> dict:
    """Caller time outside gds waits, by phase and by innermost breakdown timer.

    Each stretch between two caller events goes to the innermost timer open
    on the thread of the event that ends it (else on the thread of the event
    before), and to the current phase. Exclusive times: they add up to the
    "compute" row of the replay. Base: caller (from load_trace) gives the part
    of each copy wait that was not spent on the copies, which counts here too.

    Also: calls per timer, the longest single stretches (one-off stalls such
    as a trace flush, which the recording thread does inline), and the rows
    the host FTL translated, from the "job" events of gathers and gradient
    row writes.
    """
    rest = {seq: w.rest for seq, _, ev, w in caller or () if ev == "copy.wait_end"}
    evs = []
    prog = Progress("compute: read trace", os.path.getsize(path), "MiB", 2**20)
    with open(path) as f:
        for line in f:
            prog.add(len(line))
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            ev = e["ev"]
            if (ev.startswith(("gds.", "file.", "copy."))
                    and ev not in WAIT_BEGIN and ev not in WAIT_END):
                continue                     # worker events, and submit (no timer change)
            a = e.get("args") or {}
            evs.append((e["seq"], e["t_ns"], e["tid"], ev, a))
    evs.sort()
    prog.close()
    prog = Progress("compute: walk events", len(evs), "events")

    stacks: Dict[int, List[str]] = {}
    by_key: Dict[str, float] = {}
    by_phase: Dict[str, float] = {}
    phase = "(before first phase)"
    in_wait = False
    prev_t: Optional[int] = None
    prev_tid: Optional[int] = None
    total = 0.0
    calls: Dict[str, int] = {}
    top: List[Tuple[int, int, str, str]] = []   # min-heap (dt, seq, timer, phase)
    rows = 0
    for seq, t, tid, ev, a in evs:
        prog.add()
        dt = 0 if prev_t is None else rest.get(seq, 0) if in_wait else t - prev_t
        if dt > 0:
            st = stacks.get(tid) or stacks.get(prev_tid) or []
            key = st[-1] if st else "(no timer)"
            by_key[key] = by_key.get(key, 0.0) + dt
            by_phase[phase] = by_phase.get(phase, 0.0) + dt
            total += dt
            item = (dt, seq, key, phase)
            if len(top) < 5:
                heapq.heappush(top, item)
            elif item > top[0]:
                heapq.heapreplace(top, item)
        prev_t, prev_tid = t, tid
        if ev == "begin":
            k = a.get("key")
            stacks.setdefault(tid, []).append(k)
            calls[k] = calls.get(k, 0) + 1
        elif ev == "end":
            k = a.get("key")
            st = stacks.get(tid, [])
            if k in st:
                del st[len(st) - 1 - st[::-1].index(k)]
        elif ev == "phase":
            phase = a.get("phase")
        elif ev == "job":
            if a.get("what") == "gather":
                rows += int(a.get("target_rows", 0)) + int(a.get("boundary_rows", 0))
            elif a.get("what") == "write.gradient.rows":
                rows += int(a.get("rows", 0))
        elif ev in WAIT_BEGIN:
            in_wait = True
        elif ev in WAIT_END:
            in_wait = False
        elif ev == "epoch.end":
            break
    prog.close()
    return {
        "total_ns": total, "by_phase": by_phase, "by_timer": by_key, "calls": calls,
        "longest": [{"ns": d, "seq": q, "timer": k, "phase": ph}
                    for d, q, k, ph in sorted(top, reverse=True)],
        "rows_translated": rows,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def fmt_t(ns: Optional[float]) -> str:
    if ns is None:
        return "-"
    if ns < 0:
        return "-" + fmt_t(-ns)
    if ns >= 1e9:
        return f"{ns / 1e9:.3f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.3f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.2f} us"
    return f"{ns:.0f} ns"


def print_lun(op: str, s: dict, p: Params) -> None:
    """LUN use of one op, in the format of FEMU's read statistics."""
    name, doing = ("Read", "reading") if op == "read" else ("Write", "writing")
    w = len(name) + 14                       # "Read balance (LUN)"

    def line(label: str, text: str) -> None:
        print(f"{label:<{w}} : {text}")

    def where(d: int) -> str:                # die index -> channel / LUN, see die()
        return f"ch{d % p.nch}/lun{d // p.nch}"

    ops = s["pages_per_lun"]
    lo, hi = min(ops), max(ops)
    mean = sum(ops) / len(ops)
    line(f"{name} balance (LUN)",
         f"min {lo} ({where(ops.index(lo))}), max {hi} ({where(ops.index(hi))}), "
         f"mean {mean:.1f}, max/mean {hi / mean:.2f}")
    line(f"{name}s per channel",
         " ".join(str(sum(ops[ch::p.nch])) for ch in range(p.nch)))
    line(f"{name} parallelism",
         f"{s['pages_per_cmd']:.2f} pages/cmd on {s['luns_per_cmd']:.2f} LUNs/cmd "
         f"(fan-out eff {s['fanout_eff']:.1%})")
    line("  worst-LUN depth",
         f"{s['worst_lun_depth']:.2f} pages/cmd (ideal {s['ideal_depth']:.2f}), "
         f"{s['above_ideal_frac']:.1%} of cmds above ideal")
    parts = (s["service_ns"], s["self_conflict_ns"], s["other_io_ns"])
    total = sum(parts) or 1.0
    line("  latency split",
         "service {:.2f} + self-conflict {:.2f} + other I/O {:.2f} us avg ".format(
             *(x / 1e3 for x in parts))
         + "({:.1f}/{:.1f}/{:.1f}%)".format(*(100 * x / total for x in parts)))
    line("  LUN concurrency",
         f"{s['luns_busy_while_active']:.2f} of {p.ndies} LUNs busy on avg while {doing} "
         f"(utilization {s['utilization']:.1%})")
    line("  host in flight",
         f"{s['in_flight']:.2f} {name.lower()}s on avg (Little's law)")


def print_grad_io(g: dict, title: str) -> None:
    cols = ("jobs", "commands", "pages_read", "pages_programmed")
    print(f"\ngradient I/O ({title})")
    print(f"  {'':22}{'jobs':>10}{'commands':>16}{'pages read':>16}{'pages programmed':>18}")

    def row(label: str, d: dict) -> None:
        print(f"  {label:22}{d['jobs']:>10,}{d['commands']:>16,}"
              f"{d['pages_read']:>16,}{d['pages_programmed']:>18,}")

    known = [k for k in GRAD_JOBS + GRAD_DEDUP_JOBS + BASE_GRAD_JOBS if k in g["by_kind"]]
    for k in known + sorted(set(g["by_kind"]) - set(known)):
        row(k, g["by_kind"][k])
    row("total", g["total"])
    share = [f"{g['total'][c] / g['all'][c]:.1%}" if g["all"][c] else "-" for c in cols]
    print(f"  {'share of all jobs':22}{share[0]:>10}{share[1]:>16}{share[2]:>16}{share[3]:>18}")


def print_hot_rows(h: dict, p: Params) -> None:
    def size(n: float) -> str:
        return f"{n / 2**30:.2f} GiB" if n >= 2**30 else f"{n / 2**20:.1f} MiB"

    print(f"dram    {size(h['dram_bytes'])} in the SSD -> gradient rows with k >= {h['cutoff']}: "
          f"{h['rows']:,} of {h['all_rows']:,} rows ({h['rows'] / h['all_rows']:.1%}), "
          f"{h['copies'] / max(1, h['all_copies']):.1%} of the copies")
    print(f"        {size(h['used_bytes'])} used = {h['rows']:,} rows x {h['row_bytes']} B x "
          f"{h['layer_sets']} layer(s) at once; DRAM bandwidth "
          + (f"{p.ssd_dram_gbps:g} GB/s" if p.ssd_dram_gbps else "not modeled"))
    for op, name in (("write", "written"), ("read", "read")):
        before, after = h["flash_bytes"][op]
        print(f"        gradients {name + ' (flash)':16} {size(before):>11} -> {size(after):>11} "
              f"({after / before - 1 if before else 0:+.0%})")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path")
    ap.add_argument("--q", type=int, default=1023)
    ap.add_argument("--mdts", type=int, default=128 * 1024)
    ap.add_argument("--c-sub-ns", type=float, default=0.0)
    ap.add_argument("--sub-batch", type=int, default=128)
    ap.add_argument("--read-lat-ns", type=float, default=40_000.0)
    ap.add_argument("--write-lat-ns", type=float, default=200_000.0)
    ap.add_argument("--link-gbps", type=float, default=7.88,
                    help="SSD link bandwidth per direction in GB/s; 0 disables the cap")
    ap.add_argument("--page", type=int, default=16384)
    ap.add_argument("--nch", type=int, default=8)
    ap.add_argument("--nlun", type=int, default=8)
    ap.add_argument("--pages-per-block", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=1024)
    ap.add_argument("--allow-orphan-waits", action="store_true")
    ap.add_argument("--bounce", action="store_true")
    ap.add_argument("--bounce-worst", action="store_true",
                    help="also replay worst-case non-GDS (one bounce copy per I/O)")
    ap.add_argument("--bounce-best", action="store_true",
                    help="also replay best-case non-GDS (one coalesced copy per 64 MiB window)")

    ap.add_argument("--copy-gbps", type=float, default=25.0)
    ap.add_argument("--copy-ns", type=float, default=3000.0)
    ap.add_argument("--ssd-dram", type=str, default=None, metavar="SIZE")
    ap.add_argument("--partition-cache", type=str, default=None, metavar="PT")
    ap.add_argument("--ssd-dram-gbps", type=float, default=0.0)
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--ftl-threads", type=int, default=1,
                help="scale parallel host FTL timers (ftl.translate*, ftl.runs*) by N threads")

    a = ap.parse_args(argv)

    p = Params(q=a.q, mdts=a.mdts, c_sub_ns=a.c_sub_ns, sub_batch=a.sub_batch,
               read_lat_ns=a.read_lat_ns,
               write_lat_ns=a.write_lat_ns, link_gbps=a.link_gbps,
               page=a.page, nch=a.nch, nlun=a.nlun,
               pages_per_block=a.pages_per_block, blocks=a.blocks,
               copy_gbps=a.copy_gbps, copy_ns=a.copy_ns, ssd_dram_gbps=a.ssd_dram_gbps, ftl_threads=a.ftl_threads)

    has_bounce = a.bounce_worst or a.bounce_best

    if a.ssd_dram is not None:
        err = None
        try:
            parse_size(a.ssd_dram)
        except ValueError as e:
            err = f"--ssd-dram: {e}"
        if a.partition_cache is None:
            err = "--ssd-dram needs --partition-cache (the .pt file of the traced run)"
        elif a.bounce:
            err = "use --ssd-dram and --bounce in separate runs"
        elif has_bounce:
            err = "use --ssd-dram and --bounce-worst/--bounce-best in separate runs"
        elif a.ssd_dram_gbps < 0:
            err = "--ssd-dram-gbps must be >= 0"
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 1
    if a.sub_batch < 1:
        print("error: --sub-batch must be >= 1", file=sys.stderr)
        return 1
    if a.copy_gbps <= 0 or a.copy_ns < 0:
        print("error: --copy-gbps must be > 0 and --copy-ns >= 0", file=sys.stderr)
        return 1
    if a.link_gbps < 0:
        print("error: --link-gbps must be >= 0", file=sys.stderr)
        return 1
    Progress.enabled = not a.quiet
    Progress.stage = 0
    Progress.stages = 4 + int(a.bounce_worst) + int(a.bounce_best) + 3 * bool(a.ssd_dram) + 2 * bool(a.compute)
    try:
        return _run(a, p)
    finally:
        Progress.end_line()
        Progress.enabled = False
        Progress.stages = 0

def print_decomposition(r: dict, title: str) -> None:
    tot = r["epoch_ns"] or 1.0
    pns = r.get("phase_ns", {})
    psub = r.get("phase_sub", {})
    fwd = pns.get("forward", 0.0)
    loss = pns.get("loss", 0.0)
    bwd = pns.get("backward", 0.0)

    print(f"\nruntime decomposition ({title})")
    print(f"  [forward {fwd / tot:5.1%} | loss {loss / tot:5.1%} | backward {bwd / tot:5.1%}]"
          f"  (total {fmt_t(tot)})")

    if fwd > 0:
        f = psub.get("forward", {})
        f_read = f.get("read_feat", 0.0) + f.get("read_grad", 0.0)
        print("  Forward:")
        print(f"    [FTL {f.get('ftl', 0.0) / fwd:5.1%} | "
              f"gather/read SSD {f_read / fwd:5.1%} | "
              f"compute {f.get('compute', 0.0) / fwd:5.1%} | "
              f"write {f.get('write', 0.0) / fwd:5.1%}]  ({fmt_t(fwd)})")

    if bwd > 0:
        b = psub.get("backward", {})
        print("  Backward:")
        print(f"    [FTL {b.get('ftl', 0.0) / bwd:5.1%} | "
              f"read feat/act {b.get('read_feat', 0.0) / bwd:5.1%} | "
              f"read grad {b.get('read_grad', 0.0) / bwd:5.1%} | "
              f"compute {b.get('compute', 0.0) / bwd:5.1%} | "
              f"write {b.get('write', 0.0) / bwd:5.1%}]  ({fmt_t(bwd)})")


def _run(a: argparse.Namespace, p: Params) -> int:
    jobs, caller = load_trace(a.path)
    if not any(j.submit_t is not None for j in jobs.values()):
        # --gds 0 (NVMe passthrough) shares the wait function, so its traces
        # have gds.wait_begin / gds.wait_end but no submit or I/O events.
        print("error: this trace has no gds.submit / gds.io_done (ours) or file.submit (base) "
              "events, so there are no SSD I/Os to replay. With --io_mode ours --gds 0 only the "
              "waits are logged: record it again with --gds 1 or 2. A base trace recorded before "
              "file.* events were added has to be recorded again.",
              file=sys.stderr)
        return 1
    base = is_base(jobs)
    has_bounce = a.bounce_worst or a.bounce_best
    if base and has_bounce:
        print("error: --bounce-worst/--bounce-best compares GDS with a host bounce buffer; "
              "base has no GDS path", file=sys.stderr)
        return 1
    if base and a.ssd_dram:
        print("error: --ssd-dram works on ours traces only; base adds its gradients up in "
              "host DRAM", file=sys.stderr)
        return 1


    hot = None
    if a.ssd_dram:
        try:
            sizes, bounds = load_partitions(a.partition_cache)
            hot_jobs, hot = cache_hot_rows(jobs, sizes, bounds, parse_size(a.ssd_dram), p.page)
        except (HotRowError, OSError) as e:
            Progress.end_line()
            print(f"error: {e}", file=sys.stderr)
            return 1
    grad = grad_io(jobs, p)
    grad_hot = grad_io(hot_jobs, p) if hot else None
    try:
        res = replay(jobs, caller, p, allow_orphans=a.allow_orphan_waits,
                     label="replay (GDS)" if has_bounce else
                           "replay (flash only)" if hot else "replay")
        bres = None                          # the second replay, if any
        extras: List[Tuple[str, dict]] = []
        if hot:
            jobs = hot_jobs                  # die balance below: with the SSD DRAM
            extras.append(("SSD DRAM", replay(jobs, caller, p, allow_orphans=a.allow_orphan_waits, label="replay (SSD DRAM)")))

        if a.bounce_best:
            pb_best = Params(**{**vars(p), "bounce_mode": "best"})
            extras.append(("bounce-best", replay(jobs, caller, pb_best,
                                                 allow_orphans=a.allow_orphan_waits,
                                                 label="replay (bounce-best)")))
        if a.bounce_worst:
            pb_worst = Params(**{**vars(p), "bounce_mode": "worst"})
            extras.append(("bounce-worst", replay(jobs, caller, pb_worst,
                                                  allow_orphans=a.allow_orphan_waits,
                                                  label="replay (bounce-worst)")))

        


    except OrphanWait as e:
        Progress.end_line()
        print(f"error: {e}", file=sys.stderr)
        return 1
    bal = die_balance(jobs, p)
    comp = compute_breakdown(a.path, caller) if a.compute else None

    if a.json:
        if res["ftl_saved_ns"]:
            print(f"{'FTL saved (' + str(p.ftl_threads) + ' thr)':24}{fmt_t(res['ftl_saved_ns']):>14}")

        (extras[0][1] if hot else res)["die_balance"] = bal
        if comp is not None:
            res["compute_breakdown"] = comp
        res["gradient_io"] = grad
        if hot:
            extras[0][1]["hot_rows"] = hot
            extras[0][1]["gradient_io"] = grad_hot
            res["ssd_dram"] = extras[0][1]
        else:
            for name, r in extras:
                res[name.replace("-","_")] = r

        res["params"] = vars(a)
        print(json.dumps(res))
        return 0

    print(f"trace   {a.path}")
    if base:
        print(f"mode    base: files contiguous on the flash, up to {FILE_DEPTH} requests of "
              f"{FILE_REQ_BYTES >> 20} MiB in flight (jobs = file reads/writes, I/Os = requests)")
    print(f"jobs    {res['jobs']} ({res['reads']} read, {res['writes']} write), "
          f"{res['ios']} I/Os, {res['bytes'] / 2**30:.3f} GiB, {res['waits']} waits")
    print(f"params  Q={p.q} MDTS={p.mdts // 1024} KiB c_sub={fmt_t(p.c_sub_ns)}/{p.sub_batch} I/Os "
          f"read={fmt_t(p.read_lat_ns)} write={fmt_t(p.write_lat_ns)} "
          f"link={p.link_gbps:g} GB/s/direction "
          f"dies={p.nch}x{p.nlun} page={p.page // 1024} KiB")
    if not extras:
        print()
        print(f"{'SSD wait (exposed)':24}{fmt_t(res['ssd_wait_ns']):>14}")
        for op in ("read", "write", "other"):
            if op in res["ssd_wait_by_op"]:
                print(f"{'  ' + op:24}{fmt_t(res['ssd_wait_by_op'][op]):>14}")
        if base:
            print(f"{'copy wait (exposed)':24}{fmt_t(res['copy_wait_ns']):>14}"
                  "   (DRAM <-> GPU copies the SSD I/O did not hide)")
        print(f"{'compute (from trace)':24}{fmt_t(res['compute_ns']):>14}")
        print(f"{'epoch time':24}{fmt_t(res['epoch_ns']):>14}")
        print(f"{'job time, mean':24}{fmt_t(res['job_ns_mean']):>14}   (job ready -> data in place)")
        print(f"{'link busy (read/write)':24}"
              f"{fmt_t(res['link_busy_ns']['read'])} / {fmt_t(res['link_busy_ns']['write'])}")
    else:
        if hot:
            print_hot_rows(hot, p)
            base_col = "flash_only"
        else:
            if a.bounce_best:
                print(f"bounce-best   1 copy per {NVME_WINDOW >> 20} MiB window: "
                      f"{fmt_t(p.copy_ns)} + bytes / {p.copy_gbps:g} GB/s")
            if a.bounce_worst:
                print(f"bounce-worst  1 copy per I/O: "
                      f"{fmt_t(p.copy_ns)} + bytes / {p.copy_gbps:g} GB/s")
            base_col = "GDS"

        print()

        hdr = f"{'':24}{base_col:>14}" + "".join(
            f"{name:>14}{name + ' - ' + base_col:>18}" for name, _ in extras
        )
        print("\n" + hdr)

        def row(label: str, key: str, sub: Optional[str] = None) -> None:
            g = res[key][sub] if sub else res[key]
            line = f"{label:24}{fmt_t(g):>14}"
            for _, r in extras:
                b = r[key].get(sub, 0.0) if sub else r[key]
                line += f"{fmt_t(b):>14}{fmt_t(b - g):>18}"
            print(line)

        row("SSD wait (exposed)", "ssd_wait_ns")
        for op in ("read", "write", "other"):
            if op in res["ssd_wait_by_op"]:
                row("  " + op, "ssd_wait_by_op", op)
        row("compute (from trace)", "compute_ns")
        row("epoch time", "epoch_ns")
        row("job time, mean", "job_ns_mean")


        if hot:
            bres = extras[0][1]
            for op in ("read", "write"):
                g, b = (r["lun"].get(op, {}).get("pages", 0) for r in (res, bres))
                print(f"{'flash page ' + op + 's':24}{g:>14,}{b:>14,}{b - g:>18,}")
            if p.ssd_dram_gbps:
                print(f"{'SSD DRAM busy':24}{'':>14}{fmt_t(bres['ssd_dram_busy_ns']):>14}")
        else:
            for name, r in extras:
                print(f"{name + ' copy engine':24}{'':>14}"
                      f"{'H2D ' + fmt_t(r['copy_busy_ns']['h2d']):>16}"
                      f"{'D2H ' + fmt_t(r['copy_busy_ns']['d2h']):>16}")
        print("(job time: from a job being ready to its data being in place, mean over jobs)")


    rule = ("commands after the MDTS split, one page op per page an I/O touches"
            + ("; gradient = grad_* files the partition cache spilled and read back"
               if base else ""))

    print_decomposition(res, base_col if extras else "GDS")
    for name, r in extras:
        print_decomposition(r, name)

    print_grad_io(grad, ("flash only; " if hot else "") + rule)
    if hot:
        print_grad_io(grad_hot, "with the SSD DRAM; hot rows never reach the flash")

    print("\ndie balance (per job, all I/Os at once on idle dies, summed over jobs"
          + ("; with the SSD DRAM)" if hot else ")"))
    for op in ("read", "write"):
        b = bal[op]
        if b["jobs"]:
            print(f"  {op:5} {b['jobs']:6} jobs   page ops {b['page_ops']} "
                  f"({b['distinct_pages']} distinct, {b['page_ops'] / b['distinct_pages']:.2f}x)")
            print(f"  {'':5} busiest die {fmt_t(b['busiest_die_ns']):>12}   "
                  f"ops spread evenly {fmt_t(b['spread_ns']):>12}   "
                  f"distinct pages spread evenly {fmt_t(b['distinct_spread_ns']):>12}")
    print("\nLUN parallelism (die model"
          + (", with the SSD DRAM)" if hot else ", GDS replay)" if bool(extras) else ")"))
    lun = (bres if hot else res)["lun"]
    for op in ("read", "write"):
        if op in lun:
            print_lun(op, lun[op], p)
    if comp is not None:
        tot = comp["total_ns"] or 1.0
        print(f"\ncompute breakdown (caller time outside SSD waits: {fmt_t(comp['total_ns'])})")
        print("  by phase:")
        for k, v in sorted(comp["by_phase"].items(), key=lambda kv: -kv[1]):
            print(f"    {k:28}{fmt_t(v):>12}{v / tot:8.1%}")
        print("  by timer (innermost open timer, exclusive; top 20):"
              f"{'calls':>25}{'per call':>12}")
        for k, v in sorted(comp["by_timer"].items(), key=lambda kv: -kv[1])[:20]:
            n = comp["calls"].get(k, 0)
            per = fmt_t(v / n) if n else ""
            print(f"    {k:28}{fmt_t(v):>12}{v / tot:8.1%}{n:>10}{per:>12}")
        print("  longest single stretches (seq = trace line of the event that ends it):")
        for x in comp["longest"]:
            print(f"    {fmt_t(x['ns']):>12}  in {x['timer']} ({x['phase']}), seq {x['seq']}")
        if comp["rows_translated"]:
            r = comp["rows_translated"]
            tr = comp["by_timer"].get("ftl.translate.rows", 0.0)
            print(f"  rows translated by the host FTL (gathers + gradient row writes): {r}"
                  f"  -> ftl.translate.rows {tr / r:.0f} ns/row")
    if res["kernels_hidden_max_ns"]:
        print(f"\nnote: some SSD calls started while GPU kernels were still running; the epoch "
              f"could be up to {fmt_t(res['kernels_hidden_max_ns'])} longer than shown")
    if base and not any(ev == "copy.submit" and c.queue != "staging" for _, _, ev, c in caller):
        print("\nwarning: no DRAM <-> GPU copies in this trace, so copy time hidden behind the "
              "slow SSD is missing from the epoch. Rebuild the C++ extension (pip install -e . "
              "--no-build-isolation) and record the trace again.")
    if res["orphan_waits"]:
        print(f"\nnote: {res['orphan_waits']} wait(s) on jobs from an earlier epoch counted as complete")
    if res["overlapping_waits"]:
        print(f"\nwarning: {res['overlapping_waits']} wait(s) began inside another wait "
              "(two caller threads waiting at once); the single caller clock does not model that")
    return 0


if __name__ == "__main__":
    sys.exit(main())
