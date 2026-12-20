#!/usr/bin/env python3
"""Replay one --trace epoch (io_mode=ours, --gds 1) on a flash die model.

    python scripts/replay_trace.py time_breakdown_trace_epoch1.jsonl

The caller's timeline is kept as measured. Every GDS wait is replaced by the
time the die model needs for the job, with all I/Os of a job submitted at once
(no 128-I/O batch barrier). Jobs still hold the SSD one at a time, as with
the global cuFile batch lock.

Die model: default FEMU black-box timing. One timeline per LUN, read 40 us /
program 200 us per page, no channel or PCIe cost, no erases (the host FTL has
no GC). A device byte offset maps to a die exactly like the host FTL
(page index = dev_off // PAGE, channel first, then LUN).

Options:
    --q 1023               per-queue NVMe depth (I/Os in flight)
    --mdts 131072          max transfer size in bytes; larger I/Os are split
    --c-sub-ns 0           host submission cost per I/O
    --read-lat-ns 40000    page read latency
    --write-lat-ns 200000  page program latency
    --page 16384 --nch 8 --nlun 8 --pages-per-block 512 --blocks 1024
                           flash geometry (must match FEMU and the host FTL)
    --check-batches        also compare the die model with the measured batch
                           times of this (batched) trace, and estimate the
                           submission cost per I/O from the gaps between batches
    --allow-orphan-waits   a wait on a job submitted before this epoch uses its
                           measured time instead of stopping with an error
    --json                 print the result as one JSON object

Python 3.8+, standard library only.
"""

from __future__ import annotations

import argparse
import heapq
import json
import statistics
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

CALLER_GDS = ("gds.submit", "gds.wait_begin", "gds.wait_end")
EPOCH_MARKS = ("epoch.begin", "epoch.end")


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class Params:
    q: int = 1023
    mdts: int = 128 * 1024
    c_sub_ns: float = 0.0
    read_lat_ns: float = 40_000.0
    write_lat_ns: float = 200_000.0
    page: int = 16384
    nch: int = 8
    nlun: int = 8
    pages_per_block: int = 512
    blocks: int = 1024

    @property
    def ndies(self) -> int:
        return self.nch * self.nlun

    @property
    def capacity(self) -> int:
        # one plane per LUN
        return self.ndies * self.pages_per_block * self.blocks * self.page

    def lat(self, op: str) -> float:
        return self.write_lat_ns if op == "write" else self.read_lat_ns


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
    t0: Optional[int] = None     # gds.batch_submit
    t1: Optional[int] = None     # gds.batch_done
    ios: List[Io] = field(default_factory=list)


@dataclass
class Job:
    id: int
    op: Optional[str] = None
    submit_t: Optional[int] = None
    start_t: Optional[int] = None
    ios_t: Optional[int] = None
    end_t: Optional[int] = None
    batches: Dict[int, Batch] = field(default_factory=dict)
    # derived
    ready_delay: float = 0.0
    pre: float = 0.0
    post: float = 0.0
    setup: float = 0.0
    # replay state
    submitted: bool = False
    ready: float = 0.0
    enq: float = 0.0
    end: float = 0.0
    complete: bool = False

    def batch(self, b: int) -> Batch:
        bt = self.batches.get(b)
        if bt is None:
            bt = self.batches[b] = Batch()
        return bt


CallerEvent = Tuple[int, int, str, Optional[int]]   # (seq, t_ns, ev, job)


def load_trace(path: str) -> Tuple[Dict[int, Job], List[CallerEvent]]:
    """Read a trace file: jobs from the gds.* events, plus the caller events.

    Only gds.submit / gds.wait_begin / gds.wait_end and the epoch marks are
    kept as caller events. Keeping the other Python events would not change
    the replay: outside a wait the caller's time is the sum of consecutive
    gaps, which only depends on the first and last event of the stretch.
    """
    jobs: Dict[int, Job] = {}
    caller: List[CallerEvent] = []
    with open(path) as f:
        for line in f:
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
                elif ev == "gds.batch_submit":
                    job.batch(a["batch"]).t0 = t
                elif ev == "gds.io_done":
                    job.batch(a["batch"]).ios.append(Io(a["io"], a["dev_off"], a["bytes"]))
                elif ev == "gds.batch_done":
                    job.batch(a["batch"]).t1 = t
                elif ev == "gds.job_end":
                    job.end_t = t
                if ev in CALLER_GDS:
                    caller.append((e["seq"], t, ev, jid))
            elif ev in EPOCH_MARKS:
                caller.append((e["seq"], t, ev, None))
    caller.sort()
    derive(jobs)
    return jobs, caller


def derive(jobs: Dict[int, Job]) -> None:
    """Per-job overheads measured from the worker events."""
    for job in jobs.values():
        op = job.op or "read"
        for b in job.batches.values():
            for io in b.ios:
                io.op = op
        if job.submit_t is not None and job.start_t is not None:
            job.ready_delay = max(0, job.start_t - job.submit_t)   # thread spawn + GPU ready wait
        if op == "write" and job.ios_t is not None and job.start_t is not None:
            job.pre = max(0, job.ios_t - job.start_t)               # I/O list build + tail sync
        last = None
        if job.batches:
            last = job.batches[max(job.batches)].t1
        if last is None:
            last = job.ios_t if job.ios_t is not None else job.start_t
        if job.end_t is not None and last is not None:
            job.post = max(0, job.end_t - last)                     # read tail_copy, after lock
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
    ios: List[Io] = []
    for b in sorted(job.batches):
        ios += sorted(job.batches[b].ios, key=lambda io: io.io)   # io_done is completion order
    for io in ios:
        if io.dev_off < 0 or io.dev_off + io.bytes > p.capacity:
            raise ValueError(
                f"job {job.id}: I/O at dev_off={io.dev_off} ({io.bytes} B) is outside the "
                f"device ({p.capacity} B); check --page/--nch/--nlun/--pages-per-block/--blocks"
            )
    return split_to_mdts(ios, p.mdts)


class DieModel:
    def __init__(self, p: Params):
        self.p = p
        self.next_avail = [0.0] * p.ndies   # die timelines, global for the whole replay

    def run(self, ios: List[Io], t: float, q: int, c_sub: float) -> float:
        p = self.p
        nxt = self.next_avail
        inflight: List[float] = []          # completion times: the NVMe queue
        end = t
        for k, io in enumerate(ios):        # submission order
            arrive = t + k * c_sub
            if len(inflight) >= q:
                arrive = max(arrive, heapq.heappop(inflight))   # queue full: wait for a slot
            lat = p.lat(io.op)
            io_end = arrive
            for pg in pages(io, p.page):
                d = die(pg, p)
                s = nxt[d] if nxt[d] > arrive else arrive
                s += lat
                nxt[d] = s
                if s > io_end:
                    io_end = s
            heapq.heappush(inflight, io_end)
            if io_end > end:
                end = io_end
        return end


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

    def submit(self, job: Job, t: float) -> None:
        job.ready = t + job.ready_delay      # wait for the GPU (reads: dst free, writes: src done)
        job.enq = job.ready + job.pre        # starts asking for the SSD lock
        job.submitted = True
        heapq.heappush(self.pending, (job.enq, job.id))

    def run_next(self) -> None:
        enq, jid = heapq.heappop(self.pending)
        job = self.jobs[jid]
        start = max(enq, self.lock_free_at)
        t = self.dies.run(all_ios(job, self.p), start + job.setup, self.p.q, self.p.c_sub_ns)
        self.lock_free_at = t
        job.end = t + job.post
        job.complete = True

    def advance(self, time: float) -> None:
        while self.pending and max(self.pending[0][0], self.lock_free_at) < time:
            self.run_next()

    def finish(self, job: Job) -> float:
        while not job.complete:
            if not self.pending:
                raise RuntimeError(f"job {job.id} never completes: nothing pending")
            self.run_next()
        return job.end


def replay(jobs: Dict[int, Job], caller: List[CallerEvent], p: Params,
           allow_orphans: bool = False) -> dict:
    sim = Simulator(jobs, p)
    time = 0.0
    exposed = 0.0
    in_wait = False
    prev_t: Optional[int] = None
    wait_begin_t: Optional[int] = None
    orphan = False
    measured_wait = 0.0
    n_waits = n_orphans = n_overlap = 0
    first_t = caller[0][1] if caller else 0
    last_t = first_t
    epoch_begin = epoch_end = None
    replay_epoch: Optional[float] = None

    for _seq, t, ev, jid in caller:
        if not in_wait and prev_t is not None:
            time += t - prev_t                  # caller not blocked: compute / CPU, as measured
        prev_t = t                              # at wait_end this drops the real wait
        last_t = t

        if ev == "gds.submit":
            sim.advance(time)
            sim.submit(jobs[jid], time)

        elif ev == "gds.wait_begin":
            if in_wait:
                n_overlap += 1
            n_waits += 1
            in_wait = True
            wait_begin_t = t
            job = jobs[jid]
            if not job.submitted:
                if not allow_orphans:
                    raise OrphanWait(
                        f"wait on job {jid}, which was not submitted in this trace "
                        "(submitted in an earlier epoch?). Use an epoch-1 trace or "
                        "--allow-orphan-waits."
                    )
                orphan = True
                n_orphans += 1
            else:
                end = sim.finish(job)
                exposed += max(0.0, end - time)
                time = max(time, end)

        elif ev == "gds.wait_end":
            if wait_begin_t is not None:
                measured_wait += t - wait_begin_t
                if orphan:                      # no model for it: keep the measured wait
                    time += t - wait_begin_t
                    exposed += t - wait_begin_t
            orphan = False
            wait_begin_t = None
            in_wait = False

        elif ev == "epoch.begin":
            epoch_begin = t
        elif ev == "epoch.end":
            epoch_end = t
            replay_epoch = time

    if epoch_begin is None:
        epoch_begin = first_t
    if epoch_end is None:
        epoch_end = last_t
        replay_epoch = time

    n_ios = sum(len(b.ios) for j in jobs.values() for b in j.batches.values())
    n_bytes = sum(io.bytes for j in jobs.values() for b in j.batches.values() for io in b.ios)
    return {
        "jobs": len(jobs),
        "reads": sum(1 for j in jobs.values() if j.op == "read"),
        "writes": sum(1 for j in jobs.values() if j.op == "write"),
        "ios": n_ios,
        "bytes": n_bytes,
        "waits": n_waits,
        "orphan_waits": n_orphans,
        "overlapping_waits": n_overlap,
        "measured_wait_ns": measured_wait,
        "replay_wait_ns": exposed,
        "measured_epoch_ns": float(epoch_end - epoch_begin),
        "replay_epoch_ns": float(replay_epoch or 0.0),
    }


# ---------------------------------------------------------------------------
# --check-batches: die model vs measured batch times (one-time calibration)
# ---------------------------------------------------------------------------

def check_batches(jobs: Dict[int, Job], p: Params) -> dict:
    """Each recorded batch on idle dies, all its I/Os at once (what the
    current batched code does), against the measured batch_done - batch_submit.
    Also the host submission cost per I/O from the gaps between batches."""
    out = {}
    ratios: List[float] = []
    per_io_gap: List[float] = []
    for op in ("read", "write"):
        meas = pred = 0.0
        n = 0
        for job in jobs.values():
            if (job.op or "read") != op:
                continue
            for b in job.batches.values():
                if b.t0 is None or b.t1 is None or not b.ios:
                    continue
                load = [0] * p.ndies
                for io in b.ios:
                    for pg in pages(io, p.page):
                        load[die(pg, p)] += 1
                pr = p.lat(op) * max(load)
                me = b.t1 - b.t0
                meas += me
                pred += pr
                n += 1
                if pr > 0:
                    ratios.append(me / pr)
        out[op] = {"batches": n, "measured_ns": meas, "predicted_ns": pred}
    for job in jobs.values():
        keys = sorted(job.batches)
        for k0, k1 in zip(keys, keys[1:]):
            b0, b1 = job.batches[k0], job.batches[k1]
            if b0.t1 is not None and b1.t0 is not None and b1.ios:
                per_io_gap.append((b1.t0 - b0.t1) / len(b1.ios))
    out["median_measured_over_predicted"] = statistics.median(ratios) if ratios else None
    out["c_sub_median_ns"] = statistics.median(per_io_gap) if per_io_gap else None
    out["gaps"] = len(per_io_gap)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def fmt_t(ns: Optional[float]) -> str:
    if ns is None:
        return "-"
    if ns >= 1e9:
        return f"{ns / 1e9:.3f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.3f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.2f} us"
    return f"{ns:.0f} ns"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path")
    ap.add_argument("--q", type=int, default=1023)
    ap.add_argument("--mdts", type=int, default=128 * 1024)
    ap.add_argument("--c-sub-ns", type=float, default=0.0)
    ap.add_argument("--read-lat-ns", type=float, default=40_000.0)
    ap.add_argument("--write-lat-ns", type=float, default=200_000.0)
    ap.add_argument("--page", type=int, default=16384)
    ap.add_argument("--nch", type=int, default=8)
    ap.add_argument("--nlun", type=int, default=8)
    ap.add_argument("--pages-per-block", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=1024)
    ap.add_argument("--check-batches", action="store_true")
    ap.add_argument("--allow-orphan-waits", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    p = Params(q=a.q, mdts=a.mdts, c_sub_ns=a.c_sub_ns, read_lat_ns=a.read_lat_ns,
               write_lat_ns=a.write_lat_ns, page=a.page, nch=a.nch, nlun=a.nlun,
               pages_per_block=a.pages_per_block, blocks=a.blocks)
    jobs, caller = load_trace(a.path)
    if not jobs:
        print("no gds.* events in this trace (recorded without --io_mode ours --gds 1?)",
              file=sys.stderr)
        return 1
    try:
        res = replay(jobs, caller, p, allow_orphans=a.allow_orphan_waits)
    except OrphanWait as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    chk = check_batches(jobs, p) if a.check_batches else None

    if a.json:
        res["params"] = vars(a)
        if chk is not None:
            res["check_batches"] = chk
        print(json.dumps(res))
        return 0

    print(f"trace   {a.path}")
    print(f"jobs    {res['jobs']} ({res['reads']} read, {res['writes']} write), "
          f"{res['ios']} I/Os, {res['bytes'] / 2**30:.3f} GiB, {res['waits']} waits")
    print(f"params  Q={p.q} MDTS={p.mdts // 1024} KiB c_sub={fmt_t(p.c_sub_ns)} "
          f"read={fmt_t(p.read_lat_ns)} write={fmt_t(p.write_lat_ns)} "
          f"dies={p.nch}x{p.nlun} page={p.page // 1024} KiB")
    print()
    print(f"{'':22}{'measured':>14}{'replay':>14}")
    print(f"{'SSD wait (exposed)':22}{fmt_t(res['measured_wait_ns']):>14}{fmt_t(res['replay_wait_ns']):>14}")
    print(f"{'epoch time':22}{fmt_t(res['measured_epoch_ns']):>14}{fmt_t(res['replay_epoch_ns']):>14}")
    if res["orphan_waits"]:
        print(f"\nnote: {res['orphan_waits']} wait(s) on jobs from an earlier epoch used their measured time")
    if res["overlapping_waits"]:
        print(f"\nwarning: {res['overlapping_waits']} wait(s) began inside another wait "
              "(two caller threads waiting at once); the single caller clock does not model that")

    if chk is not None:
        print("\n--check-batches (each recorded batch on idle dies vs measured batch time)")
        for op in ("read", "write"):
            c = chk[op]
            if c["batches"]:
                share = c["predicted_ns"] / c["measured_ns"] if c["measured_ns"] else 0.0
                print(f"  {op:5} {c['batches']:6} batches   measured {fmt_t(c['measured_ns']):>12}"
                      f"   die model {fmt_t(c['predicted_ns']):>12}   (model = {share:.0%} of measured)")
        r = chk["median_measured_over_predicted"]
        if r is not None:
            print(f"  median measured/predicted per batch: {r:.2f}")
        print(f"  submit cost per I/O (median of {chk['gaps']} gaps): {fmt_t(chk['c_sub_median_ns'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
