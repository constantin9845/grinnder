#!/usr/bin/env python3
"""Replay one --trace epoch (io_mode=ours, --gds 1 or 2) on a flash die model.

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

--bounce adds a second replay of the same trace without GDS: the data goes
through a host bounce buffer, so every I/O gets one extra copy (reads: host ->
GPU after the I/O completes; writes: GPU -> host before the write starts).
Each copy costs --copy-ns + bytes / --copy-gbps on one copy engine per
direction, one copy per I/O (roughly what cuFile's compat mode does). Everything else is
the same (die model, all-at-once submission, caller timeline), so the gap
between the two columns is the copy alone. The SSD-side DMA is the same in both
paths and is left out of both.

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
    --page 16384 --nch 8 --nlun 8 --pages-per-block 512 --blocks 1024
                           flash geometry (must match FEMU and the host FTL)
    --allow-orphan-waits   a wait on a job submitted before this epoch counts
                           as already complete, instead of stopping with an error
    --bounce               also replay without GDS (host bounce buffer), side by side
    --copy-gbps 25         bounce copy bandwidth, GB/s (PCIe Gen4 x16 ~ 25)
    --copy-ns 3000         fixed cost per bounce copy; measure both with
                           scripts/bench_copy.cu on the GPU machine
    --compute              split the caller's time outside SSD waits (the
                           "compute" row) by phase and by breakdown timer
    --json                 print the result as one JSON object
    --quiet                no progress output

Progress goes to stderr, one line per stage ([stage/stages] done/total, %,
elapsed, time left): updated in place on a terminal, a new line every 30 s
when stderr is a file or pipe (nohup, 2> log).

Python 3.8+, standard library only.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
from dataclasses import dataclass, field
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


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class Params:
    q: int = 1023
    mdts: int = 128 * 1024
    c_sub_ns: float = 0.0        # per submit call
    sub_batch: int = 128         # I/Os per submit call
    read_lat_ns: float = 40_000.0
    write_lat_ns: float = 200_000.0
    page: int = 16384
    nch: int = 8
    nlun: int = 8
    pages_per_block: int = 512
    blocks: int = 1024
    bounce: bool = False         # no GDS: one host <-> GPU copy per I/O
    copy_gbps: float = 25.0
    copy_ns: float = 3000.0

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
            elif ev in EPOCH_MARKS:
                caller.append((e["seq"], t, ev, None))
    caller.sort()
    derive(jobs)
    prog.close()
    return jobs, caller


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
        if io.dev_off < 0 or io.dev_off + io.bytes > p.capacity:
            raise ValueError(
                f"job {job.id}: I/O at dev_off={io.dev_off} ({io.bytes} B) is outside the "
                f"device ({p.capacity} B); check --page/--nch/--nlun/--pages-per-block/--blocks"
            )
    return split_to_mdts(ios, p.mdts)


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
        self.stats: Dict[str, LunStats] = {}   # op -> LUN use

    def run(self, ios: List[Io], t: float, q: int, c_sub: float,
            ready: Optional[List[float]] = None,
            done: Optional[List[float]] = None) -> float:
        """Run ios submitted from t; returns the last completion.
        ready[k]: I/O k cannot start before it (bounce writes: copy done).
        done: filled with each I/O's completion time."""
        p = self.p
        nxt = self.next_avail
        inflight: List[float] = []          # completion times: the NVMe queue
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
            io_end = arrive
            dies = [die(pg, p) for pg in pages(io, p.page)]
            for d in dies:
                s = nxt[d] if nxt[d] > arrive else arrive
                s += lat
                nxt[d] = s
                st.ops[d] += 1
                if s > io_end:
                    io_end = s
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
            st.other_ns += io_end - arrive - depth * lat
            st.busy_ns += n * lat
            # Commands arrive in order and jobs do not overlap, so `end` is
            # how far this job has kept the SSD busy so far.
            if io_end > end:
                st.active_ns += io_end - max(arrive, end)
                end = io_end
        return end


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
        if not p.bounce:
            t = self.dies.run(ios, start + job.setup, p.q, p.c_sub_ns)
            data = t
        elif job.op == "write":
            # GPU -> bounce buffer, per I/O from when the job is ready (the copy
            # engine does not need the SSD); each write starts once copied.
            ready = [0.0] * len(ios)
            for g in io_groups(ios):
                cost = p.copy_cost(sum(ios[k].bytes for k in g))
                s = max(enq, self.d2h_free)
                self.d2h_free = s + cost
                self.d2h_busy += cost
                for k in g:
                    ready[k] = self.d2h_free
            t = self.dies.run(ios, start + job.setup, p.q, p.c_sub_ns, ready=ready)
            data = t
        else:
            # bounce buffer -> GPU, per I/O in completion order
            done: List[float] = []
            t = self.dies.run(ios, start + job.setup, p.q, p.c_sub_ns, done=done)
            data = t
            per_io = sorted((max(done[k] for k in g), sum(ios[k].bytes for k in g))
                            for g in io_groups(ios))
            for c, nbytes in per_io:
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


def replay(jobs: Dict[int, Job], caller: List[CallerEvent], p: Params,
           allow_orphans: bool = False, label: str = "replay") -> dict:
    for j in jobs.values():                     # replay state, so replay() can run again
        j.submitted = j.complete = False
        j.ready = j.enq = j.end = 0.0
    sim = Simulator(jobs, p)
    sim.prog = Progress(label, sum(len(b.ios) for j in jobs.values() if j.submit_t is not None
                                   for b in j.batches.values()), "I/Os")
    time = 0.0
    exposed = 0.0
    exposed_op: Dict[str, float] = {}
    in_wait = False
    prev_t: Optional[int] = None
    n_waits = n_orphans = n_overlap = 0
    replay_epoch: Optional[float] = None

    for _seq, t, ev, jid in caller:
        if not in_wait and prev_t is not None:
            time += t - prev_t                  # caller not blocked: compute / CPU, as measured
        prev_t = t                              # at wait_end this drops the measured wait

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

        elif ev == "gds.wait_end":
            in_wait = False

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
        "compute_ns": replay_epoch - exposed,   # caller time outside waits, from the trace
        "epoch_ns": replay_epoch,
        # per job: ready to go (enq) -> data in place, mean
        "job_ns_mean": (sum(j.end - j.enq for j in done_jobs) / len(done_jobs)) if done_jobs else 0.0,
        "copy_busy_ns": {"h2d": sim.h2d_busy, "d2h": sim.d2h_busy},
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
# --compute: what the caller does outside the SSD waits
# ---------------------------------------------------------------------------

def compute_breakdown(path: str) -> dict:
    """Caller time outside gds waits, by phase and by innermost breakdown timer.

    Each stretch between two caller events goes to the innermost timer open
    on the thread of the event that ends it (else on the thread of the event
    before), and to the current phase. Exclusive times: they add up to the
    "compute" row of the replay.

    Also: calls per timer, the longest single stretches (one-off stalls such
    as a trace flush, which the recording thread does inline), and the rows
    the host FTL translated, from the "job" events of gathers and gradient
    row writes.
    """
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
            if ev.startswith("gds.") and ev not in ("gds.wait_begin", "gds.wait_end"):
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
        if prev_t is not None and not in_wait and t > prev_t:
            dt = t - prev_t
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
        elif ev == "gds.wait_begin":
            in_wait = True
        elif ev == "gds.wait_end":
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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path")
    ap.add_argument("--q", type=int, default=1023)
    ap.add_argument("--mdts", type=int, default=128 * 1024)
    ap.add_argument("--c-sub-ns", type=float, default=0.0)
    ap.add_argument("--sub-batch", type=int, default=128)
    ap.add_argument("--read-lat-ns", type=float, default=40_000.0)
    ap.add_argument("--write-lat-ns", type=float, default=200_000.0)
    ap.add_argument("--page", type=int, default=16384)
    ap.add_argument("--nch", type=int, default=8)
    ap.add_argument("--nlun", type=int, default=8)
    ap.add_argument("--pages-per-block", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=1024)
    ap.add_argument("--allow-orphan-waits", action="store_true")
    ap.add_argument("--bounce", action="store_true")
    ap.add_argument("--copy-gbps", type=float, default=25.0)
    ap.add_argument("--copy-ns", type=float, default=3000.0)
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    p = Params(q=a.q, mdts=a.mdts, c_sub_ns=a.c_sub_ns, sub_batch=a.sub_batch,
               read_lat_ns=a.read_lat_ns,
               write_lat_ns=a.write_lat_ns, page=a.page, nch=a.nch, nlun=a.nlun,
               pages_per_block=a.pages_per_block, blocks=a.blocks,
               copy_gbps=a.copy_gbps, copy_ns=a.copy_ns)
    if a.sub_batch < 1:
        print("error: --sub-batch must be >= 1", file=sys.stderr)
        return 1
    if a.copy_gbps <= 0 or a.copy_ns < 0:
        print("error: --copy-gbps must be > 0 and --copy-ns >= 0", file=sys.stderr)
        return 1
    Progress.enabled = not a.quiet
    Progress.stage = 0
    Progress.stages = 3 + bool(a.bounce) + 2 * bool(a.compute)
    try:
        return _run(a, p)
    finally:
        Progress.end_line()
        Progress.enabled = False
        Progress.stages = 0


def _run(a: argparse.Namespace, p: Params) -> int:
    jobs, caller = load_trace(a.path)
    if not any(j.submit_t is not None for j in jobs.values()):
        # --gds 0 (NVMe passthrough) shares the wait function, so its traces
        # have gds.wait_begin / gds.wait_end but no submit or I/O events.
        print("error: this trace has no gds.submit / gds.io_done events, so there are no SSD "
              "I/Os to replay. It was recorded without --io_mode ours --gds 1 or 2 (with --gds 0 "
              "only the waits are logged). Record it again with --io_mode ours --gds 1 --trace "
              "(or --gds 2).",
              file=sys.stderr)
        return 1
    try:
        res = replay(jobs, caller, p, allow_orphans=a.allow_orphan_waits,
                     label="replay (GDS)" if a.bounce else "replay")
        bres = None
        if a.bounce:
            pb = Params(**{**vars(p), "bounce": True})
            bres = replay(jobs, caller, pb, allow_orphans=a.allow_orphan_waits,
                          label="replay (bounce)")
    except OrphanWait as e:
        Progress.end_line()
        print(f"error: {e}", file=sys.stderr)
        return 1
    bal = die_balance(jobs, p)
    comp = compute_breakdown(a.path) if a.compute else None

    if a.json:
        res["die_balance"] = bal
        if comp is not None:
            res["compute_breakdown"] = comp
        if bres is not None:
            res["bounce"] = bres
        res["params"] = vars(a)
        print(json.dumps(res))
        return 0

    print(f"trace   {a.path}")
    print(f"jobs    {res['jobs']} ({res['reads']} read, {res['writes']} write), "
          f"{res['ios']} I/Os, {res['bytes'] / 2**30:.3f} GiB, {res['waits']} waits")
    print(f"params  Q={p.q} MDTS={p.mdts // 1024} KiB c_sub={fmt_t(p.c_sub_ns)}/{p.sub_batch} I/Os "
          f"read={fmt_t(p.read_lat_ns)} write={fmt_t(p.write_lat_ns)} "
          f"dies={p.nch}x{p.nlun} page={p.page // 1024} KiB")
    if bres is None:
        print()
        print(f"{'SSD wait (exposed)':24}{fmt_t(res['ssd_wait_ns']):>14}")
        for op in ("read", "write", "other"):
            if op in res["ssd_wait_by_op"]:
                print(f"{'  ' + op:24}{fmt_t(res['ssd_wait_by_op'][op]):>14}")
        print(f"{'compute (from trace)':24}{fmt_t(res['compute_ns']):>14}")
        print(f"{'epoch time':24}{fmt_t(res['epoch_ns']):>14}")
        print(f"{'job time, mean':24}{fmt_t(res['job_ns_mean']):>14}   (job ready -> data in place)")
    else:
        print(f"bounce  one copy per I/O: {fmt_t(p.copy_ns)} + bytes / {p.copy_gbps:g} GB/s")
        print()
        print(f"{'':24}{'GDS':>14}{'bounce':>14}{'bounce - GDS':>16}")

        def row(label: str, g: float, b: float) -> None:
            print(f"{label:24}{fmt_t(g):>14}{fmt_t(b):>14}{fmt_t(b - g):>16}")

        row("SSD wait (exposed)", res["ssd_wait_ns"], bres["ssd_wait_ns"])
        for op in ("read", "write", "other"):
            if op in res["ssd_wait_by_op"]:
                row("  " + op, res["ssd_wait_by_op"][op], bres["ssd_wait_by_op"].get(op, 0.0))
        row("compute (from trace)", res["compute_ns"], bres["compute_ns"])
        row("epoch time", res["epoch_ns"], bres["epoch_ns"])
        row("job time, mean", res["job_ns_mean"], bres["job_ns_mean"])
        print(f"{'copy engine busy':24}{'':>14}"
              f"{'H2D ' + fmt_t(bres['copy_busy_ns']['h2d']):>16}"
              f"{'D2H ' + fmt_t(bres['copy_busy_ns']['d2h']):>16}")
        print("(job time: from a job being ready to its data being in place, mean over jobs)")

    print("\ndie balance (per job, all I/Os at once on idle dies, summed over jobs)")
    for op in ("read", "write"):
        b = bal[op]
        if b["jobs"]:
            print(f"  {op:5} {b['jobs']:6} jobs   page ops {b['page_ops']} "
                  f"({b['distinct_pages']} distinct, {b['page_ops'] / b['distinct_pages']:.2f}x)")
            print(f"  {'':5} busiest die {fmt_t(b['busiest_die_ns']):>12}   "
                  f"ops spread evenly {fmt_t(b['spread_ns']):>12}   "
                  f"distinct pages spread evenly {fmt_t(b['distinct_spread_ns']):>12}")
    print("\nLUN parallelism (die model" + (", GDS replay)" if bres is not None else ")"))
    for op in ("read", "write"):
        if op in res["lun"]:
            print_lun(op, res["lun"][op], p)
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
    if res["orphan_waits"]:
        print(f"\nnote: {res['orphan_waits']} wait(s) on jobs from an earlier epoch counted as complete")
    if res["overlapping_waits"]:
        print(f"\nwarning: {res['overlapping_waits']} wait(s) began inside another wait "
              "(two caller threads waiting at once); the single caller clock does not model that")
    return 0


if __name__ == "__main__":
    sys.exit(main())
