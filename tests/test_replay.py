"""scripts/replay_trace.py: die-model replay of a --trace epoch, on synthetic traces."""

import importlib.util
import json
import os
import sys

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "replay_trace.py")
_spec = importlib.util.spec_from_file_location("replay_trace", _PATH)
rt = importlib.util.module_from_spec(_spec)
sys.modules["replay_trace"] = rt   # dataclasses look the module up while it loads
_spec.loader.exec_module(rt)

PAGE = 16384
R = 40_000      # read latency, ns
W = 200_000     # write latency, ns


class TraceWriter:
    """Writes events the way grinnder/stats/trace.py does, in seq order."""

    def __init__(self, path):
        self.path = path
        self.lines = []

    def ev(self, t, ev, **args):
        self.lines.append({"seq": len(self.lines), "t_ns": t, "tid": 1, "ev": ev, "args": args})
        return self

    def save(self):
        with open(self.path, "w") as f:
            for e in self.lines:
                f.write(json.dumps(e) + "\n")
        return str(self.path)


def one_job(w, job, op, submit, start, ios, batch_t0, batch_t1, end, ios_t=None):
    """gds.* events of one job with a single batch; ios = [(dev_off, bytes)]."""
    w.ev(submit, "gds.submit", job=job, op=op)
    w.ev(start, "gds.job_start", job=job, ready_wait_ns=0)
    if ios_t is not None:
        w.ev(ios_t, "gds.ios", job=job, ios=len(ios), bytes=sum(b for _, b in ios))
    w.ev(batch_t0, "gds.batch_submit", job=job, batch=0, first_io=0, n=len(ios))
    for i, (off, nb) in enumerate(ios):
        w.ev(batch_t0 + 1, "gds.io_done", job=job, batch=0, io=i, dev_off=off, bytes=nb, ok=1)
    w.ev(batch_t1, "gds.batch_done", job=job, batch=0, done=len(ios))
    w.ev(end, "gds.job_end", job=job, ok=1)


def run(path, **kw):
    jobs, caller = rt.load_trace(path)
    allow = kw.pop("allow_orphans", False)
    batched = kw.pop("batched", False)
    return rt.replay(jobs, caller, rt.Params(**kw), allow_orphans=allow, batched=batched)


def test_measured_wait_is_replaced_by_die_time(tmp_path):
    # One 128 KiB read = pages 0..7 = 8 different dies -> 40 us on the die model.
    # The measured wait (FEMU GDS: ~490 us) must not appear anywhere.
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(1_000, "gds.submit", job=0, op="read")
    w.ev(3_000, "gds.job_start", job=0, ready_wait_ns=0)      # ready_delay = 2 us
    w.ev(4_000, "gds.batch_submit", job=0, batch=0, first_io=0, n=1)
    w.ev(10_000, "gds.wait_begin", job=0)
    w.ev(499_000, "gds.io_done", job=0, batch=0, io=0, dev_off=0, bytes=128 * 1024, ok=1)
    w.ev(500_000, "gds.batch_done", job=0, batch=0, done=1)
    w.ev(500_000, "gds.job_end", job=0, ok=1)
    w.ev(500_100, "gds.wait_end", job=0)
    w.ev(600_000, "epoch.end", epoch=1)
    res = run(w.save())

    # ready = 1 + 2 = 3 us, die end = 3 + 40 = 43 us, caller waits from 10 us.
    assert res["ssd_wait_ns"] == 33_000
    # compute: 10 us before the wait + 99.9 us after it
    assert res["compute_ns"] == 10_000 + 99_900
    assert res["epoch_ns"] == 43_000 + 99_900


def test_pages_on_one_die_serialize(tmp_path):
    # Pages 0, 64, 128, ... all map to die 0 (64 dies, channel first).
    ios = [(k * 64 * PAGE, PAGE) for k in range(8)]
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=ios, batch_t0=1, batch_t1=10, end=10)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(20, "gds.wait_end", job=0)
    res = run(w.save())
    assert res["ssd_wait_ns"] == 8 * R


def test_die_mapping_matches_host_ftl():
    p = rt.Params()
    assert [rt.die(pg, p) for pg in range(9)] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert rt.die(63, p) == 63 and rt.die(64, p) == 0
    # a read that ends inside a page still touches that page
    assert list(rt.pages(rt.Io(0, PAGE // 2, PAGE), PAGE)) == [0, 1]


def test_queue_depth_delays_ios_when_full():
    ios = [rt.Io(0, 0, PAGE, "read"), rt.Io(1, PAGE, PAGE, "read")]   # dies 0 and 1
    assert rt.DieModel(rt.Params()).run(ios, 0.0, q=2, c_sub=0.0) == R
    assert rt.DieModel(rt.Params()).run(ios, 0.0, q=1, c_sub=0.0) == 2 * R
    # submission cost: the second I/O arrives 5 us later
    assert rt.DieModel(rt.Params()).run(ios, 0.0, q=2, c_sub=5_000.0) == R + 5_000


def test_jobs_hold_the_ssd_one_at_a_time(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE)], batch_t0=1, batch_t1=2, end=2)
    one_job(w, 1, "read", submit=0, start=0, ios=[(PAGE, PAGE)], batch_t0=3, batch_t1=4, end=4)
    w.ev(0, "gds.wait_begin", job=1)
    w.ev(10, "gds.wait_end", job=1)
    res = run(w.save())
    # different dies, but job 1 waits for job 0 to release the SSD
    assert res["ssd_wait_ns"] == 2 * R


def test_write_uses_program_latency_and_pre(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "write", submit=0, start=1_000, ios_t=4_000, ios=[(0, 128 * 1024)],
            batch_t0=5_000, batch_t1=9_000, end=9_500)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10_000, "gds.wait_end", job=0)
    res = run(w.save())
    # ready = 1 us, enq = ready + pre (3 us) = 4 us, 8 dies in parallel: + 200 us.
    # batch_done -> job_end (cuFileBatchIODestroy) is cuFile time: not added.
    assert res["ssd_wait_ns"] == 4_000 + W


def test_read_tail_copy_counts_but_cufile_destroy_does_not(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(0, "gds.submit", job=0, op="read")
    w.ev(0, "gds.job_start", job=0, ready_wait_ns=0)
    w.ev(1, "gds.batch_submit", job=0, batch=0, first_io=0, n=1)
    w.ev(2, "gds.io_done", job=0, batch=0, io=0, dev_off=0, bytes=PAGE, ok=1)
    w.ev(10, "gds.batch_done", job=0, batch=0, done=1)
    w.ev(5_010, "gds.tail_copy", job=0, n=1)        # 5 us of (slow) Destroy before it
    w.ev(7_010, "gds.job_end", job=0, ok=1)         # tail copy: 2 us
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(8_000, "gds.wait_end", job=0)
    res = run(w.save())
    assert res["ssd_wait_ns"] == R + 2_000


def test_batched_waits_for_each_batch(tmp_path):
    # batch 0 on die 0, batch 1 on die 1: in parallel all at once, serial when batched
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(0, "gds.submit", job=0, op="read")
    w.ev(0, "gds.job_start", job=0, ready_wait_ns=0)
    for b, off in ((0, 0), (1, PAGE)):
        w.ev(10 * b + 1, "gds.batch_submit", job=0, batch=b, first_io=b, n=1)
        w.ev(10 * b + 2, "gds.io_done", job=0, batch=b, io=b, dev_off=off, bytes=PAGE, ok=1)
        w.ev(10 * b + 3, "gds.batch_done", job=0, batch=b, done=1)
    w.ev(13, "gds.job_end", job=0, ok=1)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(20, "gds.wait_end", job=0)
    path = w.save()
    jobs, caller = rt.load_trace(path)
    allin = rt.replay(jobs, caller, rt.Params())
    base = rt.replay(jobs, caller, rt.Params(), batched=True)   # same jobs, replayed again
    assert allin["ssd_wait_ns"] == R
    assert base["ssd_wait_ns"] == 2 * R
    assert allin["ssd_wait_by_op"] == {"read": R}
    assert allin["compute_ns"] == base["compute_ns"]


def test_die_balance_counts_repeated_pages_and_busiest_die():
    job = rt.Job(0, op="read")
    job.batch(0).ios = [rt.Io(0, 0, 4096), rt.Io(1, 8192, 4096),   # same page 0 twice
                        rt.Io(2, 64 * PAGE, PAGE)]                    # page 64: also die 0
    rt.derive({0: job})
    b = rt.die_balance({0: job}, rt.Params())["read"]
    assert (b["jobs"], b["page_ops"], b["distinct_pages"]) == (1, 3, 2)
    assert b["busiest_die_ns"] == 3 * R      # all three ops on die 0
    assert b["spread_ns"] == R               # 3 ops over 64 dies: one round
    assert b["distinct_spread_ns"] == R


def test_io_order_restored_from_completion_order():
    job = rt.Job(0, op="read")
    b = job.batch(0)
    b.ios = [rt.Io(2, 2 * PAGE, PAGE), rt.Io(0, 0, PAGE), rt.Io(1, PAGE, PAGE)]
    rt.derive({0: job})
    assert [io.io for io in rt.all_ios(job, rt.Params())] == [0, 1, 2]


def test_mdts_split_keeps_pages():
    ios = [rt.Io(0, 0, 128 * 1024, "read")]
    out = rt.split_to_mdts(ios, 32 * 1024)
    assert [(io.dev_off, io.bytes) for io in out] == [(k * 32 * 1024, 32 * 1024) for k in range(4)]
    assert rt.split_to_mdts(ios, 128 * 1024) is ios


def test_orphan_wait(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(100, "gds.submit", job=1, op="read")    # makes it a --gds 1 trace
    w.ev(100, "gds.wait_begin", job=7)           # job 7: submitted in an earlier epoch
    w.ev(600, "gds.wait_end", job=7)
    w.ev(1_000, "epoch.end", epoch=1)
    path = w.save()
    with pytest.raises(rt.OrphanWait):
        run(path)
    res = run(path, allow_orphans=True)
    assert res["orphan_waits"] == 1
    assert res["ssd_wait_ns"] == 0               # counted as complete, measured wait dropped
    assert res["epoch_ns"] == 1_000 - 500


def test_gds0_trace_is_rejected_with_a_clear_message(tmp_path, capsys):
    # --gds 0 logs only the shared waits: no submit, no I/O events
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(100, "gds.wait_begin", job=0)
    w.ev(600, "gds.wait_end", job=0)
    w.ev(1_000, "epoch.end", epoch=1)
    assert rt.main([w.save()]) == 1
    assert "--gds 1" in capsys.readouterr().err


def test_cli_json(tmp_path, capsys):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE)], batch_t0=1, batch_t1=2, end=2)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10, "gds.wait_end", job=0)
    w.ev(20, "epoch.end", epoch=1)
    assert rt.main([w.save(), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ssd_wait_ns"] == R
    assert out["batched"]["ssd_wait_ns"] == R
    assert out["die_balance"]["read"]["page_ops"] == 1
