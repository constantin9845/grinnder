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
    return rt.replay(jobs, caller, rt.Params(**kw), allow_orphans=allow)


def test_striped_read_replaces_the_measured_wait(tmp_path):
    # One 128 KiB read = pages 0..7 = 8 different dies -> 40 us on the die model.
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
    assert res["replay_wait_ns"] == 33_000
    assert res["measured_wait_ns"] == 490_100
    assert res["measured_epoch_ns"] == 600_000
    # 43 us at wait_end, then 600 - 500.1 us of measured compute after it
    assert res["replay_epoch_ns"] == 43_000 + 99_900


def test_pages_on_one_die_serialize(tmp_path):
    # Pages 0, 64, 128, ... all map to die 0 (64 dies, channel first).
    ios = [(k * 64 * PAGE, PAGE) for k in range(8)]
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=ios, batch_t0=1, batch_t1=10, end=10)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(20, "gds.wait_end", job=0)
    res = run(w.save())
    assert res["replay_wait_ns"] == 8 * R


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


def test_jobs_hold_the_ssd_one_at_a_time_and_dies_keep_state(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE)], batch_t0=1, batch_t1=2, end=2)
    one_job(w, 1, "read", submit=0, start=0, ios=[(PAGE, PAGE)], batch_t0=3, batch_t1=4, end=4)
    w.ev(0, "gds.wait_begin", job=1)
    w.ev(10, "gds.wait_end", job=1)
    res = run(w.save())
    # different dies, but job 1 waits for job 0 to release the SSD
    assert res["replay_wait_ns"] == 2 * R


def test_write_uses_program_latency_and_pre(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "write", submit=0, start=1_000, ios_t=4_000, ios=[(0, 128 * 1024)],
            batch_t0=5_000, batch_t1=9_000, end=9_000)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10_000, "gds.wait_end", job=0)
    res = run(w.save())
    # ready = 1 us, enq = ready + pre (3 us) = 4 us, 8 dies in parallel: + 200 us
    assert res["replay_wait_ns"] == 4_000 + W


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
    w.ev(100, "gds.wait_begin", job=7)    # submitted in an earlier epoch
    w.ev(600, "gds.wait_end", job=7)
    w.ev(1_000, "epoch.end", epoch=1)
    path = w.save()
    with pytest.raises(rt.OrphanWait):
        run(path)
    res = run(path, allow_orphans=True)
    assert res["orphan_waits"] == 1
    assert res["replay_wait_ns"] == 500
    assert res["replay_epoch_ns"] == 1_000


def test_check_batches_and_submit_cost():
    job = rt.Job(0, op="read")
    b0, b1 = job.batch(0), job.batch(1)
    b0.t0, b0.t1 = 0, 100_000
    b0.ios = [rt.Io(0, 0, 128 * 1024)]                  # predicted 40 us
    b1.t0, b1.t1 = 102_000, 202_000                     # gap 2 us for 2 I/Os
    b1.ios = [rt.Io(1, 0, PAGE), rt.Io(2, 64 * PAGE, PAGE)]   # same die: predicted 80 us
    rt.derive({0: job})
    chk = rt.check_batches({0: job}, rt.Params())
    assert chk["read"]["batches"] == 2
    assert chk["read"]["predicted_ns"] == R + 2 * R
    assert chk["read"]["measured_ns"] == 200_000
    assert chk["c_sub_median_ns"] == 1_000


def test_cli_json(tmp_path, capsys):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE)], batch_t0=1, batch_t1=2, end=2)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10, "gds.wait_end", job=0)
    w.ev(20, "epoch.end", epoch=1)
    assert rt.main([w.save(), "--json", "--check-batches"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["replay_wait_ns"] == R
    assert out["check_batches"]["read"]["batches"] == 1
