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
    # one submit call per I/O, 5 us each: the I/Os reach the SSD at 5 and 10 us
    assert rt.DieModel(rt.Params(sub_batch=1)).run(ios, 0.0, q=2, c_sub=5_000.0) == R + 10_000
    # both in one call: they arrive together after it
    assert rt.DieModel(rt.Params(sub_batch=2)).run(ios, 0.0, q=2, c_sub=5_000.0) == R + 5_000


def test_submit_calls_cover_sub_batch_ios_each():
    # 3 I/Os on dies 0..2, 2 per call of 5 us: arrive at 5, 5, 10 us
    ios = [rt.Io(k, k * PAGE, PAGE, "read") for k in range(3)]
    done = []
    rt.DieModel(rt.Params(sub_batch=2)).run(ios, 0.0, q=8, c_sub=5_000.0, done=done)
    assert done == [R + 5_000, R + 5_000, R + 10_000]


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


def test_lun_stats_reads_queued_on_one_lun(tmp_path):
    # 8 one-page reads, all on die 0: latencies R, 2R, ..., 8R
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(k * 64 * PAGE, PAGE) for k in range(8)],
            batch_t0=1, batch_t1=10, end=10)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(20, "gds.wait_end", job=0)
    lun = run(w.save())["lun"]
    assert set(lun) == {"read"}
    s = lun["read"]
    assert s["pages_per_lun"] == [8] + [0] * 63
    assert (s["cmds"], s["pages_per_cmd"], s["luns_per_cmd"], s["fanout_eff"]) == (8, 1, 1, 1)
    assert (s["worst_lun_depth"], s["ideal_depth"], s["above_ideal_frac"]) == (1, 1, 0)
    assert (s["service_ns"], s["self_conflict_ns"], s["other_io_ns"]) == (R, 0, 3.5 * R)
    assert s["luns_busy_while_active"] == 1
    assert s["utilization"] == 1 / 64        # epoch = 8R, one LUN busy throughout
    assert s["in_flight"] == 4.5             # (1 + ... + 8) R / 8R


def test_lun_stats_one_command_wider_than_the_ssd():
    # 8 pages on 4 LUNs: two per LUN, which is also the best possible
    p = rt.Params(nch=2, nlun=2)
    m = rt.DieModel(p)
    assert m.run([rt.Io(0, 0, 8 * PAGE, "read")], 0.0, q=8, c_sub=0.0) == 2 * R
    s = m.stats["read"].summary(p, elapsed_ns=4 * R)
    assert s["pages_per_lun"] == [2] * 4
    assert (s["luns_per_cmd"], s["fanout_eff"]) == (4, 1)
    assert (s["worst_lun_depth"], s["ideal_depth"], s["above_ideal_frac"]) == (2, 2, 0)
    assert (s["service_ns"], s["self_conflict_ns"], s["other_io_ns"]) == (R, R, 0)
    assert s["luns_busy_while_active"] == 4
    assert s["utilization"] == 0.5           # busy for half of the elapsed time


def test_cli_prints_lun_parallelism(tmp_path, capsys):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, 2 * PAGE)], batch_t0=1, batch_t1=2, end=2)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10, "gds.wait_end", job=0)
    assert rt.main([w.save(), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "Read balance (LUN) : min 0 (ch2/lun0), max 1 (ch0/lun0), mean 0.0, max/mean 32.00" in out
    assert "Reads per channel  : 1 1 0 0 0 0 0 0" in out
    assert "Read parallelism   : 2.00 pages/cmd on 2.00 LUNs/cmd (fan-out eff 100.0%)" in out
    assert "  latency split    : service 40.00 + self-conflict 0.00 + other I/O 0.00 us avg " \
           "(100.0/0.0/0.0%)" in out
    assert "  LUN concurrency  : 2.00 of 64 LUNs busy on avg while reading (utilization 3.1%)" in out
    assert "  host in flight   : 1.00 reads on avg (Little's law)" in out
    assert "Write balance" not in out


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


def test_compute_breakdown_by_timer_and_phase(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(0, "phase", phase="forward")
    w.ev(0, "begin", key="A")
    w.ev(5, "job", job=0, what="gather", target_rows=3, boundary_rows=2)
    w.ev(10, "begin", key="B")
    w.ev(15, "gds.io_done", job=0, batch=0, io=0, dev_off=0, bytes=PAGE, ok=1)  # worker: ignored
    w.ev(30, "end", key="B")
    w.ev(40, "gds.wait_begin", job=0)
    w.ev(100, "gds.wait_end", job=0)          # 60 ns inside the wait: not compute
    w.ev(120, "end", key="A")
    w.ev(120, "phase", phase="backward")
    w.ev(150, "epoch.end", epoch=1)
    c = rt.compute_breakdown(w.save())
    assert c["total_ns"] == 90
    assert c["by_timer"] == {"A": 40, "B": 20, "(no timer)": 30}
    assert c["by_phase"] == {"forward": 60, "backward": 30}
    assert c["calls"] == {"A": 1, "B": 1}
    assert [(x["ns"], x["timer"], x["phase"]) for x in c["longest"][:3]] == [
        (30, "(no timer)", "backward"), (20, "A", "forward"), (20, "B", "forward")]
    assert c["rows_translated"] == 5


COPY = 1_000 + PAGE / 16.0     # bounce copy of one page: --copy-ns 1000, --copy-gbps 16


def test_bounce_read_copies_each_io_once_it_completes(tmp_path):
    # Pages 0 and 64 are both on die 0: the I/Os finish at R and 2R. The first
    # copy runs while the second I/O is still on the die.
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE), (64 * PAGE, PAGE)],
            batch_t0=1, batch_t1=10, end=10)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(20, "gds.wait_end", job=0)
    path = w.save()
    gds = run(path, copy_ns=1_000, copy_gbps=16.0)
    bounce = run(path, bounce=True, copy_ns=1_000, copy_gbps=16.0)
    assert gds["ssd_wait_ns"] == 2 * R
    assert gds["copy_busy_ns"] == {"h2d": 0.0, "d2h": 0.0}
    assert bounce["ssd_wait_ns"] == 2 * R + COPY
    assert bounce["job_ns_mean"] == 2 * R + COPY
    assert bounce["copy_busy_ns"] == {"h2d": 2 * COPY, "d2h": 0.0}


def test_bounce_write_copies_to_the_host_before_the_program(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "write", submit=0, start=1_000, ios_t=4_000, ios=[(0, PAGE)],
            batch_t0=5_000, batch_t1=9_000, end=9_500)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10_000, "gds.wait_end", job=0)
    path = w.save()
    assert run(path)["ssd_wait_ns"] == 4_000 + W
    bounce = run(path, bounce=True, copy_ns=1_000, copy_gbps=16.0)
    # enq = 4 us, GPU -> host copy, then the program
    assert bounce["ssd_wait_ns"] == 4_000 + COPY + W
    assert bounce["copy_busy_ns"] == {"h2d": 0.0, "d2h": COPY}


def test_bounce_copies_once_per_io_not_per_mdts_piece():
    p = rt.Params(bounce=True, copy_ns=1_000, copy_gbps=16.0, mdts=PAGE)
    job = rt.Job(0, op="read")
    job.batch(0).ios.append(rt.Io(0, 0, 4 * PAGE, "read"))     # 4 pieces, dies 0..3
    sim = rt.Simulator({0: job}, p)
    sim.submit(job, 0.0)
    assert sim.finish(job) == R + 1_000 + 4 * PAGE / 16.0


def test_cli_bounce_side_by_side(tmp_path, capsys):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE)], batch_t0=1, batch_t1=2, end=2)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10, "gds.wait_end", job=0)
    w.ev(20, "epoch.end", epoch=1)
    path = w.save()
    args = [path, "--bounce", "--copy-ns", "1000", "--copy-gbps", "16"]
    assert rt.main(args) == 0
    assert "bounce - GDS" in capsys.readouterr().out
    assert rt.main(args + ["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ssd_wait_ns"] == R
    assert out["bounce"]["ssd_wait_ns"] == R + COPY
    assert rt.main([path, "--bounce", "--copy-gbps", "0"]) == 1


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
    assert out["die_balance"]["read"]["page_ops"] == 1


def test_progress_on_stderr_quiet_and_off_for_library_calls(tmp_path, capsys):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    one_job(w, 0, "read", submit=0, start=0, ios=[(0, PAGE)], batch_t0=1, batch_t1=2, end=2)
    w.ev(0, "gds.wait_begin", job=0)
    w.ev(10, "gds.wait_end", job=0)
    w.ev(20, "epoch.end", epoch=1)
    path = w.save()
    assert rt.main([path, "--bounce", "--compute", "--json"]) == 0
    cap = capsys.readouterr()
    json.loads(cap.out)                          # stdout stays pure JSON
    stages = [l.strip("\r").split("  ")[0] for l in cap.err.splitlines() if "done in" in l]
    assert stages == ["[1/7] load trace", "[2/7] gradient I/O", "[3/7] replay (GDS)",
                      "[4/7] replay (bounce)", "[5/7] die balance",
                      "[6/7] compute: read trace", "[7/7] compute: walk events"]
    assert rt.main([path, "--quiet"]) == 0
    assert capsys.readouterr().err == ""
    run(path)                                    # library use: no progress
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# io_mode=base
# ---------------------------------------------------------------------------

def file_io(w, io, op, t, t_submitted, wait_t, wait_end, file="a.pt", offset=0, nbytes=PAGE, busy=0):
    """file.* events of one read/write that is submitted and then waited for."""
    w.ev(t, "file.submit", io=io, op=op, file=file, offset=offset, bytes=nbytes, gpu_busy=busy)
    w.ev(t_submitted, "file.submit_end", io=io)
    w.ev(wait_t, "file.wait_begin", io=io)
    w.ev(wait_end, "file.wait_end", io=io)


def test_base_measured_io_is_replaced_by_die_time(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    # measured: 100 us in the submit call, 300 us in the wait
    file_io(w, 0, "read", t=10_000, t_submitted=110_000, wait_t=115_000, wait_end=415_000,
            nbytes=128 * 1024)
    w.ev(500_000, "epoch.end", epoch=1)
    res = run(w.save())
    assert res["io_mode"] == "base"
    assert res["compute_ns"] == 10_000 + 5_000 + 85_000
    assert res["ssd_wait_ns"] == R - 5_000             # 5 us of the read ran behind the caller
    assert res["ssd_wait_by_op"] == {"read": R - 5_000}
    assert res["epoch_ns"] == 10_000 + R + 85_000


def test_base_file_ios_overlap_without_a_lock(tmp_path):
    # Two files on different dies, both submitted before the first wait.
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    for io in (0, 1):
        w.ev(0, "file.submit", io=io, op="read", file=f"{io}.pt", offset=0, bytes=PAGE, gpu_busy=0)
        w.ev(0, "file.submit_end", io=io)
    for io in (0, 1):
        w.ev(0, "file.wait_begin", io=io)
        w.ev(0, "file.wait_end", io=io)
    w.ev(0, "epoch.end", epoch=1)
    res = run(w.save())
    assert res["ssd_wait_ns"] == R
    assert res["lun"]["read"]["luns_busy_while_active"] == 2


def test_base_submit_blocks_while_the_ring_is_full(monkeypatch):
    monkeypatch.setattr(rt, "FILE_DEPTH", 1)
    monkeypatch.setattr(rt, "FILE_REQ_BYTES", PAGE)
    job = rt.Job(0, op="read", file=True)
    job.batch(0).ios = rt.file_requests(0, 3 * PAGE)    # 3 requests on dies 0..2
    rt.derive({0: job})
    sim = rt.FileSimulator({0: job}, rt.Params())
    assert sim.submit_file(job, 0.0) == 2 * R           # the third request gets its slot
    assert job.end == 3 * R


def test_base_requests_of_a_file():
    assert [(r.dev_off, r.bytes) for r in rt.file_requests(PAGE, (8 << 20) + 4096 + 10)] == [
        (PAGE, 8 << 20), (PAGE + (8 << 20), 4096), (PAGE + (8 << 20) + 4096, 4096)]
    assert rt.file_requests(0, 0) == []


def test_base_rewritten_file_gets_fresh_pages(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    file_io(w, 0, "write", 0, 0, 0, 0, offset=0, nbytes=8192)
    file_io(w, 1, "write", 0, 0, 0, 0, offset=8192, nbytes=8192)     # same file, next chunk
    file_io(w, 2, "write", 0, 0, 0, 0, offset=0, nbytes=8192)        # replaces it
    file_io(w, 3, "read", 0, 0, 0, 0, offset=8192, nbytes=8192)
    jobs, _ = rt.load_trace(w.save())
    assert [jobs[i].batch(0).ios[0].dev_off for i in range(4)] == [
        0, 8192, rt.FILE_ALIGN, rt.FILE_ALIGN + 8192]


def _write_over_copy(tmp_path, copy_done):
    """A gather (300 us) launched right before a slow measured write (900 us)."""
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(0, "copy.submit", copy=5, queue=0, holds=1, stream=7, bytes=PAGE)
    w.ev(0, "file.submit", io=0, op="write", file="a.pt", offset=0, bytes=PAGE, gpu_busy=0)
    w.ev(0, "file.submit_end", io=0)
    w.ev(0, "file.wait_begin", io=0)
    if copy_done:
        w.ev(300_000, "copy.done", copy=5)
    w.ev(900_000, "file.wait_end", io=0)
    w.ev(910_000, "copy.wait_begin", stream=7)
    w.ev(910_000, "copy.synced", copy=5)
    w.ev(912_000, "copy.wait_end")
    w.ev(912_000, "epoch.end", epoch=1)
    return w.save()


def test_base_copy_hidden_by_the_slow_ssd_is_exposed(tmp_path):
    path = _write_over_copy(tmp_path, copy_done=True)
    res = run(path)
    # The write takes 200 us now, so the 300 us copy is no longer covered.
    assert res["ssd_wait_ns"] == W
    assert res["copy_wait_ns"] == 300_000 - W - 10_000
    assert res["compute_ns"] == 10_000 + 2_000         # the measured wait was not the copy
    assert res["epoch_ns"] == 300_000 + 2_000
    jobs, caller = rt.load_trace(path)
    assert rt.compute_breakdown(path, caller)["total_ns"] == res["compute_ns"]


def test_base_copy_of_unknown_length_keeps_the_measured_wait(tmp_path):
    res = run(_write_over_copy(tmp_path, copy_done=False))
    assert res["copy_wait_ns"] == 0
    assert res["epoch_ns"] == W + 10_000 + 2_000


def test_base_wait_after_the_copy_counts_as_compute(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    file_io(w, 0, "read", 0, 0, 0, 0)
    w.ev(0, "copy.submit", copy=0, queue=1, holds=1, stream=3, bytes=PAGE)
    w.ev(1_000, "copy.wait_begin", stream=3)
    w.ev(50_000, "copy.done", copy=0)
    w.ev(50_000, "copy.synced", copy=0)
    w.ev(70_000, "copy.wait_end")                       # 20 us more on the stream
    w.ev(70_000, "epoch.end", epoch=1)
    res = run(w.save())
    assert (res["copy_wait_ns"], res["compute_ns"]) == (49_000, 1_000 + 20_000)
    assert res["epoch_ns"] == R + 70_000


def test_base_pool_wait_for_an_upload_only_waits_until_it_starts(tmp_path):
    # gather (100 us) then upload (50 us) in the H2D pool. The pool wait returns
    # once the upload is on its stream; the stream wait covers the copy itself.
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    file_io(w, 0, "read", 0, 0, 0, 0)
    w.ev(0, "copy.submit", copy=0, queue=0, holds=1, stream=1, bytes=PAGE)
    w.ev(0, "copy.submit", copy=1, queue=0, holds=0, stream=2, bytes=PAGE)
    w.ev(100_000, "copy.done", copy=0)
    w.ev(150_000, "copy.done", copy=1)
    w.ev(200_000, "copy.wait_begin")
    w.ev(200_000, "copy.synced", copy=1)
    w.ev(200_000, "copy.wait_end")
    w.ev(200_000, "copy.wait_begin", stream=2)
    w.ev(200_000, "copy.wait_end")
    w.ev(200_000, "epoch.end", epoch=1)
    jobs, caller = rt.load_trace(w.save())
    waits = [x for _, _, ev, x in caller if ev == "copy.wait_begin"]
    assert [([c.id for c in x.copies], [c.id for c in x.queued]) for x in waits] == [
        ([], [1]), ([1], [])]
    c = waits[1].copies[0]
    assert (c.start_t, c.cost) == (100_000, 50_000)


def test_base_staging_copy_uses_its_gpu_time(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    w.ev(0, "copy.submit", copy="s0", queue="staging", holds=1, bytes=PAGE)
    file_io(w, 0, "read", 0, 0, 0, 500_000)
    w.ev(500_000, "copy.wait_begin", copies=["s0"])
    w.ev(500_000, "copy.wait_end")
    w.ev(500_000, "copy.time", copy="s0", ns=60_000)
    w.ev(500_000, "epoch.end", epoch=1)
    res = run(w.save())
    assert (res["ssd_wait_ns"], res["copy_wait_ns"], res["epoch_ns"]) == (R, 20_000, 60_000)


def test_base_bound_for_kernels_behind_the_ssd(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    file_io(w, 0, "read", 0, 10_000, 10_000, 510_000, busy=1)
    w.ev(510_000, "epoch.end", epoch=1)
    # 510 us measured, 40 us modeled
    assert run(w.save())["kernels_hidden_max_ns"] == 510_000 - R


def test_cli_base(tmp_path, capsys):
    path = _write_over_copy(tmp_path, copy_done=True)
    assert rt.main([path, "--quiet", "--compute"]) == 0
    out = capsys.readouterr().out
    assert "mode    base" in out and "copy wait (exposed)" in out
    assert "Rebuild the C++ extension" not in out
    assert rt.main([path, "--quiet", "--bounce"]) == 1

    w = TraceWriter(tmp_path / "old.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    file_io(w, 0, "read", 0, 0, 0, 100)
    assert rt.main([w.save(), "--quiet"]) == 0
    assert "Rebuild the C++ extension" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# --ssd-dram: hot gradient rows summed in the SSD
# ---------------------------------------------------------------------------

ROW = 4096      # 4 gradient rows per page


def grad_job(w, job, what, ios, wait=True, **args):
    """A gradient job submitted at 0, waited for right away."""
    op = "write" if what.startswith("write") else "read"
    one_job(w, job, op, submit=0, start=0, ios=ios, batch_t0=0, batch_t1=0, end=0,
            ios_t=0 if op == "write" else None)
    w.ev(0, "job", job=job, what=what, **args)
    if wait:
        w.ev(0, "gds.wait_begin", job=job)
        w.ev(0, "gds.wait_end", job=job)


def test_parse_size():
    assert rt.parse_size("512MB") == rt.parse_size("0.5g") == rt.parse_size("0.5") == 2**29
    assert rt.parse_size("1.5GiB") == 3 * 2**29
    for bad in ("", "abc", "-1GB", "1XB", "512B"):
        with pytest.raises(ValueError):
            rt.parse_size(bad)


# p1 needs rows 1, 5 of p0; p2 needs row 5 of p0 and row 0 of p1.
# k: row 5 of p0 = 2, row 1 of p0 = 1, row 0 of p1 = 1
def _small_graph():
    np = pytest.importorskip("numpy")
    return [8, 4, 4], [[None, None, None],
                       [np.array([5, 1]), None, None],
                       [np.array([5]), np.array([0]), None]]


def test_hot_rows_cutoff_follows_the_size():
    sizes, bounds = _small_graph()
    assert rt.choose_hot_rows(sizes, bounds, 0)["cutoff"] is None
    for n in (1, 2):                             # k >= 1 needs 3 rows
        h = rt.choose_hot_rows(sizes, bounds, n)
        assert (h["cutoff"], h["rows"], h["copies"], h["all_copies"]) == (2, 1, 2, 4)
    assert h["hot"] == [[1, 1, 1], [0, 0, 0], [0, 0, 0]]
    assert h["cold"] == [[7, 1, 0], [0, 4, 1], [0, 0, 4]]
    h = rt.choose_hot_rows(sizes, bounds, 3)
    assert (h["cutoff"], h["rows"], h["copies"]) == (1, 3, 4)
    assert rt.choose_hot_rows(sizes, bounds, 10**6)["rows"] == 3    # k = 0 never cached


def test_hot_rows_leave_the_flash_and_the_rest_is_packed(tmp_path):
    sizes, bounds = _small_graph()
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    # from0 = 8 own rows; from1 = 4 own + 2 of p0; from2 = 4 own + 1 of p0 + 1 of p1.
    # from1 is split on the device: pages 10 and 20.
    grad_job(w, 0, "write.gradient", [(0, 2 * PAGE)], file="grad_l1_from0", bytes=8 * ROW)
    grad_job(w, 1, "write.gradient", [(10 * PAGE, PAGE), (20 * PAGE, PAGE)],
             file="grad_l1_from1", bytes=6 * ROW)
    grad_job(w, 2, "write.gradient", [(30 * PAGE, 2 * PAGE)], file="grad_l1_from2", bytes=6 * ROW)
    grad_job(w, 3, "gradient.own", [(0, 8 * ROW)], pid=0, file="grad_l1_from0", rows=8)
    grad_job(w, 4, "gradient.others", [(20 * PAGE, 2 * ROW), (31 * PAGE, ROW)], pid=0,
             files=["grad_l1_from1", "grad_l1_from2"], rows=3)
    grad_job(w, 5, "gradient.others", [(31 * PAGE + ROW, ROW)], pid=1,
             files=["grad_l1_from2"], rows=1)
    jobs, _ = rt.load_trace(w.save())
    new, info = rt.cache_hot_rows(jobs, sizes, bounds, ROW, PAGE)      # room for one row
    assert (info["cutoff"], info["row_bytes"], info["layer_sets"]) == (2, ROW, 1)

    def ios(j):
        return [(io.dev_off, io.bytes) for io in new[j].batch(0).ios]

    assert ios(0) == [(0, 2 * PAGE)]                        # 7 rows left
    assert ios(1) == [(10 * PAGE, PAGE), (20 * PAGE, PAGE)]  # 5 rows left
    assert ios(2) == [(30 * PAGE, 2 * PAGE)]
    assert ios(3) == [(0, 7 * ROW)]
    assert ios(4) == [(20 * PAGE, ROW)]                     # row 1 from p1, nothing from p2
    assert ios(5) == [(31 * PAGE, ROW)]                     # moved up by the row left out
    # an add reads and writes the row; the owner reads one sum
    assert [new[j].dram_bytes for j in range(6)] == [2 * ROW] * 3 + [ROW, 0, 0]
    assert info["dram_rows"] == {"add": 3, "read": 1}
    assert [io.bytes for io in jobs[3].batch(0).ios] == [8 * ROW]     # input unchanged


def _two_partitions(tmp_path, layers=1):
    """p1 needs all 4 rows of p0. from1's two pages are on the same die."""
    torch = pytest.importorskip("torch")
    pt = tmp_path / "parts.pt"
    torch.save({"partition_sizes": [4, 4],
                "boundaries": [[None, None], [torch.arange(4), None]]}, pt)
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    for l in range(layers):
        f = f"grad_l{l + 1}_from1"
        grad_job(w, 2 * l, "write.gradient", [(0, PAGE), (64 * PAGE, PAGE)], file=f, bytes=8 * ROW)
        grad_job(w, 2 * l + 1, "gradient.others", [(64 * PAGE, PAGE)], pid=0, files=[f], rows=4)
    w.ev(0, "epoch.end", epoch=1)
    return w.save(), str(pt)


def test_ssd_dram_replay_times(tmp_path):
    path, pt = _two_partitions(tmp_path)
    jobs, caller = rt.load_trace(path)
    new, _ = rt.cache_hot_rows(jobs, *rt.load_partitions(pt), 4 * ROW, PAGE)
    assert rt.replay(jobs, caller, rt.Params())["ssd_wait_ns"] == 2 * W + R
    assert rt.replay(new, caller, rt.Params())["ssd_wait_ns"] == W      # only p1's own page
    # 4 adds = 8 row accesses at 0.1 GB/s take longer than the page program
    slow = rt.replay(new, caller, rt.Params(ssd_dram_gbps=0.1))
    assert slow["ssd_wait_ns"] == slow["ssd_dram_busy_ns"] == 8 * ROW / 0.1


def test_ssd_dram_holds_two_layers(tmp_path):
    path, pt = _two_partitions(tmp_path, layers=2)
    jobs, _ = rt.load_trace(path)
    parts = rt.load_partitions(pt)
    assert rt.cache_hot_rows(jobs, *parts, 8 * ROW, PAGE)[1]["layer_sets"] == 2
    with pytest.raises(rt.HotRowError, match="too small"):
        rt.cache_hot_rows(jobs, *parts, 8 * ROW - 1, PAGE)


def test_ssd_dram_wrong_partition_cache_or_mode(tmp_path):
    path, pt = _two_partitions(tmp_path)
    jobs, _ = rt.load_trace(path)
    sizes, bounds = rt.load_partitions(pt)
    with pytest.raises(rt.HotRowError, match="does not match"):
        rt.cache_hot_rows(jobs, [4, 5], bounds, 2**20, PAGE)
    jobs[0].grad["what"] = "write.gradient.rows"
    with pytest.raises(rt.HotRowError, match="grad_dedup"):
        rt.cache_hot_rows(jobs, sizes, bounds, 2**20, PAGE)


def test_cli_ssd_dram(tmp_path, capsys):
    path, pt = _two_partitions(tmp_path)
    args = [path, "--ssd-dram", "1MB", "--partition-cache", pt]
    assert rt.main(args) == 0
    cap = capsys.readouterr()
    assert "gradient rows with k >= 1: 4 of 8 rows (50.0%), 100.0% of the copies" in cap.out
    assert "flash page writes" in cap.out and "difference" in cap.out
    stages = [l.strip("\r").split("  ")[0] for l in cap.err.splitlines() if "done in" in l]
    assert stages == ["[1/7] load trace", "[2/7] partition cache", "[3/7] gradient I/O",
                      "[4/7] gradient I/O", "[5/7] replay (flash only)",
                      "[6/7] replay (SSD DRAM)", "[7/7] die balance"]
    assert rt.main(args + ["--json", "--quiet"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["ssd_wait_ns"], out["ssd_dram"]["ssd_wait_ns"]) == (2 * W + R, W)
    assert out["ssd_dram"]["hot_rows"]["flash_bytes"] == {"write": [2 * PAGE, PAGE],
                                                          "read": [PAGE, 0]}
    assert rt.main(args[:3]) == 1                              # no partition cache
    assert rt.main(args + ["--bounce"]) == 1
    assert rt.main([path, "--ssd-dram", "lots", "--partition-cache", pt]) == 1


def test_gradient_io_counts_commands_and_pages(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    # 256 KiB write = 2 commands at the 128 KiB MDTS, 16 pages programmed
    grad_job(w, 0, "write.gradient", [(0, 16 * PAGE)], file="grad_l1_from0", bytes=16 * PAGE)
    # a read inside one page and one across two pages: 2 commands, 3 pages read
    grad_job(w, 1, "gradient.others", [(0, ROW), (PAGE - ROW, 2 * ROW)], pid=1,
             files=["grad_l1_from0"], rows=3)
    one_job(w, 2, "read", submit=0, start=0, ios=[(100 * PAGE, PAGE)],   # not a gradient
            batch_t0=0, batch_t1=0, end=0)
    w.ev(0, "epoch.end", epoch=1)
    jobs, _ = rt.load_trace(w.save())
    g = rt.grad_io(jobs, rt.Params())
    assert g["by_kind"] == {
        "write.gradient": {"jobs": 1, "commands": 2, "pages_read": 0, "pages_programmed": 16},
        "gradient.others": {"jobs": 1, "commands": 2, "pages_read": 3, "pages_programmed": 0},
    }
    assert g["total"] == {"jobs": 2, "commands": 4, "pages_read": 3, "pages_programmed": 16}
    assert g["all"] == {"jobs": 3, "commands": 5, "pages_read": 4, "pages_programmed": 16}


def test_cli_gradient_io_with_ssd_dram(tmp_path, capsys):
    path, pt = _two_partitions(tmp_path)
    assert rt.main([path, "--ssd-dram", "1MB", "--partition-cache", pt, "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "gradient I/O (flash only;" in out and "gradient I/O (with the SSD DRAM;" in out
    assert rt.main([path, "--ssd-dram", "1MB", "--partition-cache", pt, "--json", "--quiet"]) == 0
    res = json.loads(capsys.readouterr().out)
    # all 4 rows of p0 are hot: p1 writes its own page only, p0 reads nothing
    assert res["gradient_io"]["total"] == {"jobs": 2, "commands": 3,
                                           "pages_read": 1, "pages_programmed": 2}
    assert res["ssd_dram"]["gradient_io"]["total"] == {"jobs": 2, "commands": 1,
                                                       "pages_read": 0, "pages_programmed": 1}


def test_base_gradient_io_is_the_grad_files(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    # a spilled gradient partition, written and read back: 256 KiB = 2 commands, 16 pages
    file_io(w, 0, "write", 0, 0, 0, 0, file="grad_l1_p0.pt", nbytes=16 * PAGE)
    file_io(w, 1, "read", 0, 0, 0, 0, file="grad_l1_p0.pt", nbytes=16 * PAGE)
    file_io(w, 2, "read", 0, 0, 0, 0, file="feat_l1_p0.pt", nbytes=PAGE)   # not a gradient
    w.ev(0, "epoch.end", epoch=1)
    path = w.save()
    jobs, _ = rt.load_trace(path)
    g = rt.grad_io(jobs, rt.Params())
    assert g["by_kind"] == {
        "file.write.gradient": {"jobs": 1, "commands": 2, "pages_read": 0, "pages_programmed": 16},
        "file.read.gradient": {"jobs": 1, "commands": 2, "pages_read": 16, "pages_programmed": 0},
    }
    assert g["all"] == {"jobs": 3, "commands": 5, "pages_read": 17, "pages_programmed": 16}


def test_cli_base_gradient_io(tmp_path, capsys):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.ev(0, "epoch.begin", epoch=1)
    file_io(w, 0, "write", 0, 0, 0, 0, file="grad_l1_p0.pt", nbytes=PAGE)
    w.ev(0, "epoch.end", epoch=1)
    path = w.save()
    assert rt.main([path, "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "gradient I/O (commands after the MDTS split" in out and "file.write.gradient" in out
    assert rt.main([path, "--quiet", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["gradient_io"]["total"]["pages_programmed"] == 1
