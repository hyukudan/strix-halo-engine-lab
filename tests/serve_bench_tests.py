#!/usr/bin/env python3
"""Host tests of tools/serve_bench.py: cycle-line parsing, the cost-model fit, burst metrics, ledger snapshots,
and one live run against a loopback stream server (no engine, no GPU)."""
import contextlib
import http.server
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import serve_bench as sb  # noqa: E402
import serve_host_health as health  # noqa: E402
from bench import adaptive_cluster as adaptive  # noqa: E402

# A recorded-form server log: the older cycle line exactly as the greedy runtime prints it (with the optional
# witness suffix), between unrelated lines. Four lanes at 4 rows each, then the tail of the burst.
BATCH_LOG = """\
[serve] listening on 127.0.0.1:8080 slots=8
prompt unit rows=2048 ms=3110.250000
batch cycle sessions=1 groups=0 rows=0 solo=1 emitted=6 ms=96.500000 begin_ns=1000000000 end_ns=1096500000
batch cycle sessions=4 groups=1 rows=16 solo=0 emitted=14 ms=168.000000 begin_ns=1100000000 end_ns=1268000000 shared_windows=1 draft_declines=none
batch cycle sessions=4 groups=1 rows=16 solo=0 emitted=13 ms=167.000000 begin_ns=1270000000 end_ns=1437000000 shared_windows=1 draft_declines=margin:2,cap:1
[serve] request 3 finished tokens=128
batch cycle sessions=4 groups=1 rows=16 solo=0 emitted=15 ms=169.000000 begin_ns=1440000000 end_ns=1609000000
batch cycle sessions=3 groups=1 rows=12 solo=0 emitted=9 ms=138.000000 begin_ns=1610000000 end_ns=1748000000
batch cycle sessions=2 groups=1 rows=8 solo=0 emitted=7 ms=108.000000 begin_ns=1750000000 end_ns=1858000000
batch cycle sessions=x groups=1 rows=8 solo=0 emitted=7 ms=108.000000
"""

SERVE_LOG = """\
serve cycle seq=0 lanes=4 rows=16 useful=13 pad=3 emitted=12 draft_rows=4/4/3/2/0/0/0/0 draft_ms=20.000000 verify_ms=140.000000 host_ms=1.000000 ms=161.000000 prompt=1 begin_ns=10 end_ns=20
serve cycle seq=1 lanes=4 rows=16 useful=14 pad=2 emitted=14 draft_rows=4/4/4/2/0/0/0/0 draft_ms=20.000000 verify_ms=140.000000 host_ms=1.000000 ms=160.000000 prompt=0 begin_ns=20 end_ns=30
serve cycle seq=2 lanes=4 rows=16 useful=12 pad=4 emitted=13 draft_rows=4/4/3/1/0/0/0/0 draft_ms=20.000000 verify_ms=141.000000 host_ms=1.000000 ms=162.000000 prompt=0 begin_ns=30 end_ns=40
serve cycle seq=3 lanes=2 rows=8 useful=8 pad=0 emitted=7 draft_rows=2/2/2/2/0/0/0/0 draft_ms=10.000000 verify_ms=96.000000 host_ms=1.000000 ms=108.000000 prompt=0 begin_ns=40 end_ns=50
batch cycle sessions=4 groups=1 rows=16 solo=0 emitted=99 ms=1.000000 begin_ns=1 end_ns=2
"""


def cycle(lanes, rows, ms, emitted=None, prompt=False):
    return dict(form="serve", lanes=lanes, rows=rows, useful=rows, pad=0, emitted=rows if emitted is None else emitted,
                ms=ms, prompt=prompt, draft_ms=0.0, verify_ms=ms, host_ms=0.0, draft_rows=None, begin_ns=0, end_ns=0)


class HostHealth(unittest.TestCase):
    def test_session_rejects_slow_load_and_pressure(self):
        memory = "some avg10=0 avg60=0 avg300=0 total=4\nfull avg10=0 avg60=0 avg300=0 total=1\n"
        clean = {"mem_available_kib": 1000, "pressure": {"memory": memory, "io": memory}}
        io_only = {"mem_available_kib": 1000, "pressure": {"memory": memory, "io": memory.replace("total=4", "total=5")}}
        pressured = {"mem_available_kib": 999, "pressure": {"memory": memory.replace("total=4", "total=9"), "io": None}}
        arms = [health.arm_record(clean, io_only, load, 0) for load in (40000, 38000, 42000)]
        arms.append(health.arm_record(clean, pressured, 90000, 0))
        median_ms, verdicts = health.check_session(arms)
        self.assertEqual(median_ms, 41000)
        self.assertEqual([arm["valid"] for arm in verdicts], [True, True, True, False])
        self.assertEqual(arms[0]["pressure_delta_us"]["io"]["some"], 1)
        self.assertEqual(arms[-1]["pressure_delta_us"]["memory"]["some"], 5)
        self.assertEqual(len(verdicts[-1]["reasons"]), 3)

    def test_missing_and_duplicate_load_receipts(self):
        absent = {"mem_available_kib": None, "pressure": {"memory": None, "io": None}}
        log_line = "[engine] serve startup stage=model_load begin_ns=100 end_ns=30000100 elapsed_ms=30.000000\n"
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            log = Path(temp) / "server.log"
            self.assertIsNone(health.model_load_ms(log))
            log.write_text(log_line, encoding="utf-8")
            self.assertEqual(health.model_load_ms(log), 30.0)
            self.assertIsNone(health.model_load_ms(log, not_before_ns=101))
            log.write_text(log_line * 2, encoding="utf-8")
            self.assertIsNone(health.model_load_ms(log))
        median_ms, verdicts = health.check_session([health.arm_record(absent, absent, None, 1)])
        self.assertIsNone(median_ms)
        self.assertFalse(verdicts[0]["valid"])
        self.assertEqual(len(verdicts[0]["reasons"]), 6)


class CycleParsing(unittest.TestCase):
    def test_recorded_batch_log(self):
        cycles = sb.parse_cycles(BATCH_LOG)
        self.assertEqual([c["lanes"] for c in cycles], [1, 4, 4, 4, 3, 2])  # the malformed line is dropped
        self.assertTrue(all(c["form"] == "batch" and c["prompt"] is None and c["useful"] is None for c in cycles))
        self.assertEqual(cycles[1]["begin_ns"], 1100000000)
        steady = sb.steady_state(cycles, 4)
        self.assertEqual((steady["cycles"], steady["emitted"]), (3, 42))
        self.assertAlmostEqual(steady["window_ms"], 504.0)
        self.assertAlmostEqual(steady["aggregate_tok_s"], 42 * 1000.0 / 504.0)
        self.assertAlmostEqual(steady["accepted_per_row"], 42 / 48)
        self.assertEqual(steady["prompt_flag"], "unavailable")
        self.assertIsNone(steady["useful_rows_per_cycle"])
        # Slot count unknown: the largest lane count seen is the window.
        self.assertEqual(sb.steady_state(cycles, None)["active_lanes"], 4)
        # 8 slots and C=8 never reached 8 lanes in this log: the window is empty and no rate is invented.
        empty = sb.steady_state(cycles, 8)
        self.assertEqual(empty["cycles"], 0)
        self.assertIsNone(empty["aggregate_tok_s"])

    def test_serve_lines_win_and_prompt_cycles_leave_the_window(self):
        cycles = sb.parse_cycles(SERVE_LOG)
        self.assertEqual(len(cycles), 4)  # the older form is ignored once receipts exist
        self.assertEqual(cycles[0]["draft_rows"], [4, 4, 3, 2, 0, 0, 0, 0])
        self.assertTrue(all(c["useful"] + c["pad"] == c["rows"] for c in cycles))
        steady = sb.steady_state(cycles, 4)
        self.assertEqual((steady["cycles"], steady["emitted"], steady["prompt_flag"]), (2, 27, "receipt"))
        self.assertAlmostEqual(steady["aggregate_tok_s"], 27 * 1000.0 / 322.0)
        self.assertAlmostEqual(steady["useful_rows_per_cycle"], 13.0)
        self.assertAlmostEqual(steady["padding_rows_per_cycle"], 3.0)
        self.assertAlmostEqual(steady["physical_rows_per_cycle"], 16.0)

    def test_replay_arrival_mix_excludes_ttft_and_uses_only_counted_passes(self):
        log = """[engine] serve startup stage=model_load begin_ns=100 end_ns=30000100 elapsed_ms=30.000000
serve startup ready_ns=100
serve startup ready_ns=100 first_token_ns=100000100 ready_to_first_token_ms=100
serve cycle seq=1 lanes=2 rows=6 useful=6 pad=0 emitted=6 ms=99 prompt=1 forwards=1
serve cycle seq=2 lanes=2 rows=6 useful=6 pad=0 emitted=6 ms=8 prompt=0 forwards=2 slot_digest=0000000000000021 rng_digest=0000000000000045
serve cycle seq=3 lanes=2 rows=6 useful=6 pad=0 emitted=6 ms=8 prompt=0 forwards=0
"""
        first = dict(arrival=0.0, token_times=[10.0, 10.5, 11.0], tokens=6,
                     prompt_index=0, planned_offset_ms=0.0, emission_trace_present=True,
                     emission_trace_valid=True, emission_times_ns=[1_000_000_000, 1_250_000_000, 2_000_000_000],
                     emission_counts=[3, 1, 2], rng_digest="000000000000002b")
        second = dict(first, arrival=0.5, token_times=[2.0, 2.5, 3.0], prompt_index=1, planned_offset_ms=500.0)
        report = sb.burst_report(2, 6, [first, second], sb.parse_cycles(log), 2, startup=sb.parse_startup(log))
        client = report["client"]
        self.assertEqual(client["per_request_decode_tok_s_p50"], 3.0)
        self.assertEqual([r["decode_tok_s"] for r in client["requests_detail"]], [3.0, 3.0])
        self.assertAlmostEqual(client["ttft_p99_s"], 9.915)
        self.assertAlmostEqual(client["itl_p99_s"], 0.75)
        self.assertEqual((client["ttft_samples"], client["itl_samples"]), (2, 10))
        self.assertEqual(report["arrival_mix"], [{"offset_ms": 0.0, "requests": 1}, {"offset_ms": 500.0, "requests": 1}])
        self.assertEqual((report["steady"]["tokens_per_pass"], report["steady"]["pass_cycles"]), (3.0, 1))
        self.assertEqual((report["observed_peak_lanes"], report["cycle_digests"][0]["slot_digest"]), (2, "0000000000000021"))
        self.assertEqual(report["startup"]["ready_to_first_token_ms"], 100.0)
        self.assertEqual(report["startup"]["model_load_ms"], 30.0)
        self.assertEqual(sb.parse_startup(log.splitlines()[0]), {"model_load_ms": 30.0})
        self.assertIsNone(sb.parse_startup("serve startup ready_ns=100"))
        self.assertIsNone(sb.request_metrics(dict(first, emission_trace_valid=False))["decode_tok_s"])
        self.assertIsNone(sb.request_metrics(dict(first, emission_times_ns=[1], emission_counts=[6]))["decode_tok_s"])
        table = sb.format_table([report]).splitlines()
        self.assertEqual(len({row.count("|") for row in table}), 1)

    def test_format_matches_the_header(self):
        # The line strix/serve/cycle_receipt.hpp prints (its own test pins the same text).
        line = ("serve cycle seq=7 lanes=4 rows=16 useful=13 pad=3 emitted=14 draft_rows=0/4/0/0/0/0/0/0 "
                "draft_ms=20.500000 verify_ms=138.000000 host_ms=2.750000 ms=161.250000 prompt=1 begin_ns=123 end_ns=456")
        (c,) = sb.parse_cycles("[engine] " + line + "\n")
        self.assertEqual((c["lanes"], c["rows"], c["useful"], c["pad"], c["emitted"], c["prompt"]), (4, 16, 13, 3, 14, True))
        self.assertEqual((c["ms"], c["draft_ms"], c["verify_ms"], c["host_ms"]), (161.25, 20.5, 138.0, 2.75))
        self.assertEqual((c["begin_ns"], c["end_ns"], c["draft_rows"][1]), (123, 456, 4))


    def test_cohort_work_and_full_response_latency(self):
        first = SERVE_LOG.splitlines()[0]
        suffix = (" admission_ms=2.5 prompt_rows=4 queue_depth=7 physical_cap=32 graph_replays=1 d2h_bytes=16"
                  " unaccounted_ms=-0.25 majflt=0 minflt=2 nivcsw=1 process_page_faults=-1 thread_context_switches=-1")
        cycles = sb.parse_cycles(first + suffix + "\n" + first + suffix + "\n")
        event = dict(arrival=0.0, token_times=[1.0, 1.5], finished=2.0, tokens=2)
        report = sb.burst_report(1, 2, [event], cycles, 1)
        self.assertEqual(report["client"]["end_to_end_tok_s"], 1.0)
        self.assertEqual(report["client"]["latency_p99_s"], 2.0)
        self.assertEqual(report["client"]["stream_gap_p95_s"], 0.5)
        self.assertEqual(report["cohort_work"]["admission_ms"], 5.0)
        self.assertEqual(report["cohort_work"]["queue_depth"], 7)
        self.assertEqual(report["cohort_work"]["d2h_bytes"], 32)
        self.assertEqual(report["cohort_work"]["unaccounted_ms"], -0.5)
        self.assertEqual(report["cohort_work"]["minflt"], 4)
        self.assertNotIn("process_page_faults", report["cohort_work"])
        cycles = sb.parse_cycles(first + suffix + "\n" + first)
        self.assertNotIn("minflt", sb.burst_report(1, 2, [event], cycles, 1)["cohort_work"])


class Fit(unittest.TestCase):
    def test_recovers_planted_coefficients(self):
        cycles = [cycle(lanes, lanes * per, 48.0 + 2.69 * lanes * per + 9.78 * lanes)
                  for lanes in range(1, 9) for per in (1, 2, 4, 8)]
        fit = sb.fit_cycles(cycles)
        self.assertEqual((fit["terms"], fit["cycles"]), (3, 32))
        self.assertAlmostEqual(fit["fixed_ms"], 48.0, places=6)
        self.assertAlmostEqual(fit["row_ms"], 2.69, places=7)
        self.assertAlmostEqual(fit["lane_ms"], 9.78, places=6)
        self.assertLess(fit["residual_sd"], 1e-5)

    def test_degenerate_inputs(self):
        collinear = sb.fit_cycles([cycle(lanes, lanes * 4, 48.0 + 7.5 * lanes * 4) for lanes in range(1, 9)])
        self.assertEqual(collinear["terms"], 2)
        self.assertAlmostEqual(collinear["row_ms"], 7.5)
        self.assertEqual(collinear["lane_ms"], 0.0)
        self.assertAlmostEqual(collinear["fixed_ms"], 48.0)
        flat = sb.fit_cycles([cycle(4, 16, 160.0)] * 5)
        self.assertEqual((flat["terms"], flat["row_ms"], flat["lane_ms"]), (1, 0.0, 0.0))
        self.assertAlmostEqual(flat["fixed_ms"], 160.0)
        self.assertEqual(sb.fit_cycles([])["terms"], 0)
        self.assertEqual(sb.fit_cycles([cycle(0, 0, 5.0)])["cycles"], 0)


class Requests(unittest.TestCase):
    EVENTS = [
        dict(arrival=10.0, token_times=[12.0 + 0.1 * i for i in range(11)], tokens=11, restored_tokens=2048, ids_sha256="a"),
        dict(arrival=10.5, token_times=[13.0 + 0.2 * i for i in range(11)], tokens=11, restored_tokens=0, ids_sha256="b"),
        dict(arrival=10.0, token_times=[14.0, 14.5, 16.0], tokens=None, ids_sha256="c"),
        dict(arrival=10.2, token_times=[15.5], tokens=1, ids_sha256="d"),
    ]

    def test_request_metrics(self):
        first = sb.request_metrics(self.EVENTS[0])
        self.assertAlmostEqual(first["ttft_s"], 2.0)
        self.assertAlmostEqual(first["tok_s"], 10.0)  # (11 - 1) / 1.0 s
        self.assertEqual(sb.request_metrics(self.EVENTS[2])["tokens"], 3)  # no usage: chunk count
        self.assertIsNone(sb.request_metrics(self.EVENTS[3])["tok_s"])  # one token has no rate
        self.assertIsNone(sb.request_metrics(self.EVENTS[3])["peak_1s_tok_s"])  # spans < 1 s

    def test_peak_1s(self):
        # Measured two tokens per chunk, not an average inferred from usage.
        times = [0.05 * i for i in range(10)] + [0.9, 1.4, 1.9, 2.4]
        self.assertAlmostEqual(sb.peak_1s(times, [2] * len(times)), 11 * 2.0)
        self.assertIsNone(sb.peak_1s([0.0, 0.5], [1, 1]))

    def test_unequal_chunk_peak_and_missing_counts(self):
        event = dict(arrival=0, token_times=[0, 0.1, 2], tokens=102, chunk_token_counts=[1, 1, 100])
        self.assertEqual(sb.request_metrics(event)["peak_1s_tok_s"], 100)
        self.assertEqual(sb.peak_1s([2, 0, 0.1], [100, 1, 1]), 100)
        self.assertEqual(sb.peak_1s([0, 0, 1], [3, 4, 5]), 7)
        event.pop("chunk_token_counts")
        self.assertIsNone(sb.request_metrics(event)["peak_1s_tok_s"])
        self.assertIsNone(sb.burst_metrics([event])["peak_1s_tok_s"])

    def test_pooled_peak_uses_each_chunk_count(self):
        a = dict(arrival=0, token_times=[0, 2], tokens=101, chunk_token_counts=[1, 100])
        b = dict(arrival=0, token_times=[0.1, 2.1], tokens=12, chunk_token_counts=[2, 10])
        self.assertEqual(sb.burst_metrics([a, b])["peak_1s_tok_s"], 110)
        self.assertEqual(sb.burst_metrics([a, dict(b, error="failed")])["peak_1s_tok_s"], 100)
        b.pop("chunk_token_counts")
        self.assertIsNone(sb.burst_metrics([a, b])["peak_1s_tok_s"])

    def test_burst_metrics(self):
        m = sb.burst_metrics(self.EVENTS)
        self.assertEqual((m["requests"], m["failed"], m["output_tokens"]), (4, 0, 26))
        self.assertAlmostEqual(m["wall_s"], 6.0)  # last token 16.0 - first arrival 10.0
        self.assertAlmostEqual(m["end_to_end_tok_s"], 26 / 6.0)
        self.assertAlmostEqual(m["per_request_tok_s_min"], 1.0)  # (3 - 1) / 2.0 s
        self.assertAlmostEqual(m["per_request_tok_s_p50"], 5.0)  # rates 10, 5, 1
        self.assertAlmostEqual(m["ttft_p50_s"], (2.5 + 4.0) / 2)  # 2.0, 2.5, 4.0, 5.3
        self.assertAlmostEqual(m["ttft_p95_s"], 4.0 + 1.3 * 0.85)
        self.assertAlmostEqual(m["ttft_p99_s"], 4.0 + 1.3 * 0.97)
        self.assertAlmostEqual(m["latency_p99_s"], 5.3 + 0.7 * 0.97)
        self.assertEqual(m["ttft_samples_s"], [2.0, 2.5, 4.0, 15.5 - 10.2])
        self.assertEqual(m["latency_samples_s"], [3.0, 4.5, 6.0, 15.5 - 10.2])
        self.assertEqual(m["prompt_tokens_restored"], 2048)
        self.assertEqual(m["ids_sha256"], ["a", "b", "c", "d"])

    def test_failed_request_is_counted_and_excluded(self):
        events = [self.EVENTS[0], dict(arrival=10.0, token_times=[], tokens=None, error="URLError: refused")]
        m = sb.burst_metrics(events)
        self.assertEqual((m["failed"], m["output_tokens"]), (1, 11))
        self.assertEqual(m["errors"], ["URLError: refused"])
        self.assertEqual(m["latency_samples_s"], [3.0])
        self.assertIsNone(sb.burst_metrics([events[1]])["end_to_end_tok_s"])

    def test_percentile(self):
        self.assertIsNone(sb.percentile([], 50))
        self.assertEqual(sb.percentile([3.0], 95), 3.0)
        self.assertAlmostEqual(sb.percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)

    def test_queue_is_reported(self):
        report = sb.burst_report(16, 128, self.EVENTS, sb.parse_cycles(SERVE_LOG), 8, limiting="memory")
        self.assertEqual((report["steady"]["active_lanes"], report["queued"]), (8, 8))
        notes = sb.format_notes([report])
        self.assertTrue(any("8 active + 8 queued (8 slots, limited by memory)" in n for n in notes))
        self.assertTrue(any("no cycle receipt in the steady window" in n for n in notes))
        self.assertIn("| 16 | 128 | 8+8 | 4 | n/a | n/a |", sb.format_table([report]))
        self.assertEqual(report["draft_rows_by_depth"], [14, 14, 12, 7, 0, 0, 0, 0])
        self.assertEqual(report["prompt_cycles"], 1)


def ledger(by_lanes, sums, depth):
    return dict(schema=sb.LEDGER_SCHEMA, by_lanes=by_lanes, fit_sums=sums, totals=dict(draft_rows_by_depth=depth))


class Ledger(unittest.TestCase):
    def test_snapshots_subtract(self):
        warm = [cycle(1, 8, 100.0)] * 3
        burst = [cycle(lanes, lanes * per, 40.0 + 5.0 * lanes * per + 2.0 * lanes, emitted=lanes * per - 1)
                 for lanes in (2, 4) for per in (2, 4)] * 2

        def snapshot(cycles):
            rows = {}
            for c in cycles:
                b = rows.setdefault(c["lanes"], dict(lanes=c["lanes"], cycles=0, physical_rows=0, useful_rows=0,
                                                     emitted=0, total_ms=0.0))
                b["cycles"] += 1
                b["physical_rows"] += c["rows"]
                b["useful_rows"] += c["useful"]
                b["emitted"] += c["emitted"]
                b["total_ms"] += c["ms"]
            return ledger(list(rows.values()), sb.cycle_sums(cycles), [len(cycles)] * 8)

        before, after = snapshot(warm), snapshot(warm + burst)
        # The status document may nest the ledger.
        self.assertIs(sb.find_ledger(dict(strix=dict(deployment=[1, dict(cycle_ledger=after)]))), after)
        self.assertIsNone(sb.find_ledger(dict(slots_total=8)))
        steady, fit, depth = sb.ledger_window(before, after, 4)
        self.assertEqual((steady["cycles"], steady["emitted"], steady["source"]), (4, 2 * (7 + 15), "status"))
        self.assertAlmostEqual(steady["window_ms"], 2 * (88.0 + 128.0))
        self.assertAlmostEqual(steady["physical_rows_per_cycle"], 12.0)
        self.assertEqual((fit["cycles"], fit["terms"]), (8, 3))  # the warm-up cycles are subtracted out
        self.assertAlmostEqual(fit["row_ms"], 5.0, places=6)
        self.assertAlmostEqual(fit["lane_ms"], 2.0, places=6)
        self.assertAlmostEqual(fit["fixed_ms"], 40.0, places=5)
        self.assertEqual(depth, [8] * 8)
        # No earlier snapshot: the whole ledger is the window.
        self.assertEqual(sb.ledger_window(None, after, 1)[0]["cycles"], 3)

    def test_compare(self):
        def result(ids, e2e, agg):
            return dict(bursts=[dict(concurrency=4, max_tokens=128, client=dict(ids_sha256=ids, end_to_end_tok_s=e2e),
                                     steady=dict(aggregate_tok_s=agg))])
        base = result(["a", "b"], 30.0, 80.0)
        self.assertEqual(sb.compare(base, result(["b", "a"], 30.2, 79.5), 1.0)["verdict"], "PASS")
        self.assertEqual(sb.compare(base, result(["a", "x"], 30.0, 80.0), 1.0)["verdict"], "FAIL")
        slow = sb.compare(base, result(["a", "b"], 29.0, 80.0), 1.0)
        self.assertEqual((slow["verdict"], slow["rows"][0]["within_noise"]), ("FAIL", False))
        self.assertEqual(sb.compare(base, result([None, None], 30.0, 80.0), 1.0)["rows"][0]["ids"], "unavailable")


class MeasuredStream(unittest.TestCase):
    def test_committed_emission_trace_without_logprobs(self):
        trace = dict(clock="steady_ns", includes_stop_tokens=True,
                     events=[[10**18, 2], [10**18 + 900000000, 3], [10**18 + 1100000000, 1]])
        event = self.stream([dict(choices=[dict(delta=dict(content="visible text"))]),
                             dict(usage=dict(completion_tokens=6), strix=dict(token_emissions=trace))])
        self.assertTrue(event["emission_trace_valid"])
        self.assertIsNone(event["chunk_token_counts"])
        self.assertEqual(sb.request_metrics(event)["peak_1s_tok_s"], 5)
        self.assertEqual(event["emission_counts"], [2, 3, 1])
        # Pool in the same server clock, preserving simultaneous grouped publications.
        self.assertEqual(sb.peak_events_1s([event, event]), 10)

    def test_bad_emission_trace_never_falls_back_to_chunks(self):
        good = dict(clock="steady_ns", includes_stop_tokens=True, events=[[1, 1], [1000000001, 1]])
        for trace in (dict(good, clock="client"), dict(good, events=[[2, 1], [1, 1]]),
                      dict(good, events=[[1, True], [1000000001, 1]]), dict(good, events=[[1, 1]])):
            event = self.stream([self.chat("A"), self.chat("B"),
                                 dict(usage=dict(completion_tokens=2), strix=dict(token_emissions=trace))])
            self.assertFalse(event["emission_trace_valid"])
            self.assertIsNone(sb.request_metrics(event)["peak_1s_tok_s"])
        valid = self.stream([self.chat("A"), self.chat("B"),
                             dict(usage=dict(completion_tokens=2), strix=dict(token_emissions=good))])
        missing = self.stream([self.chat("A"), self.chat("B"), dict(usage=dict(completion_tokens=2))])
        self.assertIsNone(sb.peak_events_1s([valid, missing]))

    def stream(self, chunks):
        wire = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
        wire += b"data: [DONE]\n\n"
        ticks = iter(i * 0.6 for i in range(len(chunks) + 2))
        with mock.patch.object(sb, "_open_url", return_value=io.BytesIO(wire)):
            return sb.stream_request("http://localhost/fixture", {}, 1, clock=lambda: next(ticks))

    @staticmethod
    def chat(text, field="content", tokens=None):
        tokens = list(text) if tokens is None else tokens
        return dict(choices=[dict(delta={field: text}, logprobs={field: [dict(token=t) for t in tokens]})])

    def test_measured_chat_reasoning_and_terminal_metadata(self):
        # Unequal chunks: the measured peak is 1+4, rather than a usage average.
        final = dict(choices=[dict(delta={}, finish_reason="stop",
                                  logprobs=dict(content=[dict(token="full final array")]))],
                     usage=dict(completion_tokens=7), strix=dict(token_ids=list(range(7))))
        event = self.stream([self.chat("AB"), self.chat("r", "reasoning_content"), self.chat("WXYZ"), final])
        self.assertEqual(event["chunk_token_counts"], [2, 1, 4])
        self.assertEqual(len(event["token_times"]), 3)
        self.assertEqual(sb.request_metrics(event)["peak_1s_tok_s"], 5)

    def test_completion_entries_are_per_chunk_not_alternatives(self):
        def completion(text, tokens):
            return dict(choices=[dict(text=text, logprobs=dict(tokens=tokens, top_logprobs=[{"x": -1}] * 20))])
        event = self.stream([completion("ab", ["a", "b"]), completion("c", ["c"]),
                             completion("defg", ["de", "fg"]), dict(usage=dict(completion_tokens=5))])
        self.assertEqual(event["chunk_token_counts"], [2, 1, 2])
        self.assertEqual(sb.request_metrics(event)["peak_1s_tok_s"], 3)

    def test_missing_or_cumulative_counts_invalidate_whole_event(self):
        for middle in (dict(choices=[dict(delta=dict(content="X"))]),
                       self.chat("X", tokens=["A", "B", "X"]),
                       dict(choices=[dict(delta=dict(content="X"), logprobs=dict(content=["X"]))])):
            event = self.stream([self.chat("AB"), middle, self.chat("YZ"),
                                 dict(usage=dict(completion_tokens=5), strix=dict(token_ids=list(range(5))))])
            self.assertIsNone(event["chunk_token_counts"])
            self.assertIsNone(sb.request_metrics(event)["peak_1s_tok_s"])

    def test_usage_mismatch_does_not_extrapolate_textless_tokens(self):
        event = self.stream([self.chat("AB"), self.chat("X"), self.chat("YZ"),
                             dict(usage=dict(completion_tokens=6))])
        self.assertIsNone(event["chunk_token_counts"])
        self.assertIsNone(sb.request_metrics(event)["peak_1s_tok_s"])

    def test_byte_fallback_entries_align_to_actual_chunk(self):
        chunk = dict(choices=[dict(delta=dict(content="é"), logprobs=dict(content=[
            dict(token="bytes:C3", bytes=[195]), dict(token="bytes:A9", bytes=[169])]))])
        self.assertEqual(sb.measured_chunk_tokens(chunk), 2)
        chunk["choices"][0]["delta"]["content"] = "x"
        self.assertIsNone(sb.measured_chunk_tokens(chunk))


class StreamHandler(http.server.BaseHTTPRequestHandler):
    """Loopback stand-in for a serving engine with two slots: streams max_tokens chunks and appends one cycle line
    per token (lanes = requests in flight, at most 2; one token per 4 ms cycle)."""
    protocol_version = "HTTP/1.0"
    log_path = None
    lock = threading.Lock()
    sequence = 0
    active = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps(dict(slots_total=2, slot_limit="memory")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        count = request["max_tokens"]
        with StreamHandler.lock:
            StreamHandler.active += 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        emissions = []
        for index in range(count):
            time.sleep(0.002)
            emissions.append([time.monotonic_ns(), 1])
            with StreamHandler.lock:
                with open(StreamHandler.log_path, "a", encoding="utf-8") as log:
                    log.write(f"serve cycle seq={StreamHandler.sequence} lanes={min(StreamHandler.active, 2)} rows=8 "
                              "useful=6 pad=2 emitted=1 draft_rows=2/2/1/1/0/0/0/0 draft_ms=1.000000 "
                              "verify_ms=2.000000 host_ms=0.500000 ms=4.000000 prompt=0 begin_ns=0 end_ns=0\n")
                StreamHandler.sequence += 1
            chunk = dict(choices=[dict(text=f"t{index}", finish_reason=None)])
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()
        final = dict(choices=[dict(text="", finish_reason="length")],
                     usage=dict(prompt_tokens=5, completion_tokens=count),
                     strix=dict(token_ids=list(range(count)), prefix=dict(restored_tokens=3)))
        if request.get("return_token_emissions"):
            final["strix"]["token_emissions"] = dict(clock="steady_ns", includes_stop_tokens=True, events=emissions)
        with StreamHandler.lock:
            StreamHandler.active -= 1
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")


class AdaptiveCluster(unittest.TestCase):
    def test_interrupted_stream_is_distinct_from_wrong_input_length(self):
        args = adaptive.arguments(["--dry-run"])
        for event in (dict(error="private cause"), dict(prompt_tokens=5)):
            with mock.patch.object(adaptive, "status", return_value={}), \
                    mock.patch.object(sb, "run_burst", return_value=[event]):
                with self.assertRaisesRegex(ValueError, "solo burst C1 request 1 failed") as problem:
                    adaptive.sample("solo", "unused", ("burst", 1, None), [[1, 2]], [], args, True)
                self.assertNotIn("private cause", str(problem.exception))

    def test_interleaved_arms_wait_for_fresh_idle_sweep(self):
        def sweep(i, busy=0):
            return dict(status_sweep=i, replicas=[dict(inflight=0, capacity=dict(slots_busy=busy, queue_depth=0))])
        series = [sweep(1), sweep(2), sweep(3, 1), sweep(4)]
        with mock.patch.object(adaptive, "status", side_effect=series), mock.patch.object(adaptive.time, "sleep"):
            self.assertEqual(adaptive.fresh_status("unused", 1), series[-1])

    def test_static_prices_require_full_width(self):
        a = dict(committed_ns=[0, 1000000, 2000000], committed_counts=[7, 2, 1])
        b = dict(committed_ns=[1000000, 2000000, 3000000], committed_counts=[6, 3, 5])
        sample = adaptive.static_window([a, b])
        self.assertEqual(sample["active_ms"], 1)
        self.assertEqual(sample["user_ms_per_token"], 0.5)
        self.assertEqual(sample["slowest_ms_per_token"], 1.0)
        b["committed_ns"] = [2000000, 3000000, 4000000]
        self.assertEqual(adaptive.static_window([a, b]), {})

    def test_require_physical_evidence(self):
        requests = [dict(placement="0", mode="lockstep_pair"), dict(placement="1", mode="replicated_dp")]

        def snapshot(epoch, /, **kwargs):
            status = dict(epoch=epoch, splits=epoch, joins=0, declined=0, ownership="local" if epoch else "joint",
                          state_tx_bytes=0, control_tx_bytes=epoch * 224)
            return dict(replicas=[dict(index=i, cluster_status=dict(status, **(kwargs if i else {})))
                                  for i in range(2)])

        adaptive.verify_split(snapshot(0), snapshot(1), requests)
        for fault in (dict(splits=0), dict(ownership="joint"), dict(state_tx_bytes=1), dict(epoch=2),
                      dict(control_tx_bytes=112), dict(declined=1), dict(joins=1)):
            with self.assertRaises(ValueError):
                adaptive.verify_split(snapshot(0), snapshot(1, **fault), requests)
        idle = snapshot(1)
        end = snapshot(3)
        for replica in end["replicas"]:
            replica["cluster_status"].update(joins=1, splits=2, declined=1, control_tx_bytes=896)
        adaptive.verify_split(idle, end, requests)
        for replica in end["replicas"]:
            replica["cluster_status"].update(ownership="joint")
        with self.assertRaises(ValueError):
            adaptive.verify_split(idle, end, requests)
        with self.assertRaises(ValueError):
            adaptive.verify_split(snapshot(0), snapshot(1), [requests[0], requests[0]])
        with mock.patch.object(sb, "get_status", return_value=dict(
                execution_identity="a", replicas=[dict(healthy=True, execution_identity="b")])):
            with self.assertRaisesRegex(ValueError, "identities"):
                adaptive.status("unused", True)

    def test_pretokenized_inputs_require_exact_lengths(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            adaptive.arguments(["--dry-run", "--chat", "--prompt-ids-file", "unused"])
        args = adaptive.arguments(["--dry-run"])
        with mock.patch.object(adaptive, "status", return_value={}), \
                mock.patch.object(sb, "run_burst", return_value=[dict(finished=2, prompt_tokens=5)]):
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                adaptive.sample("solo", "unused", ("burst", 1, None), [[1, 2]], "unused", args, False)

    def test_refuse_incomplete_overlap_or_ids(self):
        args = adaptive.arguments(["--dry-run"])
        event = dict(arrival=1, finished=5, error=None, token_times=[2, 3, 4], tokens=3,
                     prompt_tokens=8, ids_count=3, ids_sha256="hash")
        for field in ("tokens", "finished", "ids_count", "ids_sha256"):
            with self.assertRaises(ValueError):
                adaptive.summarize([{**event, field: None}], ("burst", 1, None), args, True)
        with self.assertRaisesRegex(ValueError, "overlap"):
            adaptive.summarize([event, dict(event, arrival=6)], ("split", 1, "short"), args, True)
        with self.assertRaisesRegex(ValueError, "return to C1"):
            adaptive.summarize([event, dict(event, arrival=3.1)], ("split", 1, "short"), args, True)
        args.require_emissions = True
        with self.assertRaisesRegex(ValueError, "timestamps"):
            adaptive.summarize([event], ("burst", 1, None), args, False)
        with mock.patch.object(sb, "get_status", side_effect=AssertionError("dry run contacted endpoint")):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(adaptive.main(["--dry-run"]), 0)

    def test_price_identity(self):
        with mock.patch.object(sb, "get_status", return_value={"execution_identity": "strix-worker-v1|m|w|fast|x"}):
            self.assertEqual(adaptive.status("unused", False)["profile"], "fast")
        with tempfile.TemporaryDirectory() as folder:
            prompt = Path(folder) / "p"
            prompt.write_text("test")
            for routers in ([], ["--baseline", "http://baseline", "--url", "http://router"]):
                args = adaptive.arguments(["--dry-run", "--solo", "http://solo", "--joint", "http://joint",
                                           "--prompt-file", str(prompt), "--long-prompt-file", str(prompt),
                                           *(routers or ["--collect-prices"])])
                for identity, profile, error in [("different", "exact", "identities"), ("same", "fast", "profile"),
                                                  ("same", None, "profile")]:
                    def sample(arm, *unused):
                        return dict(before=dict(identity_sha256=identity if arm == "joint" else "same",
                                                profile=profile if arm == "joint" else "exact"))
                    with mock.patch.object(adaptive, "run_info", return_value=dict(profile="exact")), \
                            mock.patch.object(adaptive, "sample", side_effect=sample), self.assertRaisesRegex(ValueError, error):
                        adaptive.run(args, lambda row: None)

    def test_loopback_campaign(self):
        class Fixture(StreamHandler):
            grants = 0
            sweep = 0

            def do_GET(self):
                Fixture.sweep += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(status_sweep=Fixture.sweep, execution_identity="private-identity", adaptive_cluster=dict(
                    policy=dict(profile="exact"), acknowledged=dict(local_single=Fixture.grants)))).encode())

            def do_POST(self):
                with StreamHandler.lock:
                    Fixture.grants += 1
                super().do_POST()

            def end_headers(self):
                self.send_header("X-Strix-Cluster-Mode", "local_single")
                self.send_header("X-Strix-Replica", "0")
                super().end_headers()

        with tempfile.TemporaryDirectory() as folder:
            out, info, prompt = (Path(folder) / k for k in ("out", "meta", "prompt"))
            node = dict(hardware="host", kernel="test", amdgpu_iommu_perfopt=0, power="test")
            info.write_text(json.dumps(dict(build="test", profile="exact", nodes=[node, node])))
            prompt.write_text("private fixture text")
            StreamHandler.log_path = str(Path(folder) / "cycles")
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}"
                argv = ["--url", url, "--baseline", url, "--prompt-file", prompt, "--long-prompt-file", prompt,
                        "--run-info", info, "--out", out, "--long-tokens", "5", "--concurrency", "1",
                        "--max-tokens", "32", "--short-tokens", "2"]
                result = adaptive.main([str(v) for v in argv])
                rows = [json.loads(line) for line in out.read_text().splitlines()]
                self.assertEqual(result, 0, rows[-1])
                self.assertEqual(rows[-1]["kind"], "complete")
                self.assertEqual(len([r for r in rows if r["kind"] == "summary"]), 5)
                self.assertNotIn(url, out.read_text())
                self.assertNotIn("private fixture text", out.read_text())
                self.assertNotIn("private-identity", out.read_text())
                prices = Path(folder) / "prices"
                prompt.write_text("[1,2,3,4,5]")
                code = adaptive.main(["--collect-prices", "--solo", url, "--concurrency", "1",
                                      "--out", str(prices), "--prompt-ids-file", str(prompt), "--long-prompt-ids-file",
                                      str(prompt), "--max-tokens", "16", "--run-info", str(info)])
                costs = [json.loads(line) for line in prices.read_text().splitlines()]
                self.assertEqual(code, 0, costs[-1])
                observed = [r["medians"]["solo"] for r in costs if r["kind"] == "observed_prices"]
                self.assertGreater(observed[0]["user_ms_per_token"], 0)
                self.assertGreater(observed[1]["observed_ttft_ms_per_ktok"], 0)
                self.assertNotIn("[1,2,3,4,5]", prices.read_text())
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


class TokenIdPrompts(unittest.TestCase):
    def test_completion_preserves_exact_prompt_lengths_and_ids(self):
        prompts = [[7, 4, 9, 2] * 512, [8, 3, 6, 1] * 2048]
        with tempfile.TemporaryDirectory() as folder:
            argv = ["--url", "http://benchmark.invalid", "--concurrency", "2",
                    "--max-tokens", "1", "--settle", "0"]
            for index, ids in enumerate(prompts):
                path = os.path.join(folder, f"prompt{index}.json")
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump(ids, stream)
                argv += ["--prompt-ids-file", path]
            with mock.patch.object(sb, "stream_request", return_value=dict(
                    arrival=0.0, token_times=[0.5], tokens=1, error=None)) as request:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(sb.main(argv), 0)
            self.assertEqual(request.call_count, 2)
            self.assertTrue(all(call.args[0] == "http://benchmark.invalid/v1/completions"
                                for call in request.call_args_list))
            sent = [call.args[1]["prompt"] for call in request.call_args_list]
            self.assertEqual(sorted(sent, key=len), prompts)
            with self.assertRaisesRegex(SystemExit, "requires completions"):
                sb.main(argv + ["--chat"])
            with self.assertRaisesRegex(SystemExit, "cannot be combined"):
                sb.main(argv + ["--body-extra", '{"prompt":"substitute"}'])

    def test_invalid_token_does_not_make_a_request(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump([9, True], stream)
            with mock.patch.object(sb, "stream_request") as request:
                with self.assertRaisesRegex(SystemExit, "unsigned 32-bit integers"):
                    sb.main(["--url", "http://benchmark.invalid", "--prompt-ids-file", path])
                request.assert_not_called()


class LiveLoopback(unittest.TestCase):
    def test_burst_against_a_loopback_server(self):
        with tempfile.TemporaryDirectory() as folder:
            log = os.path.join(folder, "server.log")
            prompt = os.path.join(folder, "prompt.txt")
            out = os.path.join(folder, "bench.json")
            with open(log, "w", encoding="utf-8") as stream:
                stream.write("batch cycle sessions=9 groups=1 rows=99 solo=0 emitted=99 ms=1.000000\n")  # before the burst
            with open(prompt, "w", encoding="utf-8") as stream:
                stream.write("hello")
            StreamHandler.log_path = log
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StreamHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                argv = ["--url", f"http://127.0.0.1:{server.server_address[1]}", "--prompt-file", prompt,
                        "--concurrency", "1,3", "--max-tokens", "6", "--receipt", "--log", log,
                        "--status-path", "/status", "--settle", "0", "--out", out]
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = sb.main(argv)
                self.assertEqual(code, 0, stdout.getvalue())
                with open(out, encoding="utf-8") as stream:
                    result = json.load(stream)
                self.assertEqual(result["schema"], sb.SCHEMA)
                one, three = result["bursts"]
                self.assertEqual((one["client"]["output_tokens"], three["client"]["output_tokens"]), (6, 18))
                self.assertEqual((three["slots"], three["queued"], three["slot_limit"]), (2, 1, "memory"))
                self.assertEqual(three["log_cycles"], 18)  # only the bytes the burst appended
                self.assertEqual(three["steady"]["active_lanes"], 2)
                self.assertEqual((one["steady"]["active_lanes"], one["steady"]["cycles"], one["queued"]), (1, 6, 0))
                self.assertAlmostEqual(three["steady"]["aggregate_tok_s"], 250.0)  # 1 token per 4 ms cycle
                self.assertAlmostEqual(three["steady"]["accepted_per_row"], 0.125)
                self.assertEqual(three["steady"]["prompt_flag"], "receipt")
                self.assertEqual(three["client"]["prompt_tokens_restored"], 9)
                self.assertEqual(len(set(three["client"]["ids_sha256"])), 1)
                self.assertGreater(three["client"]["end_to_end_tok_s"], 0.0)
                self.assertGreaterEqual(three["client"]["ttft_p95_s"], three["client"]["ttft_p50_s"])
                self.assertTrue(any("2 active + 1 queued" in note for note in result["notes"]))
                self.assertIn("| 3 | 6 | 2+1 | 2 | 0 × 3 | 250.0 |", stdout.getvalue())  # peak lanes, arrival offsets
                # The same load again, compared with the first run: identical ids, same aggregate.
                compared = io.StringIO()
                with contextlib.redirect_stdout(compared):
                    code = sb.main(argv[:-2] + ["--compare", out, "--noise-pct", "1000000"])
                self.assertEqual(code, 0, compared.getvalue())
                self.assertIn("ids identical", compared.getvalue())
                self.assertIn("compare verdict: PASS", compared.getvalue())
            finally:
                server.shutdown()
                server.server_close()

    def test_unreachable_server_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            prompt = os.path.join(folder, "prompt.txt")
            with open(prompt, "w", encoding="utf-8") as stream:
                stream.write("hello")
            with contextlib.redirect_stdout(io.StringIO()):
                code = sb.main(["--url", "http://127.0.0.1:9", "--prompt-file", prompt, "--concurrency", "2",
                                "--max-tokens", "4", "--timeout", "5"])
            self.assertEqual(code, 1)


class HttpSecurity(unittest.TestCase):
    def test_redirects_disabled_and_token_never_leaks(self):
        sink_hits = []

        class SinkHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                sink_hits.append((self.command, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            do_POST = do_GET

        sink = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SinkHandler)
        sink_url = f"http://127.0.0.1:{sink.server_address[1]}/stolen"

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            code = 307

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(self.code)
                self.send_header("Location", sink_url)
                self.end_headers()

            do_POST = do_GET

        redirector = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        redir_base = f"http://127.0.0.1:{redirector.server_address[1]}"
        t1 = threading.Thread(target=sink.serve_forever, daemon=True)
        t2 = threading.Thread(target=redirector.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            for status_code in (302, 307):
                RedirectHandler.code = status_code
                ev = sb.stream_request(redir_base + "/v1/completions", {"prompt": "hi"}, 5, api_key="secret-tok")
                self.assertIsNotNone(ev["error"])
                self.assertIn("redirect refused", ev["error"])
                self.assertIsNone(sb.get_status(redir_base, "/api/status", timeout=5, api_key="secret-tok"))
            self.assertEqual(sink_hits, [])
        finally:
            redirector.shutdown()
            redirector.server_close()
            sink.shutdown()
            sink.server_close()
            t1.join(timeout=5)
            t2.join(timeout=5)

    def test_env_proxy_ignored_for_loopback(self):
        proxy_hits = []
        target_auth = []

        class ProxyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                proxy_hits.append((self.command, self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"via":"proxy"}')

            do_POST = do_GET

        class TargetHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                target_auth.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
        target = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
        proxy_url = f"http://127.0.0.1:{proxy.server_address[1]}"
        target_base = f"http://127.0.0.1:{target.server_address[1]}"
        t1 = threading.Thread(target=proxy.serve_forever, daemon=True)
        t2 = threading.Thread(target=target.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            env = {
                "HTTP_PROXY": proxy_url,
                "http_proxy": proxy_url,
                "STRIX_API_KEY": "loopback-secret",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("NO_PROXY", None)
                os.environ.pop("no_proxy", None)
                res = sb.get_status(target_base, "/health", timeout=5)
            self.assertEqual(res, {"ok": True})
            self.assertEqual(target_auth, ["Bearer loopback-secret"])
            self.assertEqual(proxy_hits, [])
        finally:
            proxy.shutdown()
            proxy.server_close()
            target.shutdown()
            target.server_close()
            t1.join(timeout=5)
            t2.join(timeout=5)

    def test_resolve_api_key_warns_when_dropping_env_key_for_remote(self):
        secret = "sk-do-not-print-this-secret"
        with mock.patch.dict(os.environ, {"STRIX_API_KEY": secret}, clear=False):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertIsNone(sb._resolve_api_key(None, url="http://10.0.0.5:8080/v1/completions"))
            warning = err.getvalue()
            self.assertIn("WARNING", warning)
            self.assertIn("10.0.0.5:8080", warning)
            self.assertNotIn(secret, warning)

            # Explicit empty string suppresses env lookup silently (used by bench-web).
            err_silent = io.StringIO()
            with contextlib.redirect_stderr(err_silent):
                self.assertIsNone(sb._resolve_api_key("", url="http://10.0.0.5:8080/v1/completions"))
            self.assertEqual(err_silent.getvalue(), "")

            # Explicit api_key works for remote targets without warning.
            err_explicit = io.StringIO()
            with contextlib.redirect_stderr(err_explicit):
                self.assertEqual(
                    sb._resolve_api_key("explicit-remote-key", url="http://10.0.0.5:8080/v1/completions"),
                    "explicit-remote-key",
                )
            self.assertEqual(err_explicit.getvalue(), "")


class CohortRegimeCostsEmitter(unittest.TestCase):
    @staticmethod
    def _report(bursts):
        return dict(schema=sb.SCHEMA, bursts=bursts)

    @staticmethod
    def _burst(width, window_ms, emitted, *, max_tokens=128, active_lanes=None, cycles=10,
               ids=None, failed=0):
        return dict(
            concurrency=width,
            max_tokens=max_tokens,
            steady=dict(
                active_lanes=width if active_lanes is None else active_lanes,
                cycles=cycles,
                emitted=emitted,
                window_ms=window_ms,
                aggregate_tok_s=(emitted * 1000.0 / window_ms) if window_ms else None,
            ),
            client=dict(
                failed=failed,
                ids_sha256=[f"hash_{width}"] * width if ids is None else ids,
            ),
        )

    def test_abba_median_and_exact_identity_gate(self):
        # ABBA replicates: C=8 candidate wins (median 800000 ns vs 1000000 ns), C=16 tie,
        # C=32 identity mismatch (excluded fail-closed on exact tier), C=64 partial lanes (excluded).
        inc1 = self._report([
            self._burst(8, 100.0, 100),      # 1_000_000 ns/tok
            self._burst(16, 90.0, 100),      # 900_000 ns/tok
            self._burst(32, 100.0, 100),     # 1_000_000 ns/tok
            self._burst(64, 100.0, 100, active_lanes=32),
        ])
        inc2 = self._report([
            self._burst(8, 102.0, 100),      # 1_020_000 ns/tok -> median 1_010_000
            self._burst(16, 90.0, 100),      # 900_000 ns/tok
            self._burst(32, 100.0, 100),
            self._burst(64, 100.0, 100, active_lanes=32),
        ])
        cand1 = self._report([
            self._burst(8, 80.0, 100),       # 800_000 ns/tok
            self._burst(16, 90.0, 100),      # 900_000 ns/tok (tie)
            self._burst(32, 70.0, 100, ids=["mismatch"] * 32),
            self._burst(64, 70.0, 100, active_lanes=32),
        ])
        cand2 = self._report([
            self._burst(8, 84.0, 100),       # 840_000 ns/tok -> median 820_000
            self._burst(16, 90.0, 100),
            self._burst(32, 70.0, 100, ids=["mismatch"] * 32),
            self._burst(64, 70.0, 100, active_lanes=32),
        ])
        out = sb.emit_cohort_regime_costs(
            [inc1, inc2], [cand1, cand2],
            tier="exact", model="qwen4-35b-a3b", gpu_arch="gfx1151", commit="8b98c933e1",
        )
        self.assertEqual(out["schema"], sb.COHORT_REGIME_COSTS_SCHEMA)
        self.assertEqual(out["tier"], "exact")
        self.assertEqual(out["commit"], "8b98c933e1")
        self.assertEqual(out["incumbent_arms"], 2)
        self.assertEqual(out["candidate_arms"], 2)
        self.assertEqual(out["costs"], "exact/8:1010000:820000,exact/16:900000:900000")
        self.assertIn("commit=8b98c933e1", out["cpp_seed_comment"])
        self.assertIn("gpu_arch=gfx1151", out["cpp_seed_comment"])
        by_w = {row["width"]: row for row in out["widths"]}
        self.assertEqual(by_w[8]["winner"], "candidate")
        self.assertTrue(by_w[8]["admitted"])
        self.assertEqual(by_w[16]["winner"], "incumbent")
        self.assertTrue(by_w[16]["admitted"])
        self.assertFalse(by_w[32]["admitted"])
        self.assertEqual(by_w[32]["reason"], "exact_identity_different")
        self.assertFalse(by_w[64]["admitted"])
        self.assertEqual(by_w[64]["reason"], "missing_valid_samples")
        self.assertEqual(
            by_w[64]["rejections"],
            dict(
                incumbent=["partial_active_lanes", "partial_active_lanes"],
                candidate=["partial_active_lanes", "partial_active_lanes"],
            ),
        )
        self.assertEqual(by_w[8]["rejections"], dict(incumbent=[], candidate=[]))

        # Fast tier does not require exact token-ID identity, so C=32 is admitted.
        fast = sb.emit_cohort_regime_costs(
            [inc1], [cand1], tier="fast", model="qwen4-35b-a3b", gpu_arch="gfx1151", commit="8b98c933e1")
        self.assertEqual(fast["costs"], "fast/8:1000000:800000,fast/16:900000:900000,fast/32:1000000:700000")

    def test_mixed_max_tokens_rejected(self):
        inc = self._report([self._burst(8, 100.0, 100, max_tokens=128)])
        cand = self._report([self._burst(8, 80.0, 100, max_tokens=256)])
        with self.assertRaises(ValueError):
            sb.emit_cohort_regime_costs([inc], [cand], tier="exact")

    def test_partial_burst_rejection_refuses_width(self):
        # One failed burst out of two replicates must fail-closed the width even when the other replicate succeeded.
        inc1 = self._report([self._burst(8, 100.0, 100), self._burst(16, 100.0, 100)])
        inc2 = self._report([self._burst(8, 100.0, 100), self._burst(16, 100.0, 100, failed=1)])
        cand1 = self._report([self._burst(8, 80.0, 100), self._burst(16, 80.0, 100)])
        cand2 = self._report([self._burst(8, 80.0, 100, failed=1), self._burst(16, 80.0, 100)])
        out = sb.emit_cohort_regime_costs([inc1, inc2], [cand1, cand2], tier="exact", commit="deadbeef01")
        self.assertEqual(out["costs"], "")
        by_w = {row["width"]: row for row in out["widths"]}
        self.assertFalse(by_w[8]["admitted"])
        self.assertEqual(by_w[8]["reason"], "rejected_bursts")
        self.assertEqual(by_w[8]["rejections"], dict(incumbent=[], candidate=["failed_requests"]))
        self.assertFalse(by_w[16]["admitted"])
        self.assertEqual(by_w[16]["reason"], "rejected_bursts")
        self.assertEqual(by_w[16]["rejections"], dict(incumbent=["failed_requests"], candidate=[]))

    def test_cli_emit_cohort_regime_costs_writes_json(self):
        inc = self._report([self._burst(8, 100.0, 100), self._burst(64, 120.0, 100)])
        cand = self._report([self._burst(8, 80.0, 100), self._burst(64, 90.0, 100)])
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            inc_path = Path(temp) / "inc.json"
            cand_path = Path(temp) / "cand.json"
            out_path = Path(temp) / "costs.json"
            inc_path.write_text(json.dumps(inc), encoding="utf-8")
            cand_path.write_text(json.dumps(cand), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sb.main([
                    "--emit-cohort-regime-costs",
                    "--tier", "turbo",
                    "--model", "qwen4-35b-a3b",
                    "--gpu-arch", "gfx1151",
                    "--commit", "deadbeef01",
                    "--incumbent", str(inc_path),
                    "--candidate", str(cand_path),
                    "--out", str(out_path),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("STRIX_SERVE_COHORT_REGIME_COSTS=turbo/8:1000000:800000,turbo/64:1200000:900000", buf.getvalue())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], sb.COHORT_REGIME_COSTS_SCHEMA)
            self.assertEqual(saved["costs"], "turbo/8:1000000:800000,turbo/64:1200000:900000")


if __name__ == "__main__":
    unittest.main(verbosity=1)
