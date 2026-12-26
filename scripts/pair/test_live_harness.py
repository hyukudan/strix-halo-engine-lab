#!/usr/bin/env python3
"""Hardware-free end-to-end tests for bench_pr2_dual_role.py and bench_cohort_budget.py.

Spins up in-process ThreadingHTTPServer mocks for Rank 0, Rank 1, Solo, and Adaptive Router
with realistic SSE streaming (`token_ids` + `token_emissions`), `/api/status` (`cluster_status`
and `cycle_ledger`), `/v1/capabilities` (`whole_drafter`), and `/router/status`, verifying
both happy paths and invariant failure detection.
"""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_cohort_budget as budget  # noqa: E402
import bench_pr2_dual_role as pr2  # noqa: E402


def _deterministic_ids(prompt: str, max_tokens: int) -> list[int]:
    h = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
    return [100 + ((h + i * 17) % 30000) for i in range(max_tokens)]


def _write_sse_completion(wfile, prompt: str, max_tokens: int, *, step_sleep: float = 0.004, corrupt_id: bool = False):
    ids = _deterministic_ids(prompt, max_tokens)
    if corrupt_id and ids:
        ids[0] ^= 1
    events = []
    for tid in ids:
        if step_sleep > 0:
            time.sleep(step_sleep)
        now_ns = time.monotonic_ns()
        events.append([now_ns, 1])
        chunk = {
            "id": "cmpl-mock",
            "object": "text_completion",
            "choices": [{"index": 0, "text": f"t{tid} ", "finish_reason": None}],
        }
        wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        wfile.flush()
    final = {
        "id": "cmpl-mock",
        "object": "text_completion",
        "choices": [{"index": 0, "text": "", "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": max(4, len(prompt.split())),
            "completion_tokens": len(ids),
            "total_tokens": max(4, len(prompt.split())) + len(ids),
        },
        "strix": {
            "token_ids": ids,
            "token_emissions": {
                "clock": "steady_ns",
                "includes_stop_tokens": True,
                "events": events,
            },
            "decode_tokens_per_second": 100.0,
        },
    }
    wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
    wfile.write(b"data: [DONE]\n\n")
    wfile.flush()


class MockClusterState:
    def __init__(self, *, rank1_dfly_bytes: int = 123456, corrupt_c4: bool = False):
        self.lock = threading.Lock()
        self.ownership = "joint"
        self.epoch = 0
        self.splits = 0
        self.joins = 0
        self.declined = 0
        self.control_tx_bytes = 0
        self.state_tx_bytes = 0
        self.status_sweep = 1
        self.inflight = [0, 0]
        self.last_local_end = 0.0
        self.rank1_dfly_bytes = rank1_dfly_bytes
        self.corrupt_c4 = corrupt_c4
        self.instance_ids = {0: "a" * 32, 1: "b" * 32}
        self.ack = {
            "local_single": 0,
            "lockstep_pair": 0,
            "replicated_dp": 0,
            "asymmetric_dp_with_prefill_offload": 0,
            "sharded_required": 0,
        }
        self.last_decision: dict = {}
        self.rr_cursor = 0
        # Cycle ledger sufficient statistics per worker: ms = 12.0 + 0.85 * rows + 0.25 * lanes
        self.ledgers = [self._empty_ledger(), self._empty_ledger()]

    @staticmethod
    def _empty_ledger() -> dict:
        return {
            "schema": "strix.serve.cycle_ledger.v1",
            "by_lanes": [],
            "fit_sums": dict(n=0.0, r=0.0, l=0.0, rr=0.0, rl=0.0, ll=0.0, y=0.0, ry=0.0, ly=0.0, yy=0.0),
            "totals": {"draft_rows_by_depth": [0] * 64},
        }

    def record_cycles(self, worker_idx: int, lanes: int, n_cycles: int = 4):
        with self.lock:
            led = self.ledgers[worker_idx]
            by = {b["lanes"]: b for b in led["by_lanes"]}
            b = by.setdefault(lanes, {"lanes": lanes, "cycles": 0, "physical_rows": 0, "useful_rows": 0,
                                      "emitted": 0, "total_ms": 0.0, "passes": 0, "pass_cycles": 0, "pass_emitted": 0})
            for k in range(n_cycles):
                rows = lanes * 2 + (k % 2)  # slight row variation for exact fit identification
                ms = 12.0 + 0.85 * rows + 0.25 * lanes
                emitted = lanes
                b["cycles"] += 1
                b["physical_rows"] += rows
                b["useful_rows"] += rows
                b["emitted"] += emitted
                b["total_ms"] += ms
                b["passes"] += 1
                b["pass_cycles"] += 1
                b["pass_emitted"] += emitted
                s = led["fit_sums"]
                s["n"] += 1
                s["r"] += rows
                s["l"] += lanes
                s["rr"] += rows * rows
                s["rl"] += rows * lanes
                s["ll"] += lanes * lanes
                s["y"] += ms
                s["ry"] += rows * ms
                s["ly"] += lanes * ms
                s["yy"] += ms * ms
            led["by_lanes"] = list(by.values())

    def cluster_status_obj(self) -> dict:
        return {
            "ownership": self.ownership,
            "epoch": self.epoch,
            "splits": self.splits,
            "joins": self.joins,
            "declined": self.declined,
            "control_tx_bytes": self.control_tx_bytes,
            "state_tx_bytes": self.state_tx_bytes,
        }


def start_mock_cluster(state: MockClusterState):
    servers = []

    def make_worker_handler(rank: int):
        class WorkerHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, obj: dict):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send_json({"data": [{"id": "hy4-flash-mock"}]})
                elif self.path == "/v1/capabilities":
                    self._send_json({
                        "placement": "tensor",
                        "gather_route": "usb4_ar85",
                        "gather_route_label": "usb4 AR85",
                        "prefill_route": "auto",
                        "hy4_drafters": "mtp+dfly2+lookup",
                        "dual_role": True,
                        "drafter_nextn_bytes": 654321,
                        "drafter_dfly_bytes": 123456 if rank == 0 else state.rank1_dfly_bytes,
                    })
                elif self.path == "/api/status":
                    with state.lock:
                        self._send_json({
                            "worker_instance_id": state.instance_ids[rank],
                            "execution_identity": "strix-worker-v1|hy4|mock|turbo|hash",
                            "profile": "turbo",
                            "capacity": {"slots_total": 4, "slots_busy": state.inflight[rank], "queue_depth": 0, "kv_bytes_free": 1 << 30},
                            "cluster": {"group": "hy4-tp2", "rank": rank, "profile": "turbo", "lockstep_slots": 1, "exact": False, "can_split": True},
                            "cluster_status": state.cluster_status_obj(),
                            "cycle_ledger": state.ledgers[rank],
                        })
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path != "/v1/completions":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with state.lock:
                    state.inflight[rank] += 1
                    active_lanes = state.inflight[rank]
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    _write_sse_completion(self.wfile, body["prompt"], int(body["max_tokens"]), step_sleep=0.002)
                    state.record_cycles(rank, max(1, active_lanes), n_cycles=4)
                finally:
                    with state.lock:
                        state.inflight[rank] -= 1

        return WorkerHandler

    w0 = ThreadingHTTPServer(("127.0.0.1", 0), make_worker_handler(0))
    w1 = ThreadingHTTPServer(("127.0.0.1", 0), make_worker_handler(1))
    servers.extend([w0, w1])

    ep0 = f"127.0.0.1:{w0.server_address[1]}"
    ep1 = f"127.0.0.1:{w1.server_address[1]}"

    class RouterHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send_json({"data": [{"id": "hy4-flash-mock"}]})
            elif self.path == "/router/status":
                with state.lock:
                    state.status_sweep += 1
                    cs = state.cluster_status_obj()
                    self._send_json({
                        "status_sweep": state.status_sweep,
                        "execution_identity": "strix-worker-v1|hy4|mock|turbo|hash",
                        "model": "hy4-flash-mock",
                        "queued": 0,
                        "adaptive_cluster": {
                            "acknowledged": dict(state.ack),
                            "ownership_declines": 0,
                            "last": dict(state.last_decision),
                            "policy": {"profile": "turbo", "rejoin_dwell_ms": 180, "allow_ring_prefill_dp_decode": True},
                        },
                        "replicas": [
                            {
                                "index": 0, "endpoint": ep0, "healthy": True,
                                "execution_identity": "strix-worker-v1|hy4|mock|turbo|hash",
                                "capacity": {"slots_total": 4, "slots_busy": state.inflight[0], "queue_depth": 0, "kv_bytes_free": 1 << 30},
                                "cluster": {"group": "hy4-tp2", "rank": 0, "profile": "turbo", "lockstep_slots": 1, "exact": False, "can_split": True},
                                "cluster_status": dict(cs),
                                "inflight": state.inflight[0], "forwarded": 1, "failed": 0,
                                "refused_at_dispatch": 0, "unverified_at_dispatch": 0,
                            },
                            {
                                "index": 1, "endpoint": ep1, "healthy": True,
                                "execution_identity": "strix-worker-v1|hy4|mock|turbo|hash",
                                "capacity": {"slots_total": 4, "slots_busy": state.inflight[1], "queue_depth": 0, "kv_bytes_free": 1 << 30},
                                "cluster": {"group": "hy4-tp2", "rank": 1, "profile": "turbo", "lockstep_slots": 1, "exact": False, "can_split": True},
                                "cluster_status": dict(cs),
                                "inflight": state.inflight[1], "forwarded": 1, "failed": 0,
                                "refused_at_dispatch": 0, "unverified_at_dispatch": 0,
                            },
                        ],
                    })
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["prompt"]
            max_tokens = int(body["max_tokens"])

            # Brief admission window so simultaneous barrier bursts are seen together before deciding mode
            time.sleep(0.015)
            with state.lock:
                total_inflight = state.inflight[0] + state.inflight[1]
                now = time.monotonic()
                if total_inflight == 0 and state.ownership == "local" and (now - state.last_local_end) >= 0.18:
                    # Rejoin local -> joint after dwell
                    state.ownership = "joint"
                    state.joins += 1
                    state.epoch += 1
                    state.control_tx_bytes += 224

                if total_inflight == 0 and state.ownership == "joint":
                    mode = "lockstep_pair"
                    replica = 0
                else:
                    mode = "replicated_dp"
                    if state.ownership == "joint":
                        state.ownership = "local"
                        state.splits += 1
                        state.epoch += 1
                        state.control_tx_bytes += 224
                    if state.inflight[0] < state.inflight[1]:
                        replica = 0
                    elif state.inflight[1] < state.inflight[0]:
                        replica = 1
                    else:
                        replica = state.rr_cursor % 2
                        state.rr_cursor += 1
                state.inflight[replica] += 1
                active_lanes = state.inflight[replica]
                state.ack[mode] += 1
                if len(prompt.split()) >= 100:
                    state.last_decision = {"prefill_ring": True, "ring_world": 2, "ring_windows": 2}
                corrupt = state.corrupt_c4 and (state.inflight[0] + state.inflight[1] >= 4)

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("X-Strix-Replica", str(replica))
                self.send_header("X-Strix-Cluster-Mode", mode)
                self.end_headers()
                _write_sse_completion(self.wfile, prompt, max_tokens, step_sleep=0.006, corrupt_id=corrupt)
                state.record_cycles(replica, max(1, active_lanes), n_cycles=4)
            finally:
                with state.lock:
                    state.inflight[replica] -= 1
                    if state.ownership == "local" and state.inflight[0] == 0 and state.inflight[1] == 0:
                        state.last_local_end = time.monotonic()

    router = ThreadingHTTPServer(("127.0.0.1", 0), RouterHandler)
    servers.append(router)
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for t in threads:
        t.start()
    return (
        f"http://127.0.0.1:{router.server_address[1]}",
        f"http://{ep0}",
        f"http://{ep1}",
        servers,
    )


class TestLiveHarness(unittest.TestCase):
    def test_pr2_dual_role_end_to_end_pass(self):
        state = MockClusterState()
        router_url, r0_url, r1_url, servers = start_mock_cluster(state)
        try:
            with tempfile.TemporaryDirectory() as td:
                log0 = Path(td) / "rank0.log"
                log1 = Path(td) / "rank1.log"
                out_json = Path(td) / "report.json"
                log0.write_text(
                    "serve startup stage=model_load begin_ns=100 end_ns=200\n"
                    "hy4 serve tp2 rank=0 route=usb4 AR85 slots=1 speculation=on drafters=mtp+dfly2+lookup "
                    "prompt=windows rows=1024 prefill_route=auto head=exact cluster_group=hy4-tp2 "
                    "drafter_mib=180 (mtp=120 dfly=60)\n"
                    "usb4 integrity: clean (4096 pieces out, 4096 in)\n",
                    encoding="utf-8",
                )
                log1.write_text(
                    "serve startup stage=model_load begin_ns=100 end_ns=210\n"
                    "hy4 serve tp2 rank=1 route=usb4 AR85 slots=1 speculation=on drafters=mtp+dfly2+lookup "
                    "prompt=windows rows=1024 prefill_route=auto head=exact cluster_group=hy4-tp2 "
                    "drafter_mib=180 (mtp=120 dfly=60)\n"
                    "usb4 integrity: clean (4096 pieces out, 4096 in)\n",
                    encoding="utf-8",
                )
                rc = pr2.main([
                    "--router", router_url,
                    "--rank0", r0_url,
                    "--rank1", r1_url,
                    "--solo", r0_url,
                    "--cluster-group", "hy4-tp2",
                    "--rank0-log", str(log0),
                    "--rank1-log", str(log1),
                    "--require-usb4-clean",
                    "--max-tokens", "12",
                    "--split-short-tokens", "6",
                    "--after-events", "2",
                    "--rejoin-margin-ms", "60",
                    "--ring-prompt-tokens", "160",
                    "--ring-max-tokens", "6",
                    "--exact",
                    "--out", str(out_json),
                ])
                self.assertEqual(rc, 0)
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertTrue(rep["ok"])
                self.assertTrue(rep["invariants"]["zero_reloads"]["ok"])
                self.assertEqual(rep["invariants"]["zero_reloads"]["reloads"], 0)
                self.assertTrue(rep["invariants"]["whole_drafter"]["ok"])
                self.assertTrue(rep["invariants"]["usb4_integrity"]["ok"])
                self.assertEqual(rep["invariants"]["usb4_integrity"]["status"], "clean")
                self.assertEqual(len(rep["phases"]), 6)
        finally:
            for s in servers:
                s.shutdown()
                s.server_close()

    def test_pr2_detects_whole_drafter_mismatch_and_usb4_repaired(self):
        state = MockClusterState(rank1_dfly_bytes=0)
        router_url, r0_url, r1_url, servers = start_mock_cluster(state)
        try:
            with tempfile.TemporaryDirectory() as td:
                log0 = Path(td) / "rank0.log"
                log1 = Path(td) / "rank1.log"
                out_json = Path(td) / "fail.json"
                log0.write_text("usb4 integrity: clean (100 pieces out, 100 in)\n", encoding="utf-8")
                log1.write_text("usb4 integrity: REPAIRED (100 pieces out, 99 in, resends=1)\n", encoding="utf-8")
                rc = pr2.main([
                    "--router", router_url,
                    "--rank0", r0_url,
                    "--rank1", r1_url,
                    "--cluster-group", "hy4-tp2",
                    "--rank0-log", str(log0),
                    "--rank1-log", str(log1),
                    "--max-tokens", "10",
                    "--split-short-tokens", "4",
                    "--after-events", "2",
                    "--rejoin-margin-ms", "60",
                    "--out", str(out_json),
                ])
                self.assertEqual(rc, 5)
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertFalse(rep["invariants"]["whole_drafter"]["ok"])
                self.assertFalse(rep["invariants"]["usb4_integrity"]["ok"])
        finally:
            for s in servers:
                s.shutdown()
                s.server_close()

    def test_pr2_dry_run_print_launch_emit_policy(self):
        self.assertEqual(pr2.main(["--dry-run"]), 0)
        self.assertEqual(pr2.main(["--print-launch"]), 0)
        with tempfile.TemporaryDirectory() as td:
            pol = Path(td) / "policy.json"
            self.assertEqual(pr2.main(["--emit-policy", str(pol)]), 0)
            data = json.loads(pol.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 1)
            self.assertTrue(data["allow_ring_prefill_dp_decode"])
            self.assertGreaterEqual(len(data["ring_curves"]), 2)

    def test_cohort_budget_compare_1x_and_2x_dp2(self):
        state = MockClusterState()
        router_url, r0_url, r1_url, servers = start_mock_cluster(state)
        try:
            with tempfile.TemporaryDirectory() as td:
                out_json = Path(td) / "budget.json"
                rc = budget.main([
                    "--mode", "compare",
                    "--solo", r0_url,
                    "--router", router_url,
                    "--workers", r0_url, r1_url,
                    "--concurrency", "1,2,4,8",
                    "--max-tokens", "8",
                    "--trials", "1",
                    "--strict-exact",
                    "--out", str(out_json),
                ])
                self.assertEqual(rc, 0)
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertTrue(rep["ok"])
                self.assertTrue(rep["ids_equal_all"])
                self.assertEqual(len(rep["topologies"]), 2)
                for topo in rep["topologies"]:
                    gf = topo["global_fit"]
                    self.assertIsNotNone(gf)
                    self.assertAlmostEqual(gf["fixed_ms"], 12.0, places=2)
                    self.assertAlmostEqual(gf["row_ms"], 0.85, places=2)
                    for row in topo["rows"]:
                        self.assertTrue(row["ids_equal_all"])
                        self.assertGreater(row["pure_decode_tok_s"], 0.0)
                        self.assertGreater(row["wall_clock_tok_s"], 0.0)
                        self.assertGreater(row["ttft_ms"], 0.0)
                # Replay test
                self.assertEqual(budget.main(["--replay-json", str(out_json)]), 0)
        finally:
            for s in servers:
                s.shutdown()
                s.server_close()

    def test_cohort_budget_strict_exact_catches_mismatch(self):
        state = MockClusterState(corrupt_c4=True)
        router_url, r0_url, r1_url, servers = start_mock_cluster(state)
        try:
            rc = budget.main([
                "--mode", "2x-dp2",
                "--router", router_url,
                "--workers", r0_url, r1_url,
                "--concurrency", "1,4",
                "--max-tokens", "8",
                "--strict-exact",
            ])
            self.assertEqual(rc, 3)
        finally:
            for s in servers:
                s.shutdown()
                s.server_close()


if __name__ == "__main__":
    unittest.main()
