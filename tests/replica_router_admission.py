"""Exercise policy admission with loopback workers that report their instance IDs."""

import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass  # The test may stop the router during a poll.

    def do_GET(self):
        status = {"state": "ready", "capacity": {"slots_total": 1}}
        if self.server.worker_id is not None:
            status["worker_instance_id"] = self.server.worker_id
        if self.server.execution is not None:
            status["execution_identity"] = self.server.execution
        body = json.dumps(status).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def worker(worker_id):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.worker_id = worker_id
        server.execution = None
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def run(router, description, a, b, refusal=None, pair=False):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    cmd = [router, "--description", str(description), "--listen", f"127.0.0.1:{port}",
           "--replica", f"http://127.0.0.1:{a.server_port}",
           "--replica", f"http://127.0.0.1:{b.server_port}", "--poll-ms", "20"]
    if pair:
        cmd.append("--pair")
        inspected = subprocess.run(cmd + ["--print-effective-config"], check=True, capture_output=True, text=True)
        assert json.loads(inspected.stdout)["pair_decode"] == "replica", inspected.stdout
        assert json.loads(inspected.stdout)["router"]["policy_preset"] == "optimal", inspected.stdout
        incumbent = subprocess.run(cmd + ["--preset", "incumbent", "--print-effective-config"], check=True,
                                   capture_output=True, text=True)
        assert json.loads(incumbent.stdout)["router"]["policy_preset"] == "incumbent", incumbent.stdout
    with (tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=description.parent) as log,
          subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc):
        def output():
            log.seek(0)
            return log.read()

        try:
            if refusal:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    raise AssertionError(f"router did not refuse {refusal}: {output()}") from exc
                log_text = output()
                assert proc.returncode == 1 and refusal in log_text, log_text
                assert "effective-multi-device" not in log_text, log_text
                return

            def await_health(count):
                deadline = time.monotonic() + 5
                while proc.poll() is None and time.monotonic() < deadline:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
                    try:
                        conn.request("GET", "/health")
                        if json.load(conn.getresponse())["replicas_healthy"] == count:
                            return
                    except OSError:
                        pass
                    finally:
                        conn.close()
                    time.sleep(0.02)
                raise AssertionError(f"router did not report {count} healthy workers: {output()}")

            await_health(2)
            b.worker_id = a.worker_id
            await_health(0)
            b.worker_id = "replacement"
            await_health(2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def router_status(router, a, b, *flags):
    """Start the router with policy flags and return its /router/status document."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    cmd = [router, "--listen", f"127.0.0.1:{port}", "--replica", f"http://127.0.0.1:{a.server_port}",
           "--poll-ms", "20", *flags]
    if b:
        cmd.extend(["--replica", f"http://127.0.0.1:{b.server_port}"])
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as proc:
        try:
            deadline = time.monotonic() + 5
            while proc.poll() is None and time.monotonic() < deadline:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
                try:
                    conn.request("GET", "/router/status")
                    return json.load(conn.getresponse())
                except OSError:
                    time.sleep(0.02)
                finally:
                    conn.close()
            raise AssertionError(f"router did not answer with {flags}: {proc.stderr.read() if proc.poll() is not None else ''}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def refused(router, a, b, needle, *flags):
    cmd = [router, "--replica", f"http://127.0.0.1:{a.server_port}", "--replica", f"http://127.0.0.1:{b.server_port}", *flags]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    assert done.returncode == 1 and needle in done.stderr, (flags, done.returncode, done.stderr)


def policy_switches(router, a, b):
    """The default is the optimal preset; --preset incumbent restores the counting placement; each policy has an on
    and an off switch."""
    default = router_status(router, a, b)
    assert default["policy_preset"] == "optimal" and default["work_policy"] == "priced", default
    assert default["slot_cap"] is True and default["idle_peer_guard"] is True, default
    assert default["kv_reservation"] == "worker-if-every-worker-publishes", default
    assert default["cohort_dilation"] == 0, default

    incumbent = router_status(router, a, b, "--preset", "incumbent")
    assert incumbent["work_policy"] == "count" and "work_aware" not in incumbent, incumbent
    assert incumbent["slot_cap"] is False and incumbent["idle_peer_guard"] is False, incumbent
    assert incumbent["cohort_dilation"] == 0 and incumbent["estimator_source"] == "off", incumbent
    assert incumbent["policy_preset"] == "incumbent" and incumbent["kv_reservation"] == "off", incumbent
    no_switches = router_status(router, a, b, "--no-work-aware", "--no-slot-cap", "--no-idle-peer-guard")
    assert no_switches["work_policy"] == "count" and no_switches["slot_cap"] is False, no_switches
    assert no_switches["idle_peer_guard"] is False and no_switches["policy_preset"] == "optimal", no_switches

    opted = router_status(router, a, b, "--work-aware=priced", "--slot-cap", "--idle-peer-guard",
                          "--cohort-dilation", "0.03", "--guard-min-prefix-tokens", "1024", "--guard-cost-ratio", "0.9",
                          "--queue-aging-tokens-per-ms", "4", "--estimator-warmup-samples", "2",
                          "--estimator-stale-placements", "16", "--max-queued", "8", "--queue-timeout-ms", "1000")
    assert opted["work_policy"] == "priced" and opted["work_aware"] is True, opted
    assert opted["slot_cap"] is True and opted["idle_peer_guard"] is True, opted
    assert abs(opted["cohort_dilation"] - 0.03) < 1e-12 and opted["estimator_source"] == "sse-token-events", opted

    # --work-aware keeps the meaning it had before the priced policy existed: token sums.
    for flag in ("--work-aware", "--work-aware=tokens"):
        tokens = router_status(router, a, b, flag)
        assert tokens["work_policy"] == "tokens" and tokens["work_aware"] is True, tokens

    # Each off switch restores the default after its on switch.
    off = router_status(router, a, b, "--work-aware=priced", "--no-work-aware", "--slot-cap", "--no-slot-cap",
                        "--idle-peer-guard", "--no-idle-peer-guard")
    assert off["work_policy"] == "count" and off["slot_cap"] is False and off["idle_peer_guard"] is False, off

    # --preset optimal: the three policies and the every-worker KV credit in one switch; an explicit off switch wins.
    optimal = router_status(router, a, b, "--preset", "optimal")
    assert optimal["policy_preset"] == "optimal" and optimal["work_policy"] == "priced", optimal
    assert optimal["slot_cap"] is True and optimal["idle_peer_guard"] is True, optimal
    assert optimal["kv_reservation"] == "worker-if-every-worker-publishes", optimal
    assert "kv_bytes_per_token" not in optimal, optimal  # these workers publish no KV layout
    trimmed = router_status(router, a, b, "--no-slot-cap", "--preset=optimal")
    assert trimmed["slot_cap"] is False and trimmed["work_policy"] == "priced", trimmed
    shown = subprocess.run([router, "--replica", f"http://127.0.0.1:{a.server_port}",
                            "--replica", f"http://127.0.0.1:{b.server_port}", "--preset", "optimal",
                            "--print-effective-config"], check=True, capture_output=True, text=True, timeout=10)
    policy = json.loads(shown.stdout)["router"]
    assert policy["policy_preset"] == "optimal" and policy["work_policy"] == "priced", policy
    refused(router, a, b, "--preset: expected optimal or incumbent", "--preset", "fast")

    refused(router, a, b, "--work-aware: expected tokens or priced", "--work-aware=fast")
    refused(router, a, b, "--cohort-dilation: expected a number", "--cohort-dilation", "-1")
    refused(router, a, b, "--cohort-dilation: expected a number", "--cohort-dilation", "nan")
    refused(router, a, b, "--guard-cost-ratio: expected a number", "--guard-cost-ratio", "0")
    refused(router, a, b, "--queue-aging-tokens-per-ms: expected a number", "--queue-aging-tokens-per-ms", "x")


def adaptive_admission(router, a, b, description):
    calibration = description.with_suffix(".json")
    policy = dict(version=1, execution_identity=a.execution, profile="fast", memory_fit_single_node=True,
                  local_ms=[10, 12], lockstep_ms=[7, 11], min_gain=0.03, prefix_credit=0.5,
                  prefill_ms_per_ktok=100, pair_setup_ms=1, long_prefill_tokens=4096)
    calibration.write_text(json.dumps(policy), encoding="utf-8")
    flags = ["--adaptive-cluster", str(calibration)]
    doc = router_status(router, a, b, *flags)
    assert doc["execution_identity"] == policy["execution_identity"], doc
    assert doc["adaptive_cluster"]["policy"]["local_ms"] == [10, 12], doc
    assert sum(doc["adaptive_cluster"]["acknowledged"].values()) == 0, doc
    # Offline inspection must succeed without touching either worker.
    cmd = [router, "--replica", "127.0.0.1:1", "--replica", "127.0.0.1:2", "--description", str(description),
           "--profile", "fast", "--print-effective-config", *flags]
    shown = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5)
    assert json.loads(shown.stdout)["router"]["adaptive_cluster"]["profile"] == "fast", shown.stdout
    refused(router, a, b, "profile differs", *flags, "--description", str(description), "--profile", "exact")
    refused(router, a, b, "positive aging", *flags, "--queue-aging-tokens-per-ms", "0")
    calibration.write_text(json.dumps(dict(policy, execution_identity="stale")), encoding="utf-8")
    refused(router, a, b, "calibration does not match", *flags)
    calibration.write_text(json.dumps(dict(policy, memory_fit_single_node=False, lockstep_ms=[])), encoding="utf-8")
    refused(router, a, b, "one sharded leader", *flags)
    pinned = router_status(router, a, None, *flags)
    assert not pinned["adaptive_cluster"]["policy"]["memory_fit_single_node"], pinned
    assert len(pinned["replicas"]) == 1, pinned


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp, worker("first") as a, worker("first") as b:
        description = Path(temp) / "model.toml"
        description.write_text("name = 'router-test'\n[multi_device]\nversion = 1\ndefault = 'replica'\n"
                               "[multi_device.forms.replica]\nranks = 2\n", encoding="utf-8")
        run(sys.argv[1], description, a, b, "worker instance is already configured")
        b.worker_id = None
        run(sys.argv[1], description, a, b, "worker_instance_id")
        b.worker_id = "second"
        run(sys.argv[1], description, a, b)
        run(sys.argv[1], description, a, b, "execution_identity", pair=True)
        a.execution, b.execution = "pack|fast", "pack|exact"
        run(sys.argv[1], description, a, b, "execution_identity differs", pair=True)
        b.execution = a.execution
        run(sys.argv[1], description, a, b, pair=True)
        with worker("third") as c, worker("fourth") as d:
            c.execution = d.execution = a.execution
            status = router_status(sys.argv[1], a, b, "--pair", "--description", str(description),
                                   "--replica", f"127.0.0.1:{c.server_port}",
                                   "--replica", f"127.0.0.1:{d.server_port}")
            assert len(status["replicas"]) == 4, status
        policy_switches(sys.argv[1], a, b)
        adaptive_admission(sys.argv[1], a, b, description)
    print("replica router admission passed for worker identity, replacement, presets and cluster calibration")
