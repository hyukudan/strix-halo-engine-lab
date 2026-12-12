#!/usr/bin/env python3
"""Local client for an operator-started cluster. No launch, remote shell or topology changes.

Run --dry-run to inspect the matrix without connecting. The results are private
JSON lines. Identity capture precedes timing. SSE content gaps, within-worker
committed publication intervals and whole-burst wall throughput stay separate.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve_bench as bench  # noqa: E402


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="print the plan, no file reads or network")
    p.add_argument("--collect-prices", action="store_true",
                   help="capture static endpoints before starting a router, with no automatic promotion")
    p.add_argument("--baseline", help="incumbent router base URL")
    p.add_argument("--url", help="adaptive router base URL")
    p.add_argument("--solo", help="one whole worker for the one-node comparison")
    p.add_argument("--joint", help="optional static joint endpoint for the same identity")
    short = p.add_mutually_exclusive_group()
    short.add_argument("--prompt-file", action="append", type=Path, help="repeat for distinct short prompts")
    short.add_argument("--prompt-ids-file", action="append", type=Path, help="repeat for JSON token ID arrays")
    long = p.add_mutually_exclusive_group()
    long.add_argument("--long-prompt-file", type=Path)
    long.add_argument("--long-prompt-ids-file", type=Path, help="JSON array of pretokenized completion input")
    p.add_argument("--long-tokens", type=int, help="verify the long input's actual usage.prompt_tokens")
    p.add_argument("--concurrency", type=bench.int_list, default=bench.int_list("1,2,3,4,5,6,7,8,12,16"))
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--short-tokens", type=int, default=8, help="output limit for a late arrival")
    p.add_argument("--after-events", type=int, default=2, help="wait for this many content events from each incumbent")
    p.add_argument("--rounds", type=int, default=1, help="number of ABBA blocks, alternating order")
    p.add_argument("--timeout", type=float, default=1200)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--require-split", action="store_true", help="require both ranks to report a physical split")
    p.add_argument("--require-emissions", action="store_true", help="fail if a timing stream lacks committed timestamps")
    p.add_argument("--run-info", type=Path, help="private JSON with build, profile and node observations")
    p.add_argument("--out", type=Path, help="new private .jsonl file, never overwritten")
    args = p.parse_args(argv)
    if (args.rounds < 1 or args.short_tokens < 1 or args.after_events < 1 or
            args.short_tokens + args.after_events >= args.max_tokens or
            not 0 < args.timeout < math.inf or any(not 1 <= c <= 256 for c in args.concurrency) or
            (args.long_tokens is not None and args.long_tokens <= 0)):
        p.error("require positive limits, time for the transition, and concurrency in 1..256")
    if args.chat and (args.prompt_ids_file or args.long_prompt_ids_file):
        p.error("token IDs require the completions endpoint")
    if args.collect_prices:
        args.require_emissions = True
        if args.url or args.baseline or args.require_split:
            p.error("--collect-prices takes static endpoints only")
    if not args.dry_run:
        if not all((args.prompt_file or args.prompt_ids_file, args.long_prompt_file or args.long_prompt_ids_file,
                    args.run_info, args.out)):
            p.error("provide both prompts, --run-info and --out (or --dry-run)")
        if args.collect_prices and not (args.solo or args.joint):
            p.error("specify a static --solo or --joint endpoint")
        if not args.collect_prices and not (args.url and args.baseline):
            p.error("provide --url and --baseline for a comparison")
    return args


def matrix(args):
    # (name, number of simultaneous incumbents, late arrival)
    cases = [("burst", width, None) for width in dict.fromkeys(args.concurrency)] + [("long", 1, None)]
    if not args.collect_prices:
        cases.extend([("split", 1, "short"), ("mixed", 1, "long"), ("mixed", 2, "long")])
    return cases


def static_window(requests):
    """Intersect the active periods of one static owner with one publication clock."""
    begin = max(r["committed_ns"][0] for r in requests)
    end = min(r["committed_ns"][-1] for r in requests)
    work = [sum(n for stamp, n in zip(r["committed_ns"], r["committed_counts"]) if begin < stamp <= end)
            for r in requests]
    if end <= begin or not all(work):
        return {}  # no full-width price, even if aggregate wall throughput is high
    ms = (end - begin) / 1e6
    return dict(active_ms=ms, active_tokens_min=min(work), user_ms_per_token=ms * len(work) / sum(work),
                slowest_ms_per_token=ms / min(work))


def status(url, router, timeout=30):
    raw = bench.get_status(url, "/router/status" if router else "/api/status", timeout)
    if not isinstance(raw, dict):
        raise ValueError("unavailable status")
    # Keep counters and capacities. Omit endpoint labels, identities and paths.
    out = {k: raw[k] for k in ("status_sweep", "queued", "queue_timeouts", "queue_rejected", "unplaced",
                                "capacity", "cluster_status") if k in raw}
    members = raw.get("replicas", [])
    if any(not row.get("healthy") for row in members):
        raise ValueError("unhealthy worker during campaign")
    identities = {w["execution_identity"] for w in [raw, *members] if w.get("execution_identity")}
    if len(identities) > 1:
        raise ValueError("inconsistent execution identities")
    profiles = set()
    for worker in [raw, *members]:
        cluster = worker.get("cluster")
        if isinstance(cluster, dict) and "profile" in cluster:
            profiles.add(cluster["profile"])
        if "profile" in worker:
            profiles.add(worker["profile"])
    if identities:
        identity = identities.pop()
        out["identity_sha256"] = hashlib.sha256(identity.encode()).hexdigest()
        if identity.startswith("strix-worker-v1|"):
            parts = identity.split("|", 4)
            if len(parts) != 5 or not all(parts[1:4]):
                raise ValueError("invalid worker execution identity")
            profiles.add(parts[3])
    if "adaptive_cluster" in raw:
        out["adaptive_cluster"] = {k: v for k, v in raw["adaptive_cluster"].items() if k != "policy"}
        if "policy" in raw["adaptive_cluster"]:
            policy = raw["adaptive_cluster"]["policy"]
            out["policy_sha256"] = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
            profiles.add(policy["profile"])
    if len(profiles) > 1:
        raise ValueError("inconsistent numerical profiles")
    if profiles:
        out["profile"] = profiles.pop()
    out["replicas"] = [{k: row[k] for k in ("index", "healthy", "capacity", "inflight", "forwarded",
                       "failed", "refused_at_dispatch", "unverified_at_dispatch", "phase_prompt_rows",
                       "cluster_status", "prefill_tokens_inflight") if k in row} for row in members]
    return out


def fresh_status(url, timeout):
    # An interleaved arm may have just used the same workers. A sweep that
    # started during its burst can still show that work as external load.
    # Require a full fresh sweep and empty ledgers outside the timing window.
    deadline = time.monotonic() + timeout
    current = status(url, True, timeout)
    target = current["status_sweep"] + 2
    while True:
        busy = current.get("queued") or any(
            r["inflight"] or r["capacity"]["slots_busy"] or r["capacity"]["queue_depth"]
            for r in current["replicas"])
        if current["status_sweep"] >= target and not busy:
            return current
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("no fresh idle worker observations")
        time.sleep(min(0.05, remaining))
        current = status(url, True, remaining)


def verify_split(before, after, requests):
    if ([r["mode"] for r in requests] != ["lockstep_pair", "replicated_dp"] or
            {r["placement"] for r in requests} != {"0", "1"}):
        raise ValueError("stagger did not execute joint then local on opposite ranks")
    if len(before["replicas"]) != 2 or len(after["replicas"]) != 2:
        raise ValueError("split requires both physical ranks")
    epochs = set()
    for pre, post in zip(before["replicas"], after["replicas"]):
        a, b = pre["cluster_status"], post["cluster_status"]
        joins = b["joins"] - a["joins"]
        declines = b["declined"] - a["declined"]
        # Version 1 exchanges two 112-byte votes per attempt. An idle local
        # pair must join once before serving A. The split leaves A local.
        if (pre["index"] != post["index"] or a["ownership"] not in ("joint", "local") or
                b["ownership"] != "local" or joins != int(a["ownership"] == "local") or declines < 0 or
                b["splits"] - a["splits"] != 1 or b["epoch"] - a["epoch"] != 1 + joins or
                b["state_tx_bytes"] != a["state_tx_bytes"] or
                b["control_tx_bytes"] - a["control_tx_bytes"] != 224 * (1 + joins + declines)):
            raise ValueError("unverified split or state bytes in ownership protocol")
        epochs.add((a["epoch"], b["epoch"], declines))
    if len(epochs) != 1:
        raise ValueError("ranks disagree on ownership")


def late_burst(url, inputs, args, extra):
    width = len(inputs) - 1
    ready = [threading.Event() for _ in range(width)]
    start = threading.Barrier(width)

    def decode(i):
        start.wait(timeout=args.timeout)
        try:
            return bench.stream_request(url, bench.request_body(inputs[i], args.max_tokens,
                args.chat, extra), args.timeout,
                on_content=lambda count: ready[i].set() if count == args.after_events else None)
        finally:
            ready[i].set()  # do not hang on EOS or a refused request

    with ThreadPoolExecutor(max_workers=width + 1) as pool:
        running = [pool.submit(decode, i) for i in range(width)]
        deadline = time.monotonic() + args.timeout
        if not all(signal.wait(max(0, deadline - time.monotonic())) for signal in ready):
            raise TimeoutError("no content for the requested stagger")
        late = bench.stream_request(url, bench.request_body(inputs[-1], args.short_tokens, args.chat, extra),
                                    args.timeout)
        return [task.result() for task in running] + [late]


def summarize(events, case, args, identity):
    name, width, late = case
    for event in events:
        if (event.get("error") or not event.get("finished") or not event.get("token_times") or
                not event.get("tokens") or not event.get("prompt_tokens")):
            raise ValueError("incomplete stream, usage or request failure")
        if identity and (event.get("ids_count") != event["tokens"] or not event.get("ids_sha256")):
            raise ValueError("complete output token IDs unavailable")
        if (not identity and (args.require_emissions or event.get("emission_trace_present"))
                and not event.get("emission_trace_valid")):
            raise ValueError("committed publication timestamps incomplete")
    if args.long_tokens and (late == "long" or name == "long") and events[-1]["prompt_tokens"] != args.long_tokens:
        raise ValueError("long prompt token count differs from the declared size")
    if late:
        arrival = events[-1]["arrival"]
        for e in events[:width]:
            if (len(e["token_times"]) <= args.after_events or
                    not e["token_times"][args.after_events - 1] <= arrival < e["token_times"][-1]):
                raise ValueError("stagger did not overlap active decode")
        if name == "split" and events[-1]["finished"] >= events[0]["token_times"][-1]:
            raise ValueError("no observed return to C1")
    metrics = bench.burst_metrics(events)
    # Never pool timestamps from the two servers. Only the client's monotonic
    # clock has one common origin. A token publication is not an SSE event.
    detail = metrics["requests_detail"]
    gaps = [b - a for e in events[:width] for a, b in zip(e["token_times"], e["token_times"][1:])]
    metrics["incumbent_content_gap_p99_s"] = bench.percentile(gaps, 99)
    metrics["ttft_p90_s"] = bench.percentile(metrics["ttft_samples_s"], 90)
    metrics.pop("sum_per_request_tok_s", None)
    metrics.pop("peak_1s_tok_s", None)  # unrelated absolute steady clocks across workers
    for row, event in zip(detail, events):
        row["placement"] = event.get("replica")
        row["mode"] = event.get("cluster_mode")
        row["content_times"] = event["token_times"]
        if event.get("emission_trace_valid"):
            row["committed_ns"] = event["emission_times_ns"]
            row["committed_counts"] = event["emission_counts"]
        row["prompt_rows_per_ttft_s"] = row["prompt_tokens"] / row["ttft_s"] if row["ttft_s"] else None
    rates = [row["decode_tok_s"] for row in detail]
    if all(rates) and len(metrics["publication_bases"]) == 1:
        metrics["jain_decode"] = sum(rates) ** 2 / (len(rates) * sum(x*x for x in rates))
    return metrics


def sample(arm, base, case, prompts, long_prompt, args, identity):
    name, width, late = case
    router = arm in ("baseline", "adaptive")
    physical = args.require_split and name == "split" and arm == "adaptive"
    before = fresh_status(base, args.timeout) if router else status(base, router)
    if arm == "adaptive" and "adaptive_cluster" not in before:
        raise ValueError("candidate did not report adaptive routing")
    endpoint = base + ("/v1/chat/completions" if args.chat else "/v1/completions")
    extra = {"return_token_ids": True} if identity else {"return_token_emissions": True}
    inputs = [long_prompt] if name == "long" else [prompts[i % len(prompts)] for i in range(width)]
    if late:
        inputs.append(long_prompt if late == "long" else prompts[-1])
        events = late_burst(endpoint, inputs, args, extra)
    else:
        events = bench.run_burst(endpoint, inputs, width,
                                 args.short_tokens if name == "long" else args.max_tokens, args.chat, extra, args.timeout)
    if len(events) != len(inputs):
        raise ValueError("request count mismatch")
    for i, (prompt, event) in enumerate(zip(inputs, events), 1):
        # A broken stream can lack usage altogether. Identify the affected
        # request without writing endpoint names or server error text.
        if event.get("error") or not event.get("finished"):
            raise ValueError(f"{arm} {name} C{len(inputs)} request {i} failed or ended before completion")
        if isinstance(prompt, list) and event.get("prompt_tokens") != len(prompt):
            raise ValueError("pretokenized prompt length mismatch")
    after = fresh_status(base, args.timeout) if physical else status(base, router)
    if any(before.get(k) != after.get(k) for k in ("identity_sha256", "policy_sha256", "profile")):
        raise ValueError("execution identity or calibration changed during capture")
    metrics = summarize(events, case, args, identity)
    if args.collect_prices and not identity:
        if name == "burst":
            metrics.update(static_window(metrics["requests_detail"]))
        else:
            row = metrics["requests_detail"][0]
            metrics["observed_ttft_ms_per_ktok"] = row["ttft_s"] * 1e6 / row["prompt_tokens"]
    if arm == "adaptive":
        start = before["adaptive_cluster"]["acknowledged"]
        end = after["adaptive_cluster"]["acknowledged"]
        observed = Counter(row["mode"] for row in metrics["requests_detail"])
        if (not all(observed) or set(start) != set(end) or not set(observed).issubset(end) or
                any(end[k] - start[k] != observed[k] for k in end)):
            raise ValueError("adaptive admissions do not account for the complete burst")
        if physical:
            verify_split(before, after, metrics["requests_detail"])
            metrics["physical_split_observed"] = True
    return dict(arm=arm, case=name, concurrency=len(events), before=before, after=after, metrics=metrics)


def run_info(args):
    info = json.loads(args.run_info.read_text(encoding="utf-8"))
    if not info.get("build") or info.get("profile") not in ("exact", "base", "fast", "turbo"):
        raise ValueError("supply the build and numerical reference class")
    nodes = info.get("nodes", [])
    keys = ("hardware", "power", "kernel", "amdgpu_iommu_perfopt")
    if len(nodes) != 2 or not all(isinstance(n, dict) and all(n.get(k) is not None and
                                  str(n[k]).strip() for k in keys) for n in nodes):
        raise ValueError("supply both hardware, power, kernel and IOMMU observations")
    return dict(build=info["build"], profile=info["profile"], nodes=[{k: n[k] for k in keys} for n in nodes])


def run(args, write):
    arms = {} if args.collect_prices else {"baseline": args.baseline, "adaptive": args.url}
    if args.solo:
        arms["solo"] = args.solo
    if args.joint:
        arms["joint"] = args.joint
    for key, base in arms.items():
        parsed = urlsplit(base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("supply HTTP base URLs")
        arms[key] = base.rstrip("/")
    prompts = ([bench.load_prompt_ids(f) for f in args.prompt_ids_file] if args.prompt_ids_file else
               [f.read_text(encoding="utf-8") for f in args.prompt_file])
    long_prompt = (bench.load_prompt_ids(args.long_prompt_ids_file) if args.long_prompt_ids_file else
                   args.long_prompt_file.read_text(encoding="utf-8"))
    if isinstance(long_prompt, list) and args.long_tokens and args.long_tokens != len(long_prompt):
        raise ValueError("long ID array length differs from --long-tokens")
    if not all(prompts + [long_prompt]):
        raise ValueError("empty prompt")
    info = run_info(args)
    write(dict(kind="plan", schema="strix.adaptive-cluster.v1", info=info, arms=list(arms),
               cases=matrix(args), rounds=args.rounds, max_tokens=args.max_tokens, short_tokens=args.short_tokens,
               after_events=args.after_events, chat=args.chat, collect_prices=args.collect_prices, require_split=args.require_split,
               require_emissions=args.require_emissions,
               prompt_sha256=[hashlib.sha256(json.dumps(t, ensure_ascii=False, separators=(",", ":")).encode())
                              .hexdigest() for t in prompts + [long_prompt]]))
    signatures = {}

    def capture(arm, case, identity):
        row = sample(arm, arms[arm], case, prompts, long_prompt, args, identity)
        snapshot = row["before"]
        if snapshot.get("profile") != ("exact" if info["profile"] == "base" else info["profile"]):
            raise ValueError(f"{arm} profile missing or differs from run profile")
        signature = snapshot.get("identity_sha256"), snapshot.get("policy_sha256")
        if signatures.setdefault(arm, signature) != signature:
            raise ValueError("execution identity or calibration changed between captures")
        return row

    for arm in arms:
        capture(arm, ("burst", 1, None), True)  # discard load cost
        if not signatures[arm][0]:
            raise ValueError("capture requires a published execution identity")
        if len({signature[0] for signature in signatures.values()}) != 1:
            raise ValueError("all arms must have matching execution identities")
    for case in matrix(args):
        # A static one-lane reference cannot exhibit a live split. Keep it
        # for the independent decode and long-prefill comparison rows.
        eligible = {k: v for k, v in arms.items() if not case[2] or k in ("baseline", "adaptive")}
        reference = None
        for arm in eligible:
            row = capture(arm, case, True)
            ids = row["metrics"]["ids_sha256"]
            write(dict(kind="identity", **row))
            if reference is not None and ids != reference:
                raise ValueError("output ID mismatch between arms")
            reference = ids
        costs = {key: [] for key in eligible}
        order = list(eligible)
        for block in range(args.rounds):
            forward = order[::-1] if block % 2 else order
            for arm in forward + forward[::-1]:
                row = capture(arm, case, False)
                write(dict(kind="timing", block=block, **row))
                costs[arm].append(row["metrics"])
        medians = {}
        for arm, captures in costs.items():
            medians[arm] = {}
            for key in ("end_to_end_tok_s", "ttft_p50_s", "ttft_p99_s", "incumbent_content_gap_p99_s",
                        "itl_p99_s", "per_request_decode_tok_s_min", "user_ms_per_token", "slowest_ms_per_token",
                        "active_tokens_min", "observed_ttft_ms_per_ktok"):
                values = [r[key] for r in captures if r.get(key) is not None]
                medians[arm][key] = statistics.median(values) if len(values) == len(captures) else None
            if case[0] == "long":
                medians[arm]["prompt_rows_per_ttft_s"] = statistics.median(
                    r["requests_detail"][0]["prompt_rows_per_ttft_s"] for r in captures)
        if args.collect_prices:
            write(dict(kind="observed_prices", case=case, medians=medians))
            continue
        ratios = {}
        for arm in eligible:
            if arm == "adaptive":
                continue
            ratios[arm] = {k: medians["adaptive"][k] / v for k, v in medians[arm].items()
                           if v and medians["adaptive"][k] is not None}
        write(dict(kind="summary", case=case, medians=medians, adaptive_over=ratios))


def main(argv=None):
    args = arguments(argv)
    if args.dry_run:
        print(json.dumps(dict(cases=matrix(args), rounds=args.rounds, after_events=args.after_events)))
        return 0
    with args.out.open("x", encoding="utf-8") as output:
        def write(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
        try:
            run(args, write)
        except (ValueError, KeyError, TypeError, IndexError, OSError, threading.BrokenBarrierError) as exc:
            write(dict(kind="incomplete", reason=str(exc) if isinstance(exc, ValueError) else type(exc).__name__))
            return 1
        write(dict(kind="complete"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
