"""Measure a dedicated Nano C=8 server with STRIX_SERVE_ROUTE_COUNTERS=1.

Supply a JSON array of eight distinct user strings in lane order. Reuse the
same file across runs. For a CLI control use the same rendered token IDs,
profile, graph policy and lengths, MTP off. CLI decode-only rates have a
different denominator. Store receipts outside the repository.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier
import time
from urllib.request import Request, urlopen

LANES = 8
LIMIT = 400
RATE = 221.1
WALL = 14.4731


def read_stream(lines, start):
    first = usage = None
    data = []
    for raw in lines:
        line = raw.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip())
        if line or not data:
            continue
        received = time.perf_counter_ns() - start
        payload = b"\n".join(data)
        data.clear()
        if payload == b"[DONE]":
            if first is None or usage is None:
                raise ValueError("missing first content or usage")
            count = usage["completion_tokens"]
            if type(count) is not int or not 0 < count <= LIMIT:
                raise ValueError("invalid completion count")
            return dict(ttft_ns=first, wall_ns=received, completion_tokens=count,
                        prompt_tokens=usage["prompt_tokens"])
        event = json.loads(payload)
        if "error" in event:
            raise ValueError("server returned an SSE error")
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices", []):
            if first is None and choice.get("delta", {}).get("content"):
                first = received
    raise ValueError("stream ended before [DONE]")


def graph_delta(before, after):
    if after["finished_requests"] - before["finished_requests"] != LANES:
        raise ValueError("expected exactly eight finished requests")
    old, new = before["graphs"], after["graphs"]
    if not old or old.keys() != new.keys():
        raise ValueError("graph routes changed or missing")
    result = {}
    for route, row in new.items():
        if row.keys() != old[route].keys() or not {"captures", "launches", "replays"} <= row.keys():
            raise ValueError("inconsistent graph counters")
        result[route] = {key: value - old[route][key] for key, value in row.items()}
        if min(result[route].values()) < 0:
            raise ValueError("graph counters reset")
    return result


def summarize(streams, before, after):
    total = sum(s["completion_tokens"] for s in streams)
    wall = max(s["wall_ns"] for s in streams) / 1e9
    rate = total / wall
    complete = len(streams) == LANES and total == LANES * LIMIT
    return dict(streams=streams, completion_tokens=total, wall_s=wall,
                barrier_to_last_tok_s=rate, graph_delta=graph_delta(before, after),
                snapshots=[before, after], exceeds_target=(
                    wall < WALL and rate > RATE if complete else None))


def sweep(requests):
    start = []
    gate = Barrier(LANES, action=lambda: start.append(time.perf_counter_ns()), timeout=30)

    def worker(request):
        gate.wait()
        with urlopen(request, timeout=180) as response:
            return read_stream(response, start[0])

    with ThreadPoolExecutor(LANES) as pool:
        return list(pool.map(worker, requests))


def measure(base, bodies, repeats):
    def get(path):
        with urlopen(base + path, timeout=10) as response:
            return json.load(response)

    def snapshot(expected):
        deadline = time.monotonic() + 5
        while True:
            counts = get("/stats")["route_counters"]
            if counts["finished_requests"] == expected:
                return counts
            if counts["finished_requests"] > expected or time.monotonic() >= deadline:
                raise ValueError(f"need a dedicated fresh server, expected snapshot {expected}")
            time.sleep(0.05)

    status = get("/status")
    if status["slots"] != LANES or status["mtp"] or not status["use_graph"]:
        raise ValueError("expected eight slots, MTP off and graphs on")
    before = snapshot(0)
    results = []
    for index in range(repeats + 1):
        requests = [Request(base + "/v1/chat/completions", body,
                            {"Content-Type": "application/json"}) for body in bodies]
        streams = sweep(requests)
        after = snapshot((index + 1) * LANES)
        if index:
            if [s["prompt_tokens"] for s in streams] != lengths:
                raise ValueError("prompt token lengths changed across sweeps")
            results.append(summarize(streams, before, after))
        else:
            lengths = [s["prompt_tokens"] for s in streams]
        before = after
    return dict(server={k: status[k] for k in ("slots", "mtp", "use_graph", "ctx",
                                              "prefill_chunk", "profile") if k in status},
                trials=results)


def markdown(report):
    target = report["target"]
    lines = ["# C=8 HTTP SSE", "", f"Directional target ({target['label']}) for 3200 tokens "
             f"is {RATE} tok/s in {WALL} s. CLI decode-only rates are excluded.",
             "", f"Request SHA-256 `{report['request_sha256']}`", "",
             "Times start at barrier release. TTFT uses first nonempty content. "
             "Wall ends at [DONE]. Zero deltas do not establish eager execution."]
    if report["dry_run"]:
        lines.append(f"\nDry run only. One warm-up and {report['repeats']} timed sweeps planned.")
    for i, trial in enumerate(report["trials"], 1):
        a, b = trial["snapshots"]
        verdict = {None: "Incomplete", True: "Above target", False: "Target not exceeded"}
        lines.extend(["", f"## Sweep {i}", "",
                      f"{trial['completion_tokens']} tokens in {trial['wall_s']:.9f} s, "
                      f"{trial['barrier_to_last_tok_s']:.4f} tok/s. {verdict[trial['exceeds_target']]}.",
                      "", "| Lane | TTFT ns | Wall ns | Prompt | Completion |",
                      "|---:|---:|---:|---:|---:|"])
        for lane, s in enumerate(trial["streams"]):
            lines.append(f"| {lane} | {s['ttft_ns']} | {s['wall_ns']} | "
                         f"{s['prompt_tokens']} | {s['completion_tokens']} |")
        lines.extend(["", f"Graph counters ({b['finished_requests']} minus {a['finished_requests']})",
                      "", "```json", json.dumps(trial["graph_delta"], indent=2), "```"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="nemochonk_nano_95b")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--reference-name", default="v0.7.1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="directory for receipt.json and receipt.md")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1 or (not args.dry_run and not (args.prompts and args.output)):
        parser.error("use positive repeats and supply --prompts and --output for live runs")
    try:
        prompts = (json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts
                   else [f"Dry run lane {i}" for i in range(LANES)])
        if (not isinstance(prompts, list) or len(prompts) != LANES
                or not all(isinstance(p, str) and p.strip() for p in prompts)
                or len(set(prompts)) != LANES):
            parser.error("expected eight distinct nonempty strings")
        bodies = [json.dumps(dict(model=args.model, messages=[dict(role="user", content=p)],
                                  max_tokens=LIMIT, temperature=0, stream=True,
                                  stream_options=dict(include_usage=True))).encode() for p in prompts]
        report = dict(dry_run=args.dry_run, model=args.model, repeats=args.repeats,
                      lanes=LANES, max_tokens=LIMIT, trials=[],
                      request_sha256=hashlib.sha256(b"\n".join(bodies)).hexdigest(),
                      target=dict(label=args.reference_name, tok_s=RATE, wall_s=WALL,
                                  tokens=LANES * LIMIT))
        if not args.dry_run:
            report.update(measure(args.base_url.rstrip("/"), bodies, args.repeats))
        encoded = json.dumps(report, indent=2) + "\n"
        summary = markdown(report)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "receipt.json").write_text(encoded, encoding="utf-8")
            (args.output / "receipt.md").write_text(summary, encoding="utf-8")
        else:
            print(encoded, summary)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
