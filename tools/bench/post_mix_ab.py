#!/usr/bin/env python3
"""Local HIP draft, prefill, bounded prefix and chat tool A/B. Run from a clean checkout on an idle device.

Run --help for inputs. The build check needs no device. A live run compiles and checks the
production tap owner before starting the engine. All receipts, logs and prompts stay private.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from serve_bench import sse_data, validate_emission_trace
import chat_tool_stream

SWITCH = {
    "ring": "STRIX_DFLASH_TAP_RING",
    "batch": "STRIX_DFLASH_TAP_BATCH",
    "tail": "STRIX_DFLASH_TAP_TAIL",
    "feedback": "STRIX_DFLASH_SURVIVAL_FEEDBACK",
    "mtp-feedback": "STRIX_MTP_SURVIVAL_FEEDBACK",
    "tools": "STRIX_SERVE_TOOL_DELTAS",
    "replay": "STRIX_PREFIX_CACHE_REPLAY_TAIL",
    "tile": "STRIX_PROMPT_TILE_MAX",
}
DRAFT_ARMS = ("ring", "batch", "tail", "feedback")
BURST_ID = "burst-depth-b4-b8-b16-dinkelbach-v1"
MTP_FEEDBACK_ID = "mtp-burst-survival-feedback@1"
PREFILL_ID = ("prefill_identity", "prefill_identity_hash", "prefill_options_active")
LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DIAGNOSTICS = (
    "STRIX_PREFIX_CACHE_DIGEST", "STRIX_PREFIX_CACHE_DIGEST_COMPONENTS",
    "STRIX_FINAL_STATE_DIGEST", "STRIX_PROMPT_STATE_DIGEST", "STRIX_MTP_STEP_LOGITS_DIGEST",
)
SHA = re.compile(r"[0-9a-f]{64}")
SUMMARY = re.compile(r"mtp-step-logits summary stream=(\S+) begin=(\d+) end=(\d+) count=(\d+) "
                     r"vocab=(\d+) coverage=(\S+) sha256=(\S+)")
STEPS = re.compile(r"mtp-step-logits committed stream=(\S+) position=(\d+) vocab=(\d+) sha256=(\S+)")
POINTS = ("block_input", "post_mix_stream0", "post_mix_stream_mean")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command(argv, env=None, log=None):
    run = subprocess.run(argv, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, check=False)
    if log is not None:
        log.write_text(run.stdout, encoding="utf-8")
    require(run.returncode == 0, f"{argv[0]} exited {run.returncode}\n{run.stdout[-1200:]}")
    return run.stdout.strip()


def check_kernels(rows):
    selected = {}
    for r in rows:
        name = r["name"]
        if "PitchedTapCopy" not in name and "WidenRingGraphTaps" not in name:
            continue
        require("gfx1151" in r["object"] and int(r["wave"]) == 32, "wrong target or wave size")
        require(all(int(r[key]) == 0 for key in ("private", "dynamic_stack", "vgpr_spill", "sgpr_spill")),
                f"scratch or spill in {name}")
        require(int(r["vgpr"]) > 0 and int(r["sgpr"]) > 0, "missing register counts")
        selected[name] = r
    require(len(selected) == 5 and sum("PitchedTapCopy" in n for n in selected) == 4,
            "need four pitched copies and one graph-ring reader in each binary")
    return selected


def check_fixture(rows, rounds):
    expected = set(itertools.product(POINTS, (2, 4), (0, 256), (0, 4096), (False, True)))
    for r in rows:
        key = tuple(r[k] for k in ("point", "element_bytes", "padding", "ring", "batch"))
        require(key in expected and type(r["batch"]) is bool, "duplicate or unknown tap fixture")
        expected.remove(key)
        require(r["identity"] == "EXACT" and r["rounds"] == rounds and
                0 < r["copy_ms_median"] < math.inf, f"invalid tap witness {key}")
    require(not expected, "incomplete tap matrix")


def prepare(args, env):
    out, rocm = args.out, args.rocm
    clang = rocm / "llvm/bin/clang++"
    if not clang.exists():
        clang = rocm / "lib/llvm/bin/clang++"
    fixture = out / "post-mix-taps"
    compiler = command([clang, "--version"], env)
    flags = ["-std=c++20", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow",
             "-Werror", "-fno-fast-math", "-ffp-contract=off", "-fdenormal-fp-math=ieee",
             "-fhip-fp32-correctly-rounded-divide-sqrt", "-mno-wavefrontsize64", "--offload-arch=gfx1151",
             f"--rocm-path={rocm}", "-Iinclude", "-Isrc", "-Iapps", f"-I{args.binary.parent}/generated",
             "-isystem", str(rocm / "include"), "-x", "hip", "tools/bench/hip/post_mix_taps.hip"]
    command([clang, *flags, "-o", fixture], env, out / "compile.log")
    kernels = {}
    for role, binary in (("engine", args.binary), ("fixture", fixture)):
        path = out / f"{role}.csv"
        command([sys.executable, "-B", "tools/check_kernel_scratch.py", "--quiet", "--csv", path, binary],
                env, out / f"{role}-scratch.log")
        with path.open(newline="") as stream:
            kernels[role] = check_kernels(csv.DictReader(stream))
    require(kernels["engine"].keys() == kernels["fixture"].keys(), "fixture differs from engine")
    write(out / "build.json", dict(compiler=compiler, flags=flags, kernels=kernels, binary=sha(args.binary)))
    if args.check_build:
        return
    run = subprocess.run([fixture, str(args.rounds)], cwd=ROOT, env=env, text=True, capture_output=True)
    (out / "device.log").write_text(run.stderr, encoding="utf-8")
    (out / "fixture.jsonl").write_text(run.stdout, encoding="utf-8")
    require(run.returncode == 0 and "arch=gfx1151" in run.stderr, "no-model probe failed or wrong device")
    check_fixture([json.loads(s) for s in run.stdout.splitlines()], args.rounds)


def prompts(ids, arm, count):
    require(all(type(i) is int and 0 <= i < 2**32 for i in ids), "invalid prompt ID")
    if arm == "tools":
        require(len(ids) >= 128, "need 128 token IDs to warm up the server")
        return [("warmup", ids[-128:], 16)]
    require(len(ids) >= count and count >= 4097, "need a real prompt extending past the first ring wrap")
    full = ids[:count]
    turns = [("warmup", ids[-128:], 16), ("cold", full, None)]
    if arm == "replay":
        require(count == 12351, "replay fixture uses six 2048-row tiles plus 63 tokens")
        # A suffix edit inside the last full block also invalidates a checkpoint matching just [0, p).
        changed = full.copy()
        changed[-64] = next((t for t in reversed(full) if t != full[-64]), full[-64])
        require(changed != full, "constant token fixture")
        turns.append(("edit", changed, None))
    else:
        turns.append(("short", ids[:257], 16))
    return turns


def settings(arm, candidate, diagnostic, base, tile_max=0):
    switches = {name: name in base or (candidate and name == arm) for name in SWITCH}
    if arm == "replay":
        env = {SWITCH[arm]: "64" if candidate else "0", "STRIX_PREFIX_CACHE_INTERMEDIATE_LIMIT": "1",
               SWITCH["tile"]: "2048"}
    elif arm == "tile":
        env = {SWITCH[arm]: str(tile_max or 8192) if candidate else "0"}
    elif arm == "mtp-feedback":
        env = {"STRIX_MTP_BURST_DEPTH": "1", SWITCH[arm]: str(int(candidate))}
    elif arm == "tools":
        env = {SWITCH[arm]: str(int(candidate))}
    else:
        env = {SWITCH[name]: str(int(switches[name])) for name in DRAFT_ARMS}
        if tile_max:
            env[SWITCH["tile"]] = str(tile_max)
        if diagnostic:
            env["STRIX_DFLASH_GRAPH_TRACE"] = "1"
    if diagnostic:
        env.update(dict.fromkeys(DIAGNOSTICS, "1"))
    return switches, env


def signature(result, rows, count, log, diagnostic, *, finish="length"):
    usage, s = result["usage"], result["strix"]
    ids = s["token_ids"]
    require(usage["prompt_tokens"] == rows and usage["completion_tokens"] == len(ids) == count,
            "truncated workload or incorrect prompt length")
    require(result["choices"][0]["finish_reason"] == finish and all(type(i) is int and i >= 0 for i in ids),
            "require a complete greedy answer with the declared finish")
    require(s["sampling"] == "greedy" and s["mtp_cycles"] > 0, "wrong generation route")
    require(all(math.isfinite(s[k]) and s[k] > 0 for k in ("prefill_ms", "decode_ms")), "missing engine timing")
    sig = {"ids": ids}
    if not diagnostic:
        return sig
    fields = ("terminal_logits_digest", "prompt_state_digest", "final_state_digest", "final_target_state_digest")
    components = s["final_state_components"]
    require(components and all(SHA.fullmatch(x) for x in [*components.values(), *(s[k] for k in fields)]),
            "missing or incomplete state or terminal logits digest")
    sig.update({k: s[k] for k in (*fields, "final_state_position", "final_state_components")})
    summaries = SUMMARY.findall(log)
    require(len(summaries) == 1, "need one complete MTP ledger per request")
    stream, begin, end, recorded, vocab, coverage, digest = summaries[0]
    start = rows - 1
    require(coverage == "COMPLETE" and (int(begin), int(end), int(recorded)) == (start, start + count, count)
            and int(vocab) > max(ids) and int(end) == sig["final_state_position"], "wrong ledger frontier")
    chain = bytes(32)
    steps = STEPS.findall(log)
    require(len(steps) == count and steps[0][3] == s["terminal_logits_digest"], "lost prompt logits")
    for pos, (owner, source, width, row) in enumerate(steps, start):
        require(owner == stream and pos == int(source) and width == vocab and SHA.fullmatch(row),
                "gap or wrong stream in committed logits")
        chain = hashlib.sha256(chain + pos.to_bytes(8, "little") + bytes.fromhex(row)).digest()
    require(digest == chain.hex(), "step logits digest did not recompute")
    sig.update(chain=digest, vocab=int(vocab))
    return sig


def survival_curve(feedback):
    """Conditional rates on observed rows only. A shorter window censors the remaining depths."""
    data = feedback["by_depth"]
    curve = []
    previous = 0
    for row in data:
        depth, n, accepted, adjusted = (row[k] for k in ("depth", "reached", "accepted", "adjusted"))
        require(all(type(x) is int for x in (depth, n, accepted, adjusted)) and
                previous < depth <= 15 and 0 < n <= feedback["passes"] and
                0 <= accepted <= n and 0 <= adjusted <= n, "invalid survival counts")
        previous = depth
        require(all(0 <= row[k] <= n for k in ("prior_sum", "forecast_sum", "prior_squared_error", "squared_error")),
                "invalid survival probabilities or errors")
        curve.append(dict(depth=depth, reached=n, adjusted=adjusted, accepted=accepted,
                          observed=accepted / n, prior=row["prior_sum"] / n, forecast=row["forecast_sum"] / n,
                          prior_brier=row["prior_squared_error"] / n, brier=row["squared_error"] / n))
    for key in ("reached", "accepted"):
        require(sum(row[key] for row in data) == feedback[key], "incomplete survival trial counts")
    for key in ("prior_squared_error", "squared_error"):
        require(math.isclose(sum(row[key] for row in data), feedback[key], abs_tol=1e-5, rel_tol=1e-10),
                "inconsistent survival error totals")
    require(any(row["adjusted"] for row in curve), "no reached row used a corrected forecast")
    return curve


def check_burst_policy(policy, candidate):
    require(policy.get("identity") == BURST_ID and policy.get("admitted") is True and
            policy.get("requested") is True, "chained burst route declined")
    require(("survival_feedback" in policy) == candidate, "wrong MTP feedback request")
    if candidate:
        feedback = policy["survival_feedback"]
        require(feedback.get("identity") == MTP_FEEDBACK_ID and feedback.get("requested") is True and
                feedback.get("eligible") is True, "ineligible MTP feedback")


def check_burst(burst, candidate):
    require(burst.get("identity") == BURST_ID and burst.get("calibrated") is True and
            burst["rounds"] > 0 and burst["drafted"] > 0 and
            0 <= burst["cuts"] <= burst["drafts_cut"] == burst["drafted"] - burst["kept"] and
            burst["kept"] >= 0, "missing measured MTP burst decisions")
    require(("survival_feedback" in burst) == candidate, "wrong live MTP feedback arm")
    result = {"burst": burst}
    if candidate:
        evidence = burst["survival_feedback"]
        require(evidence["identity"] == MTP_FEEDBACK_ID and len(evidence["lanes"]) == 1,
                "expected one MTP feedback lane")
        lane = evidence["lanes"][0]
        require(0 < lane["reached"] <= burst["kept"], "no matched MTP observations")
        result["survival"] = survival_curve(lane)
    return result


def check_head(log, switches, diagnostic):
    def record(label):
        lines = [s.split(label, 1)[1] for s in log.splitlines() if label in s]
        require(len(lines) == 1, f"need one {label} receipt")
        return json.JSONDecoder().raw_decode(lines[0])[0]

    stats = record("strix-dflash-speculation/v1 ")
    h = record("strix-dflash-head/v1 ")
    taps, feedback = h["taps"], h["survival_feedback"]
    require("taps_stopped=" not in log and not stats["failed"] and stats["verified"] > 0
            and taps["rows"] >= taps["launches"] > 0,
            "missing tap or verification work")
    require(taps["tail"] is switches["tail"] and taps["batch"] is switches["batch"] and
            (taps["ring"] > 0) == switches["ring"] and feedback["enabled"] is switches["feedback"],
            "requested schedule did not execute")
    if switches["ring"]:
        require(taps["ring"] < taps["positions"], "no ring saving")
    if switches["batch"]:
        require(taps["launches"] < taps["rows"], "no coalesced tap copy")
    if switches["feedback"]:
        require(feedback["passes"] and feedback["reached"] and h["width_planner"]["planned"],
                "no measured survival decisions")
    if diagnostic:
        graphs = re.findall(r"dflash graph captures=(\d+) launches=(\d+)", log)
        require(len(graphs) == 1 and int(graphs[0][0]) > 0 and int(graphs[0][1]) > int(graphs[0][0]) and
                "capture=refused" not in log, "no draft graph replay or a refused capture")
    out = {"stats": stats, "head": h}
    if switches["feedback"]:
        out["survival"] = survival_curve(feedback)
    return out


def check_same_outputs(left, right, *, compare_tiles=False):
    a, b = dict(left["route"]), dict(right["route"])
    if compare_tiles:
        require(a.pop("T") > b.pop("T"), "the ceiling did not reduce the admitted tile")
    require(a == b, "route, arithmetic or capacity changed")
    require(left["turns"].keys() == right["turns"].keys(), "different request lists")
    for name, turn in left["turns"].items():
        a, b = turn["signature"], right["turns"][name]["signature"]
        changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        require(not changed, f"MISMATCH {name} in {changed}")


def check_pair(left, right, arm, diagnostic):
    check_same_outputs(left, right, compare_tiles=arm == "tile")
    if arm == "tile":
        return
    if arm == "mtp-feedback":
        require("survival" not in left and right.get("survival") and right["burst"]["cuts"] > 0,
                "need a corrected MTP forecast and a live cut")
        require(all(left["burst"][k] == right["burst"][k] for k in ("route_block", "model_block")),
                "MTP block limits changed")
        return
    if arm == "tools":
        require("chat_tool_deltas" not in left and right.get("chat_tool_deltas", {}).get("early_names", 0) > 0,
                "need early tool names by the alternate policy only")
        return
    if arm == "replay":
        for run, expected in ((left, 8192), (right, 10240)):
            require(run["turns"]["cold"]["cached"] == 0 and run["turns"]["edit"]["cached"] == expected,
                    f"no replay witness at {expected}")
        return
    a, b = left["head"]["taps"], right["head"]["taps"]
    if arm == "ring":
        require(b["bytes"] < a["bytes"], "no reduction in allocated taps")
    if arm == "batch":
        require(b["launches"] < a["launches"], "no reduction in tap launches")
    if arm == "tail":
        require(b["rows"] < a["rows"], "no reduction in prompt rows tapped")
    if arm == "feedback":
        require(right["head"]["width_planner"]["applied"] > 0, "no applied width cuts in this workload")


def get(url, timeout):
    with LOOPBACK.open(url, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def launch(args, command_line, env, log, directory):
    base = f"http://127.0.0.1:{args.port}"
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind(("127.0.0.1", args.port))
    process = subprocess.Popen(command_line, cwd=ROOT, env=env, stdout=log, stderr=log)
    try:
        until = time.monotonic() + args.timeout
        while process.poll() is None and time.monotonic() < until:
            try:
                with LOOPBACK.open(base + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError(f"server unavailable, inspect {directory}/server.log")
        write(directory / "capabilities.json", get(base + "/v1/capabilities", 30))
        yield base
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
    require(process.returncode == 0, "unclean HTTP shutdown")


def post_first_ms(final, count):
    measured, why = validate_emission_trace(final["strix"]["token_emissions"], count)
    require(measured is not None, why)
    stamps, sizes = measured
    require(sizes[0] == 1 and stamps[-1] > stamps[0], "no post-first-token interval")
    return (stamps[-1] - stamps[0]) / 1e6


def stream_result(response, start, count, clock=time.monotonic):
    final = first = None
    for payload in sse_data(response):
        now = clock()
        if payload == b"[DONE]":
            require(final is not None and first is not None, "incomplete stream")
            return final, dict(wall_ms=1000 * (now - start), first_text_ms=1000 * (first - start),
                               post_first_ms=post_first_ms(final, count))
        event = json.loads(payload)
        require("error" not in event and final is None, "failed or duplicate terminal event")
        choice = event["choices"][0]
        if first is None and choice["text"]:
            first = now
        if choice["finish_reason"] is not None:
            final = event
    raise ValueError("stream ended without [DONE]")


def complete(base, prompt, count, timeout, *, chat_candidate=None):
    chat = chat_candidate is not None
    body = dict(max_tokens=count, temperature=0, return_token_ids=True, return_token_emissions=True, stream=True)
    if chat:
        body.update(**prompt, enable_thinking=False, stream_options=dict(include_usage=True))
    else:
        body["prompt"] = prompt
    url = base + ("/v1/chat/completions" if chat else "/v1/completions")
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with LOOPBACK.open(request, timeout=timeout) as response:
        if chat:
            final, elapsed = chat_tool_stream.collect(sse_data(response), start, chat_candidate)
            elapsed["post_first_ms"] = post_first_ms(final, final["usage"]["completion_tokens"])
            return final, elapsed
        return stream_result(response, start, count)


def check_route(config, profile, context, limit):
    require(config["profile"]["profile"] == profile, "resolved a different profile")
    require(config["http_slots"]["route"] == "single" and config["http_slots"]["slots"] == 1, "wrong slot mode")
    rotary = config["rotary"]
    require(rotary["rope_mode"] == "native" and rotary["factor"] == rotary["table_bytes"] == 0 and
            rotary["original_max"] == rotary["effective_max"] >= context, "native position contract refused")
    if context > 8192:
        require(config["longer_context_qualified"] is False, "unexpected longer-context qualification")
    # "admitted" is the CLI prompt decision. HTTP creates its own tiled owner before the first request.
    require(not config["error"] and config["serve_automatic_prefill"] and
            config["context"] == context and config["T"] > 0, "automatic HTTP tiled route refused")
    if limit:
        policy = config["prompt_tile_limit"]
        require(policy["identity"] == "prompt-tile-max@1" and policy["automatic"] and
                policy["rows"] == config["T"] == limit, "requested tile not admitted")
    else:
        require("prompt_tile_limit" not in config, "unexpected tile ceiling")
    return {k: config[k] for k in ("context", "rotary", "T", "prefill_profile", "decode_profile",
                                   "numerical_profile_pair_identity", "kv", *PREFILL_ID)}


def check_loaded(directory, route, profile):
    caps = json.loads((directory / "capabilities.json").read_text(encoding="utf-8"))
    require(caps["profile"]["profile"] == profile and all(caps[k] == route[k] for k in ("kv", *PREFILL_ID)),
            "live profile, KV or prefill policy differs from inspection")
    log = (directory / "server.log").read_text(errors="replace")
    loaded = re.findall(r"Qwen serve-prefill: automatic T(\d+) context=(\d+)", log)
    require(set(loaded) == {(str(route["T"]), str(route["context"]))}, "tile or context changed after inspection")
    return caps


def run(args, common, turns, candidate, diagnostic, label, *, cache_off=False):
    directory = args.out / (label + ("-on" if candidate else "-off"))
    directory.mkdir()
    print(directory.name, flush=True)
    enabled, extra = settings(args.arm, candidate, diagnostic, args.base, args.tile_max)
    env = {**common, **extra}
    argv = [str(args.binary), str(args.model), "--prompt-ids", str(args.out / "calibration.ids"),
            "--generate", str(args.generate), "--profile", args.profile, "--context", str(args.context),
            "--http-serve", "--http-bind", "127.0.0.1", "--http-batch", "0", "--http-port", str(args.port),
            "--session-cache", "off"]
    if args.context > 8192:
        argv += ["--unqualified-context"]
    if cache_off or args.arm in ("tile", "mtp-feedback", "tools"):
        argv += ["--prefix-cache", "off"]
    elif args.arm == "replay":
        argv += ["--prefix-cache-host-bytes", str(args.cache_bytes), "--prefix-cache-every", "4096",
                 "--prefix-cache-disk", "off"]
    else:
        argv += ["--dflash", str(args.draft), "--dflash-speculate", "--prefix-cache", "off"]
    write(directory / "launch.json", dict(command=argv, env=extra))
    inspect = subprocess.run([*argv, "--print-effective-config"], cwd=ROOT, env=env, capture_output=True, text=True)
    (directory / "inspection.log").write_text(inspect.stderr, encoding="utf-8")
    require(inspect.returncode == 0, f"preflight refused in {directory}")
    config = json.loads(inspect.stdout)
    write(directory / "effective.json", config)
    # The standard column selected by --profile exact is serialized as "default".
    profile = "default" if args.profile == "exact" else args.profile
    route = check_route(config, profile, args.context, int(extra.get(SWITCH["tile"], 0)))
    if cache_off:
        require(not config["prefix_cache"]["enabled"] and config["T"] == 2048, "wrong cold reference")
    elif args.arm == "replay":
        p = config["prefix_cache"]
        require(p["enabled"] and p["budget"] == args.cache_bytes and config["T"] == 2048 and
                p["replay_admission"] == "runtime-admission-required" and
                int(p["replay_tail_requested"]) == (64 if candidate else 0), "need fixed cache budget and T=2048")
    elif args.arm == "mtp-feedback":
        check_burst_policy(config.get("mtp_burst_depth", {}), candidate)
    elif args.arm in DRAFT_ARMS:
        req = config["dflash_schedule_requests"]
        require(all(req[key] is enabled[k] for k, key in
                    (("ring", "tap_ring"), ("batch", "tap_batch"), ("tail", "tap_tail"),
                     ("feedback", "survival_feedback"))), "wrong draft request in effective configuration")
    data = {"turns": {}, "route": route}
    path = directory / "server.log"
    with path.open("wb") as stream, launch(args, argv, env, stream, directory) as base:
        caps = check_loaded(directory, route, profile)
        if args.arm == "mtp-feedback":
            require(caps.get("mtp_burst_depth") == config["mtp_burst_depth"], "live burst policy changed")
        if args.arm == "tools":
            policy = caps.get("chat_tool_deltas")
            require((policy is not None) == candidate and (not candidate or
                    (policy["eligible"] and policy["requested"] and policy["identity"] == chat_tool_stream.IDENTITY)),
                    "wrong live chat tool policy")
        with path.open("rb") as reader:
            reader.seek(0, 2)
            for name, prompt, size in turns:
                count = size or args.generate
                chat = args.arm == "tools" and name == "cold"
                result, elapsed = complete(base, prompt, count, args.timeout, chat_candidate=candidate if chat else None)
                write(directory / (name + ".json"), result)
                receipt = reader.read().decode(errors="replace")
                if chat:
                    rows = result["usage"]["prompt_tokens"]
                    generated = result["usage"]["completion_tokens"]
                    require(0 < generated <= count and 0 < rows <= args.context - generated, "invalid chat budget")
                    sig = signature(result, rows, generated, receipt, diagnostic, finish="tool_calls")
                    sig.update(prompt_rows=rows, assistant=result["assistant"])
                    if candidate:
                        data["chat_tool_deltas"] = result["strix"]["chat_tool_deltas"]
                else:
                    sig = signature(result, len(prompt), count, receipt, diagnostic)
                cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
                s = result["strix"]
                require(s["profile"]["profile"] == profile, "profile changed after admission")
                if args.arm == "mtp-feedback" and name == "cold":
                    data.update(check_burst(s.get("mtp_burst_depth", {}), candidate))
                require(not s.get("state_cache_capture_refusal"), "capture declined")
                if cache_off or args.arm != "replay":
                    require(cached == 0, "unexpected cached prompt")
                sig["prefill"] = {k: s[k] for k in PREFILL_ID}
                data["turns"][name] = dict(signature=sig, cached=cached, **elapsed, prompt_ms=s["prefill_ms"],
                                           decode_ms=s["decode_ms"], proposed=s["mtp_proposed"], accepted=s["mtp_accepted"])
            if args.arm == "replay" and not cache_off:
                write(directory / "cache.json", get(base + "/v1/cache/stats", 30))
    if args.arm in DRAFT_ARMS:
        data.update(check_head(path.read_text(errors="replace"), enabled, diagnostic))
    write(directory / "result.json", data)
    return data


def assets(args):
    bundle = Path(str(args.model) + ".mtp-bundle.json")
    sidecar = args.model.parent / "MTP" / "qwen4-35b-a3b-mtp-1207-q8_0.gguf"
    files = [args.binary, args.model, args.prompt]
    if args.arm == "tools":
        files.append(args.tool_request)
    if bundle.is_file():
        opts = json.loads(bundle.read_text(encoding="utf-8"))["options"]
        files += [bundle, bundle.parent / opts["--mtp-sidecar"]]
        if "--mtp-golden" in opts:
            files.append(bundle.parent / opts["--mtp-golden"])
    else:
        files.append(sidecar)
    if args.arm in DRAFT_ARMS:
        files += [args.draft / "config.json", *sorted(args.draft.glob("*.safetensors*"))]
        require(any(f.suffix == ".safetensors" for f in files), "missing draft weights")
        if args.profile != "exact":
            files += sorted(args.draft.glob("*.rotlut-pack")) or sorted(args.draft.parent.glob("*.rotlut-pack"))
    return {str(f): sha(f) for f in files}


def interleave(args, env, turns, diagnostic):
    results = []
    for index in range(args.pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        pair = {}
        for active in order:
            row = run(args, env, turns, active, False, f"pair-{index:02d}")
            ref = diagnostic[active]
            require(row["route"] == ref["route"], "route changed with diagnostics disabled")
            for name, turn in row["turns"].items():
                require(all(value == ref["turns"][name]["signature"][key]
                            for key, value in turn["signature"].items()), f"MISMATCH {name} with diagnostics disabled")
            pair[active] = row
        check_pair(pair[False], pair[True], args.arm, False)
        results.append(pair)

    metrics = {}
    for name, prompt, requested in turns[1:]:
        stats = {}
        first = ("first_name_ms", "first_arguments_ms") if args.arm == "tools" else ("first_text_ms",)
        reference = diagnostic[False]["turns"][name]["signature"]
        rows = reference.get("prompt_rows", len(prompt))
        for key in ("wall_ms", *first, "prompt_ms", "decode_ms", "post_first_ms"):
            off, on = ([p[active]["turns"][name][key] for p in results] for active in (False, True))
            a, b = statistics.median(off), statistics.median(on)
            stats[key] = dict(off=off, on=on, off_median=a, on_median=b, off_over_on=a / b,
                              off_mad=statistics.median(abs(x - a) for x in off),
                              on_mad=statistics.median(abs(y - b) for y in on),
                              paired_delta_ms=[y - x for x, y in zip(off, on)])
            if key == "prompt_ms":
                for active, side, ms in ((False, "off", a), (True, "on", b)):
                    cached = diagnostic[active]["turns"][name]["cached"]
                    stats[key][side + "_cached"] = cached
                    stats[key][side + "_computed_tok_s"] = (rows - cached) * 1000 / ms
                    stats[key][side + "_logical_tok_s"] = rows * 1000 / ms
            if key == "post_first_ms":
                post_first = (len(reference["ids"]) if args.arm == "tools" else requested or args.generate) - 1
                stats[key].update(off_tok_s=post_first * 1000 / a, on_tok_s=post_first * 1000 / b)
        metrics[name] = stats
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="built HIP decoder")
    parser.add_argument("--rocm", type=Path, default=Path(os.getenv("ROCM_PATH", "/opt/rocm")))
    parser.add_argument("--out", type=Path, required=True, help="fresh private directory outside the checkout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-build", action="store_true", help="compile and read kernel metadata only")
    mode.add_argument("--fixture-only", action="store_true", help="run just the no-model checks")
    parser.add_argument("--rounds", type=int, default=5, help="timed no-model passes per shape")
    parser.add_argument("--power", help="operator-recorded power mode and limit, required for device runs")
    parser.add_argument("--model", type=Path, help="target GGUF with the pinned MTP sidecar beside it")
    parser.add_argument("--draft", type=Path, help="post-mix draft directory, for ring, batch, tail and feedback")
    parser.add_argument("--tool-request", type=Path, help="private JSON with messages and tools for the tools arm")
    parser.add_argument("--prompt", type=Path, help="private plain-text token IDs, whitespace separated")
    parser.add_argument("--arm", choices=SWITCH, help="single lever under test")
    parser.add_argument("--base", choices=DRAFT_ARMS, nargs="*", default=[],
                        help="leave these other draft levers on in both arms")
    parser.add_argument("--tile-max", type=int, choices=(2048, 4096, 8192, 16384), default=0,
                        help="tile arm candidate ceiling (default 8192), or fixed tile on both draft arms")
    parser.add_argument("--rows", type=int, default=12351)
    parser.add_argument("--generate", type=int, default=256)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--profile", choices=("exact", "fast", "turbo"), default="exact")
    parser.add_argument("--pairs", type=int, default=4, help="balanced alternating pairs, 0 for identity only")
    parser.add_argument("--cache-bytes", type=int, default=4 << 30)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    require(1 <= args.rounds <= 100 and args.pairs >= 0 and args.pairs % 2 == 0, "invalid rounds or pairs")
    require(args.check_build or (args.power and args.power.strip()), "record the power state")
    if not (args.check_build or args.fixture_only):
        require(args.arm and args.model and args.prompt and bool(args.draft) == (args.arm in DRAFT_ARMS),
                "supply --arm --model --prompt and --draft only for draft arms")
        require(args.arm not in args.base and (args.arm in DRAFT_ARMS or not args.base), "inconsistent switch set")
        require(bool(args.tool_request) == (args.arm == "tools"), "supply --tool-request only for the tools arm")
        if args.arm == "tools":
            require(not args.tile_max, "tool delivery uses the native tile on both sides")
            args.rows = 128
        if args.arm == "mtp-feedback":
            require(args.profile in ("fast", "turbo") and not args.tile_max,
                    "mtp-feedback needs FAST or TURBO and the native automatic tile")
        if args.arm == "replay":
            require(args.tile_max in (0, 2048) and args.rows == 12351, "replay needs T2048 and 12351 prompt IDs")
            args.tile_max = 2048
        if args.arm == "tile":
            args.tile_max = args.tile_max or 8192
            require(args.tile_max < 16384 and args.rows >= 2 * args.tile_max,
                    "need a smaller tile and at least two tiles of input")
            require(args.tile_max != 8192 or args.context >= 32768, "T16384 control needs context >= 32768")
        require(args.generate >= 16 and args.rows + args.generate <= args.context, "invalid generation budget")
    for key in ("binary", "model", "prompt", "draft", "out", "rocm", "tool_request"):
        path = getattr(args, key)
        if path is not None:
            # Keep model symlinks so adjacent sidecars are discovered under the given path.
            setattr(args, key, path.resolve() if key == "out" else path.absolute())
    require(not args.out.is_relative_to(ROOT), "private receipts must be outside the checkout")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRIX_")}
    require("HSA_OVERRIDE_GFX_VERSION" not in env, "hardware target override is not admissible")
    if not args.check_build:
        require(not command(["git", "status", "--porcelain"]), "need a clean build tree")
        perfopt = Path("/sys/module/amdgpu/parameters/iommu_perfopt")
        write(args.out / "host.json", dict(commit=command(["git", "rev-parse", "HEAD"]), kernel=platform.release(),
              power=args.power, iommu_perfopt=perfopt.read_text().strip() if perfopt.is_file() else "unavailable",
              device_selection={k: env[k] for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES") if k in env},
              profile=args.profile, arm=args.arm, base=args.base, tile_max=args.tile_max, pairs=args.pairs))
    prepare(args, env)
    if args.check_build or args.fixture_only:
        print("Build check passed" if args.check_build else "No-model checks passed")
        return

    files = assets(args)
    write(args.out / "assets.json", files)
    ids = list(map(int, args.prompt.read_text(encoding="utf-8").split()))
    turns = prompts(ids, args.arm, args.rows)
    if args.arm == "tools":
        turns.append(("cold", chat_tool_stream.tool_request(args.tool_request), None))
    (args.out / "calibration.ids").write_text(" ".join(map(str, ids[:64])) + "\n", encoding="ascii")
    diagnostic = {active: run(args, env, turns, active, True, "identity") for active in (False, True)}
    check_pair(diagnostic[False], diagnostic[True], args.arm, True)
    if args.arm == "replay":
        uncached = run(args, env, turns, False, True, "cache", cache_off=True)
        check_same_outputs(uncached, diagnostic[True])
    metrics = interleave(args, env, turns, diagnostic) if args.pairs else {}
    require(files == assets(args), "asset changed during comparison")
    host = json.loads((args.out / "host.json").read_text(encoding="utf-8"))
    require(host["commit"] == command(["git", "rev-parse", "HEAD"]) and
            not command(["git", "status", "--porcelain"]), "checkout changed during comparison")
    result = dict(host=host, device=(args.out / "device.log").read_text(encoding="utf-8").strip(),
                  route=diagnostic[True]["route"], control_route=diagnostic[False]["route"],
                  rows=args.rows, generated=args.generate,
                  identity="EXACT within selected profile", pairs=args.pairs, timing=metrics)
    if args.arm in ("feedback", "mtp-feedback"):
        result["diagnostic_survival"] = diagnostic[True]["survival"]
    if args.arm == "mtp-feedback":
        result["diagnostic_burst"] = {name: diagnostic[flag]["burst"] for name, flag in (("off", False), ("on", True))}
    if args.arm == "tools":
        witness = diagnostic[True]["turns"]["cold"]["signature"]
        result.update(rows=witness["prompt_rows"], generated=len(witness["ids"]),
                      chat_tool_deltas=diagnostic[True]["chat_tool_deltas"])
    write(args.out / "comparison.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"post-mix comparison stopped: {error}", file=sys.stderr)
        sys.exit(1)
