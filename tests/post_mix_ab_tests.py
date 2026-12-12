"""Host-only checks of the post-mix qualification harness."""
from copy import deepcopy
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import post_mix_ab as ab

PREFILL = dict(prefill_identity="base", prefill_identity_hash="3" * 16, prefill_options_active=[])


def effective(tile, cap=0):
    config = dict(profile={"profile": "default"}, admitted=False, serve_automatic_prefill=True, error="",
                  rotary=dict(rope_mode="native", factor=0, table_bytes=0, original_max=262144, effective_max=262144),
                  longer_context_qualified=False,
                  T=tile, context=16384, http_slots=dict(route="single", slots=1), kv={}, decode_profile="base",
                  prefill_profile="base", numerical_profile_pair_identity="id", **PREFILL)
    if cap:
        config["prompt_tile_limit"] = dict(automatic=True, rows=cap, identity="prompt-tile-max@1")
    return config


def response():
    s = dict(token_ids=[1, 7], prefill_ms=20.0, decode_ms=5.0, sampling="greedy", mtp_cycles=1,
             final_state_position=4, terminal_logits_digest="a" * 64, prompt_state_digest="b" * 64,
             final_state_digest="c" * 64, final_target_state_digest="d" * 64, final_state_components={"x": "e" * 64})
    result = dict(usage=dict(prompt_tokens=3, completion_tokens=2), choices=[dict(finish_reason="length")], strix=s)
    chain = bytes(32)
    log = ""
    for pos, byte in enumerate((0xaa, 0xee), 2):
        payload = bytes([byte] * 32)
        chain = hashlib.sha256(chain + pos.to_bytes(8, "little") + payload).digest()
        log += f"mtp-step-logits committed stream=0x1 position={pos} vocab=20 sha256={payload.hex()}\n"
    return result, log + ("mtp-step-logits summary stream=0x1 begin=2 end=4 count=2 vocab=20 "
                          f"coverage=COMPLETE sha256={chain.hex()}\n")


def burst(active):
    b = dict(identity=ab.BURST_ID, calibrated=True, rounds=4, cuts=1, drafted=8, kept=6,
             drafts_cut=2, route_block=8, model_block=16)
    if active:
        trial = dict(depth=1, reached=3, accepted=2, adjusted=2, prior_sum=1.5, forecast_sum=1.875,
                     prior_squared_error=0.75, squared_error=0.60)
        lane = dict(reached=3, accepted=2, passes=3, prior_squared_error=0.75, squared_error=0.60, by_depth=[trial])
        b["survival_feedback"] = dict(identity=ab.MTP_FEEDBACK_ID, lanes=[lane])
    return b


def sample(arm, active):
    def item(cached):
        return dict(signature={"ids": [1, 2]}, cached=cached, wall_ms=40.0 - 4.0 * active,
                    prompt_ms=20.0, decode_ms=20.0 - 4.0 * active, first_text_ms=21.0, post_first_ms=19.0)
    turns = {"cold": item(0), "warmup": item(0)}
    if arm == "replay":
        turns["edit"] = item(10240 if active else 8192)
    if arm == "mtp-feedback":
        return dict(turns=turns, route={"T": 2048}, **ab.check_burst(burst(active), active))
    if arm == "tools":
        data = dict(turns=turns, route={"T": 2048})
        if active:
            data["chat_tool_deltas"] = dict(early_names=1)
        return data
    counts = dict(launches=20, rows=100, bytes=400)
    if active and arm != "replay":
        counts.update(launches=10, rows=50, bytes=200)
    return dict(turns=turns, route={"T": 8192 if arm == "tile" and not active else 2048},
                head=dict(taps=counts, width_planner=dict(applied=1)))


class Checks(unittest.TestCase):
    def test_scratch(self):
        names = ["PitchedTapCopy" + str(i) for i in range(4)] + ["WidenRingGraphTaps"]
        rows = [dict(name=name, object="x.gfx1151", wave=32, private=0, dynamic_stack=0,
                     vgpr_spill=0, sgpr_spill=0, vgpr=16, sgpr=27) for name in names]
        self.assertEqual(len(ab.check_kernels(rows)), 5)
        self.assertRaises(ValueError, ab.check_kernels, rows[:-1])
        for key in ("private", "dynamic_stack", "vgpr_spill", "sgpr_spill", "wave"):
            self.assertRaises(ValueError, ab.check_kernels, [*rows, dict(rows[0], **{key: 1})])

    def test_fixture(self):
        rows = [dict(point=p, element_bytes=b, padding=w, ring=r, batch=c, identity="EXACT",
                     rounds=3, copy_ms_median=0.1)
                for p, b, w, r, c in itertools.product(ab.POINTS, (2, 4), (0, 256), (0, 4096), (True, False))]
        ab.check_fixture(rows, 3)
        for bad in (rows[1:], rows + rows[:1], [dict(rows[0], copy_ms_median=float("nan")), *rows[1:]]):
            self.assertRaises(ValueError, ab.check_fixture, bad, 3)

    def test_workloads(self):
        ids = list(range(12400))
        warm, cold, edit = ab.prompts(ids, "replay", 12351)
        self.assertEqual(len(warm[1]), 128)
        self.assertEqual([i for i, t in enumerate(zip(cold[1], edit[1])) if t[0] != t[1]], [12287])
        self.assertEqual(ab.prompts(ids, "tail", 8192)[-1][1], ids[:257])
        self.assertRaises(ValueError, ab.prompts, ids, "ring", 4096)
        self.assertRaises(ValueError, ab.prompts, [4] * len(ids), "replay", 12351)

    def test_one_switch(self):
        for arm in ab.SWITCH:
            base = ["ring"] if arm in ab.DRAFT_ARMS and arm != "ring" else []
            for diag in (False, True):
                a, b = [ab.settings(arm, flag, diag, base)[1] for flag in (False, True)]
                self.assertEqual({k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}, {ab.SWITCH[arm]})
                for k in ab.DIAGNOSTICS:
                    self.assertEqual(k in a, diag)
                if arm == "replay":
                    self.assertEqual(a[ab.SWITCH["tile"]], "2048")
                if arm == "tile":
                    self.assertEqual(b[ab.SWITCH["tile"]], "8192")
                if arm == "mtp-feedback":
                    self.assertEqual(a["STRIX_MTP_BURST_DEPTH"], "1")
                    self.assertFalse(any("DFLASH" in k for k in a))
        for active in (False, True):
            self.assertEqual(ab.settings("batch", active, False, [], 4096)[1][ab.SWITCH["tile"]], "4096")

    def test_http_owner(self):
        config = effective(8192)
        route = ab.check_route(config, "default", 16384, 0)
        self.assertEqual(route["T"], 8192)
        for bad in (dict(config, admitted=True, serve_automatic_prefill=False), dict(config, error="failed"),
                    dict(config, context=8192), effective(2048, 2048)):
            self.assertRaises(ValueError, ab.check_route, bad, "default", 16384, 0)
        self.assertRaises(ValueError, ab.check_route, effective(2048, 8192), "default", 16384, 8192)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            caps = dict(profile=config["profile"], kv=config["kv"], **PREFILL)
            ab.write(path / "capabilities.json", caps)
            for tile in (2048, 8192):
                (path / "server.log").write_text(f"Qwen serve-prefill: automatic T{tile} context=16384\n")
                if tile == 8192:
                    ab.check_loaded(path, route, "default")
                else:
                    self.assertRaises(ValueError, ab.check_loaded, path, route, "default")
            ab.write(path / "capabilities.json", dict(caps, kv={"precision": "other"}))
            self.assertRaises(ValueError, ab.check_loaded, path, route, "default")

    def test_native_long_context(self):
        config = dict(effective(8192), context=1048576)
        self.assertRaises(ValueError, ab.check_route, config, "default", 1048576, 0)
        config["rotary"].update(original_max=1048576, effective_max=1048576)
        self.assertEqual(ab.check_route(config, "default", 1048576, 0)["rotary"], config["rotary"])
        for change in (dict(rope_mode="yarn"), dict(factor=4), dict(table_bytes=8), dict(original_max=262144)):
            bad = dict(config, rotary=dict(config["rotary"], **change))
            self.assertRaises(ValueError, ab.check_route, bad, "default", 1048576, 0)
        self.assertRaises(ValueError, ab.check_route, dict(config, longer_context_qualified=True), "default", 1048576, 0)

    def test_step_chain(self):
        result, log = response()
        def verify(text):
            return ab.signature(result, 3, 2, text, True)
        self.assertEqual(verify(log)["ids"], [1, 7])
        for text in ("", log + log, log.replace("COMPLETE", "NO-REFERENCE"),
                     log.replace("begin=2", "begin=1"), log.replace("position=2", "position=1"),
                     log.replace("e" * 64, "f" * 64), log.replace("count=2", "count=1"),
                     log.replace("stream=0x1", "stream=0x2", 1)):
            self.assertRaises(ValueError, verify, text)
        result["strix"]["final_state_components"].clear()
        self.assertRaises(ValueError, verify, log)
        self.assertEqual(ab.signature(result, 3, 2, "", False), {"ids": [1, 7]})
        result["choices"][0]["finish_reason"] = "stop"
        self.assertRaises(ValueError, ab.signature, result, [2, 3, 5], 2, "", False)

    def test_execution_receipts(self):
        trial = dict(depth=1, reached=3, accepted=2, adjusted=2, prior_sum=1.5, forecast_sum=1.875,
                     prior_squared_error=0.75, squared_error=0.60)
        feedback = dict(enabled=True, reached=3, accepted=2, passes=3, prior_squared_error=0.75,
                        squared_error=0.60, by_depth=[trial])
        h = dict(taps=dict(rows=400, launches=10, ring=4096, positions=16384, batch=True, tail=False),
                 survival_feedback=feedback, width_planner=dict(planned=2))
        switches, _ = ab.settings("feedback", True, True, ["ring", "batch"])
        log = ('strix-dflash-speculation/v1 {"failed":false,"verified":7}\n'
               f'strix-dflash-head/v1 {json.dumps(h)} block_rows_tapped=400\n'
               'dflash graph captures=1 launches=10 lane_captures=0\n')
        self.assertEqual(ab.check_head(log, switches, True)["head"], h)
        row, = ab.check_head(log, switches, True)["survival"]
        self.assertEqual(row["observed"], 2 / 3)
        self.assertEqual(row["forecast"], 0.625)
        self.assertEqual(row["prior_brier"], 0.25)
        self.assertAlmostEqual(row["brier"], 0.2)
        for change in (dict(adjusted=0), dict(accepted=4), dict(reached=0), dict(depth=0), dict(depth=16),
                       dict(prior_sum=float("nan")), dict(forecast_sum=4), dict(squared_error=0.2)):
            self.assertRaises(ValueError, ab.survival_curve, dict(feedback, by_depth=[dict(trial, **change)]))
        self.assertRaises(ValueError, ab.survival_curve, dict(feedback, by_depth=[trial, trial]))
        self.assertRaises(ValueError, ab.survival_curve, dict(feedback, accepted=1))
        carried = dict(trial, depth=9, reached=1, accepted=0, adjusted=0, prior_sum=.5, forecast_sum=.5,
                       prior_squared_error=.25, squared_error=.25)
        both = dict(feedback, reached=4, prior_squared_error=1, squared_error=.85, by_depth=[trial, carried])
        self.assertEqual([r["depth"] for r in ab.survival_curve(both)], [1, 9])
        for bad in (log.replace("launches=10", "launches=1"), log + "taps_stopped=",
                    log.replace('"verified":7', '"verified":0'), log.replace('"reached": 3', '"reached": 0'),
                    log.replace('"batch": true', '"batch": false'), log.replace('"failed":false', '"failed":true')):
            self.assertRaises(ValueError, ab.check_head, bad, switches, True)

    def test_mtp_receipts(self):
        cfg = dict(identity=ab.BURST_ID, requested=True, admitted=True)
        feedback = dict(identity=ab.MTP_FEEDBACK_ID, requested=True, eligible=True)
        ab.check_burst_policy(cfg, False)
        ab.check_burst_policy(dict(cfg, survival_feedback=feedback), True)
        for bad in (cfg, dict(cfg, survival_feedback=dict(feedback, eligible=False)),
                    dict(cfg, admitted=False, survival_feedback=feedback)):
            self.assertRaises(ValueError, ab.check_burst_policy, bad, True)
        for active in (False, True):
            self.assertRaises(ValueError, ab.check_burst, burst(active), not active)
            for change in (dict(calibrated=False), dict(identity="stale"), dict(rounds=0), dict(drafts_cut=3)):
                self.assertRaises(ValueError, ab.check_burst, dict(burst(active), **change), active)
        for change in (dict(lanes=[]), dict(identity="stale")):
            data = burst(True)
            data["survival_feedback"].update(change)
            self.assertRaises(ValueError, ab.check_burst, data, True)
        data = burst(True)
        data["survival_feedback"]["lanes"][0]["by_depth"][0]["adjusted"] = 0
        self.assertRaises(ValueError, ab.check_burst, data, True)
        arm = "mtp-feedback"
        left, right = sample(arm, False), sample(arm, True)
        for change in (dict(cuts=0), dict(route_block=4)):
            other = dict(right, burst=dict(right["burst"], **change))
            self.assertRaises(ValueError, ab.check_pair, left, other, arm, False)

    def test_tool_request(self):
        self.assertEqual(len(ab.prompts([5] * 128, "tools", 128)), 1)
        self.assertRaises(ValueError, ab.prompts, [5] * 127, "tools", 128)
        body = dict(messages=[dict(role="user", content="one")],
                    tools=[dict(type="function", function=dict(name="record"))])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "request.json"
            path.write_text(json.dumps(body))
            self.assertEqual(ab.chat_tool_stream.tool_request(path), body)
            for change in (dict(messages=[]), dict(tools=[]), dict(temperature=1)):
                path.write_text(json.dumps(dict(body, **change)))
                self.assertRaises(ValueError, ab.chat_tool_stream.tool_request, path)

    def test_tool_stream(self):
        def part(i, arg, new=False):
            f = dict(arguments=arg)
            p = dict(index=i, function=f)
            if new:
                f["name"] = "record"
                p.update(id=f"call_{i}", type="function")
            return p

        def event(*parts, finish=None, **extra):
            return dict(choices=[dict(delta=dict(tool_calls=list(parts)), finish_reason=finish)], **extra)

        receipt = dict(identity=ab.chat_tool_stream.IDENTITY, early_names=1, closed_before_finish=2, calls=2)
        header = event(part(0, "", True))
        arguments = '{"x":"\\\\\\n"}'
        args = event(part(0, arguments))
        second = event(part(1, "{}", True))
        terminal = event(finish="tool_calls", strix=dict(chat_tool_deltas=receipt))
        usage = dict(choices=[], usage=dict(completion_tokens=8))
        active = [header, args, second, terminal, usage]

        def collect(events, candidate=True, done=True):
            payloads = [json.dumps(e).encode() for e in events]
            if done:
                payloads.append(b"[DONE]")
            return ab.chat_tool_stream.collect(payloads, 0, candidate, iter(range(1, 16)).__next__)

        result, costs = collect(active)
        self.assertEqual(costs, dict(first_name_ms=1000, first_arguments_ms=2000, wall_ms=6000))
        self.assertEqual(result["assistant"]["calls"][0]["arguments"], arguments)
        disabled = [event(part(0, arguments, True), part(1, "{}", True)), dict(terminal, strix={}), usage]
        control, costs = collect(disabled, False)
        self.assertEqual(costs["first_name_ms"], costs["first_arguments_ms"])
        self.assertEqual(result["assistant"], control["assistant"])
        for bad in ([header, *active], [args, *active], [header, args, args, *active[2:]],
                    [header, args, *active[3:]], active[:-1], [event(part(2, "{}", True)), *active],
                    [*active[:3], dict(terminal, strix=dict(chat_tool_deltas=dict(receipt, early_names=0))), usage],
                    [*active[:3], event(finish="length"), usage], disabled):
            self.assertRaises(ValueError, collect, bad)
        self.assertRaises(ValueError, collect, active, True, False)

    def test_completed_stream(self):
        terminal, _ = response()
        terminal["choices"][0]["text"] = ""
        terminal["strix"]["token_emissions"] = dict(clock="steady_ns", includes_stop_tokens=True,
                                                   events=[[2, 1], [1000002, 1]])
        initial = b'data: {"choices":[{"text":"","finish_reason":null}]}\n'
        text = b'data: {"choices":[{"text":"answer","finish_reason":null}]}\n'
        finish = b"data: " + json.dumps(terminal).encode() + b"\n"
        done = b"data: [DONE]\n"
        def read(data):
            return ab.stream_result(io.BytesIO(data), 0, 2, iter(range(1, 10)).__next__)
        self.assertEqual(read(initial + text + finish + done),
                         (terminal, dict(wall_ms=4000.0, first_text_ms=2000.0, post_first_ms=1.0)))
        for bad in (finish + done, text + done, text + finish, text + finish + finish + done,
                    text + finish.replace(b"1000002", b"1") + done):
            self.assertRaises(ValueError, read, bad)

    def test_no_false_verdicts(self):
        for arm in ab.SWITCH:
            a, b = [sample(arm, flag) for flag in (False, True)]
            ab.check_pair(a, b, arm, True)
            if arm != "feedback":
                self.assertRaises(ValueError, ab.check_pair, a, a, arm, True)
            for key in ("ids", "chain", "final_state_components"):
                wrong = deepcopy(b)
                wrong["turns"]["cold"]["signature"][key] = "wrong"
                self.assertRaises(ValueError, ab.check_pair, a, wrong, arm, True)
            self.assertRaises(ValueError, ab.check_pair, a, dict(b, route=dict(b["route"], kv="other")), arm, False)

    def test_interleave(self):
        args = SimpleNamespace(arm="ring", pairs=4, generate=256)
        references = {flag: sample(args.arm, flag) for flag in (False, True)}
        turns = [("warmup", [], 16), ("cold", [1] * 1000, None)]
        def run(*args):
            return deepcopy(references[args[3]])
        with patch.object(ab, "run", side_effect=run) as mock:
            stats = ab.interleave(args, {}, turns, references)
            self.assertEqual(list(stats), ["cold"])
            self.assertEqual(stats["cold"]["decode_ms"]["off_over_on"], 1.25)
            self.assertEqual(stats["cold"]["prompt_ms"]["on_computed_tok_s"], 50000)
            self.assertEqual(stats["cold"]["prompt_ms"]["off_mad"], 0)
            self.assertEqual([a.args[3] for a in mock.call_args_list], [False, True, True, False] * 2)
        with patch.object(ab, "run", return_value=sample("ring", False)):
            self.assertRaises(ValueError, ab.interleave, args, {}, turns, references)

    def test_request_lifecycle(self):
        # Exercise the actual receipt files, inspection and log cursor with independent request ledgers.
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(out=Path(temp), binary="engine", model="model", context=16384, cache_bytes=4096,
                                   profile="exact", port=8080, arm="replay", tile_max=0, base=[], generate=2, timeout=1)
            calls = []

            def inspect(argv, **kwargs):
                tail = kwargs["env"][ab.SWITCH["replay"]]
                config = effective(2048, int(kwargs["env"][ab.SWITCH["tile"]]))
                config["prefix_cache"] = dict(enabled="--prefix-cache-host-bytes" in argv, budget=4096,
                                              replay_tail_requested=tail, replay_admission="runtime-admission-required")
                return SimpleNamespace(returncode=0, stdout=json.dumps(config), stderr="")

            @contextmanager
            def launch(_, argv, env, stream, directory):
                calls.append(argv)
                ab.write(directory / "capabilities.json", dict(profile={"profile": "default"}, kv={}, **PREFILL))
                stream.write(b"Qwen serve-prefill: automatic T2048 context=16384 tile-max=2048\n")
                stream.flush()
                yield stream

            def complete(stream, prompt, count, timeout, *, chat_candidate=None):
                self.assertIsNone(chat_candidate)
                result, log = response()
                result["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
                result["strix"].update(profile={"profile": "default"}, mtp_proposed=1, mtp_accepted=0, **PREFILL)
                stream.write(log.encode())
                stream.flush()
                return result, dict(wall_ms=30.0, first_text_ms=25.0, post_first_ms=5.0)

            with patch.object(ab.subprocess, "run", side_effect=inspect), patch.object(ab, "launch", launch), \
                    patch.object(ab, "complete", complete), redirect_stdout(io.StringIO()):
                requests = [("warmup", [1, 2, 3], 2), ("cold", [3, 4, 5], 2)]
                data = ab.run(args, {}, requests, False, True, "cache", cache_off=True)
            self.assertIn("--prefix-cache", calls[0])
            self.assertNotIn("--prefix-cache-host-bytes", calls[0])
            self.assertEqual(data["turns"]["cold"]["signature"]["ids"], [1, 7])
            self.assertEqual(json.loads((args.out / "cache-off/result.json").read_text()), data)


if __name__ == "__main__":
    unittest.main()
