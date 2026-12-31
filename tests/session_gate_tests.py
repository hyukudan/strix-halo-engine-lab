import ast
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools/sessioncache"
spec = importlib.util.spec_from_file_location("gate_identity", TOOLS / "gate_identity.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

spec = importlib.util.spec_from_file_location("chat_reuse", TOOLS / "chat_reuse.py")
chat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat)


class ChatReuseTests(unittest.TestCase):
    def run_chat(self, follow=101, image=151, cold=0, last_id=2):
        def response(prompt, cached, token=2):
            events = [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": "reply"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "strix": {"token_ids": [1, token]},
                 "usage": {"prompt_tokens": prompt, "completion_tokens": 2,
                           "prompt_tokens_details": {"cached_tokens": cached}}},
            ]
            return io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n"
                                       for e in events) + b"data: [DONE]\n\n")

        responses = [response(100, 0), response(150, cold), response(150, follow),
                     response(500, 0), response(500, image, last_id)]
        times = [0, .1, 1, 1.5, 2, 2.25, 3, 3.75, 4, 4.25]
        with patch.object(chat.urllib.request, "urlopen", side_effect=responses) as http, \
                patch.object(chat.time, "monotonic", side_effect=times):
            rows = list(chat.replay("http://cold", "http://warm", "data:image/png;base64,AA=="))
        requests = [call.args[0] for call in http.call_args_list]
        self.assertEqual([r.host for r in requests], ["warm", "cold", "warm", "cold", "warm"])
        self.assertEqual(requests[1].data, requests[2].data)
        self.assertEqual(requests[3].data, requests[4].data)
        return rows, json.loads(requests[-1].data)["messages"]

    def test_follow_up_and_image(self):
        (follow, image), messages = self.run_chat()
        self.assertIn("español", messages[0]["content"])
        self.assertIn("日本語", messages[2]["content"])
        self.assertEqual([messages[i]["content"] for i in (1, 3)], ["reply", "reply"])
        self.assertEqual(messages[4]["content"][1]["image_url"]["url"], "data:image/png;base64,AA==")
        for row, total, reused, saved in [(follow, 150, 101, 250), (image, 500, 151, 500)]:
            self.assertEqual(row["cold"]["evaluated_tokens"], total)
            self.assertEqual(row["warm"]["reused_tokens"], reused)
            self.assertEqual(row["warm"]["evaluated_tokens"], total - reused)
            self.assertEqual(row["ttft_saved_ms"], saved)

    def test_reject_bad_replays(self):
        for change in (dict(follow=0), dict(image=101), dict(image=501), dict(cold=1), dict(last_id=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_chat(**change)


class GateTests(unittest.TestCase):
    def test_preserved_turn1(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "checkpoint").mkdir()
            (out / "sessions/A").mkdir(parents=True)
            (out / "checkpoint/session.bin").write_bytes(b"turn1")
            (out / "sessions/A/session.bin").write_bytes(b"turn2")
            gate.restore_turn1(out)
            self.assertEqual((out / "sessions/A/session.bin").read_bytes(), b"turn1")
            self.assertEqual((out / "checkpoint/session.bin").read_bytes(), b"turn1")

    def test_identity_requires_all_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with self.assertRaises(FileNotFoundError): gate.compare_identity(out)
            for name in gate.ARMS:
                (out / (name + ".identity.json")).write_text(json.dumps({"tokens": [1], "sampling": "sampling-v1"}))
            gate.compare_identity(out)
            for name in gate.ARMS:
                path = out / (name + ".identity.json")
                original = path.read_text()
                path.write_text(json.dumps({"tokens": [2], "sampling": "sampling-v1"}))
                with self.assertRaises(RuntimeError): gate.compare_identity(out)
                path.write_text(original)

    def test_transport_timing_does_not_hide_numerical_changes(self):
        response = {"id": "request1", "choices": [{"logprobs": [0.25]}], "usage": {"total_tokens": 2},
                    "strix": {"token_ids": [7], "sampling": "sampling-v1", "decode_ms": 1}}
        before = gate.http_identity(response)
        response["id"] = "request2"
        response["strix"]["decode_ms"] = 2
        self.assertEqual(before, gate.http_identity(response))
        response["strix"]["token_ids"] = [8]
        self.assertNotEqual(before, gate.http_identity(response))

    def test_missing_digest_fails_closed(self):
        with self.assertRaises(RuntimeError): gate.numerical_digests({"generated_tokens": [1]}, "")
        digest = "a" * 64
        result = gate.numerical_digests({}, 'tiled prompt: ' + json.dumps({"state_digest": digest, "prompt_ms": 12}))
        self.assertEqual(result, {"prompt.state_digest": digest})

    def test_unaligned_target_gate_arm(self):
        source = (TOOLS / "qwen-session-cli-mtp-gate.sh").read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        ast.parse(source)
        # Execute only the pure case selector and workload admission; no engine launch.
        selector = source.split("phase, binary, model, pfile, sfile, output, *flags = sys.argv[1:]", 1)[1].split("if flags[:1]", 1)[0]
        for phase in ("1", "2", "3", "4"):
            scope = {"phase": "unaligned-" + phase}
            exec(selector, scope)
            self.assertTrue(scope["unaligned"])
            self.assertEqual(scope["phase"], phase)
        with self.assertRaises(SystemExit): exec(selector, {"phase": "unaligned-5"})
        admission = source.split("if unaligned and (first != 2", 1)[1].split("if first < 1", 1)[0]
        admission = "if unaligned and (first != 2" + admission
        for first, rows, suffix, flags, valid in ((2,1024,[0]*2046,[],True),
                (1,1024,[0]*2046,[],False), (2,2048,[0]*2046,[],False),
                (2,1024,[0]*2045,[],False), (2,1024,[0]*2046,["--session-mtp-fixed"],False)):
            scope = dict(unaligned=True,first=first,rows=rows,suffix=suffix,flags=flags)
            if valid: exec(admission, scope)
            else:
                with self.assertRaises(SystemExit): exec(admission, scope)
        self.assertIn("alignment_steps=1023", source)

    def test_phased_gate_syntax_and_final_admission(self):
        for name in ("qwen-session-cli-mtp-gate.sh", "qwen-session-http-gate.sh"):
            source = (TOOLS / name).read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
            tree = ast.parse(source)
            passes = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.Constant) and node.value.value == "PASS"]
            self.assertEqual(len(passes), 1)
            self.assertIn("if phase=='7':\n            compare_identity(out)", source)
            if "http" in name:
                self.assertLess(source.index("restore_turn1(out)"), source.index("start('restarted-server')"))

if __name__ == "__main__": unittest.main()
