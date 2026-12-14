"""Synthetic, CPU-only capture checks for the HY4 long-window reducer."""
import contextlib
import importlib.util
import io
import json
import pathlib
import struct
import tempfile
import unittest

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("long_gate", ROOT / "scripts/bench/hy4/long_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class LongGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = pathlib.Path(tmp.name)
        self.manifest = self.d / "windows.tsv"
        self.manifest.write_text("".join(f"w{i} prose d{i} 2048\n" for i in range(4)))
        self.pos = np.arange(2047, 2247)
        self.ref = np.zeros((200, 32), "<f4")
        self.ref[:, 2] = 2.
        self.ref[::3, 3] = 3.  # Held-out labels cannot all be the reference argmax.
        null = self.ref.copy()
        null[:, 1] = 0.01
        for i in range(4):
            doc = f"d{i}"
            (self.d / f"{doc}.ids").write_text("2\n" * 2248)
            self.matrix(f"ref-{doc}-1", self.ref)
            self.arm(doc, 2048, self.ref)
            self.matrix(f"null-{doc}-2048", null)
            self.receipt(f"null-{doc}-2048", 1223, True)

    def matrix(self, name, data):
        data.tofile(self.d / f"{name}.f32")
        np.savetxt(self.d / f"{name}.f32.pos", self.pos, fmt="%d")

    def receipt(self, name, rows, null=False):
        route = f"in-{name}.rte"
        (self.d / route).write_bytes(struct.pack("<8s6I", gate.MAGIC, 1, 0, 1, rows, 1, 0) + bytes(rows * 8))
        meta = {"in": {"path": route, "complete": True, "records": 1, "consumed": 1, "rows": rows},
                "local_flips": {"slots": rows, "ids": 0}}
        if null:
            meta["null"] = {"layer": 1, "seed": 1, "nudged": 1}
        (self.d / f"{name}.err").write_text("strix-route-file/v1 " + json.dumps(meta) + "\n")

    def arm(self, doc, rows, data):
        name = f"arm-{doc}-2048" if rows == 2048 else f"armr{rows}-{doc}-2048"
        data.tofile(self.d / f"{name}.f32")
        trace = "".join(f"pos {p} in 2 argmax 2\n" for p in self.pos)
        (self.d / f"{name}.log").write_text(f"prefill tokens=2048 rows={rows} ms=1\n" + trace)
        self.receipt(name, 2247)

    def score(self, expected, *args):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
            rc = gate.main(["gate", str(self.d), str(self.manifest), "--vocab", "32", *args])
        self.assertEqual(rc, expected, buf.getvalue())
        return buf.getvalue()

    def test_select_width_and_receipts(self):
        adverse = self.ref[:, ::-1].copy()
        for i in range(4):
            self.arm(f"d{i}", 4096, adverse)
        lines = self.score(0, "--r1")
        self.assertIn("route flips local replay", lines)
        self.assertNotIn("flips free", lines)
        report = self.d / "report.json"
        self.score(1, "--rows", "4096", "--json", str(report))
        capture = json.loads(report.read_text())["windows"][0]["capture"]
        self.assertEqual(capture["candidate_receipt"], "armr4096-d0-2048.err")
        self.assertEqual(capture["prompt_rows"], 4096)

    def test_null_must_move_in_every_window(self):
        self.matrix("null-d2-2048", self.ref)
        self.assertIn("equals the reference", self.score(2))

    def test_displaced_candidate_and_null(self):
        path = self.d / "arm-d0-2048.f32.pos"
        np.savetxt(path, self.pos + 1, fmt="%d")
        self.assertIn("positions differ", self.score(2))
        path.unlink()
        np.savetxt(self.d / "null-d0-2048.f32.pos", self.pos + 1, fmt="%d")
        self.assertIn("null positions", self.score(2))

    def test_conflicting_reference_and_bad_size(self):
        self.matrix("ref-d0-2", -self.ref)
        self.assertIn("conflicting reference", self.score(2))
        self.matrix("ref-d0-2", self.ref)
        with (self.d / "arm-d0-2048.f32").open("ab") as f:
            f.write(b"x")
        self.assertIn("FP32 logits", self.score(2))

    def test_stale_replay_and_wrong_teacher(self):
        (self.d / "arm-d0-2048.err").write_bytes((self.d / "arm-d1-2048.err").read_bytes())
        self.assertIn("replayed", self.score(2))
        (self.d / "d0.ids").write_text("1\n" * 2248)
        self.assertIn("teacher inputs", self.score(2))

    def test_fractional_labels_and_wrong_cut(self):
        trace = self.d / "arm-d0-2048.log"
        trace.write_text(trace.read_text().replace("tokens=2048", "tokens=2047"))
        self.assertIn("cut", self.score(2))
        (self.d / "d0.ids").write_text("2.5\n" * 2248)
        self.assertIn("unsigned decimal", self.score(2))

    def test_duplicate_route_pieces(self):
        first = self.d / "in-arm-d0-2048.rte"
        second = self.d / "in-arm-d1-2048.rte"
        args = ["routes-pos", str(self.d / "pos.npz"), f"{first}:0", f"{second}:0"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gate.main(args), 0)
            data = bytearray(second.read_bytes())
            data[32] ^= 1
            second.write_bytes(data)
            with self.assertRaisesRegex(SystemExit, "conflicting routes"):
                gate.main(args)


if __name__ == "__main__":
    unittest.main()
