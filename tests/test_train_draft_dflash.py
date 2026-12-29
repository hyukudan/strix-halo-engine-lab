"""CPU-only CLI and Nano V2 wire checks for the DFlash trainer."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import hashlib
import io
import json
import re
import struct
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import train_draft_dflash as trainer


def run_cli(path, *args):
    log = io.StringIO()
    argv = ["train_draft_dflash.py", "--out", str(path), "--device", "cpu", *args]
    with patch.object(sys, "argv", argv), redirect_stdout(log):
        trainer.main()
    return [float(x) for x in re.findall(r"loss=(\S+)", log.getvalue())]


class TrainDFlash(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms,
                        torch.are_deterministic_algorithms_enabled(),
                        warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def check_export(self, path, fmt, state):
        raw = path.with_suffix(f".{fmt}.bin").read_bytes()
        magic, version, size = struct.unpack_from("<8sII", raw)
        self.assertEqual((magic, version), (b"NANODRFT", 2))
        h = json.loads(raw[16:16 + size])
        self.assertEqual(raw[16 + size:8192], bytes(8192 - 16 - size))
        self.assertEqual(h["format"], fmt)
        self.assertEqual(h["arch_id"], "DFlashBlockDrafter")
        self.assertEqual(h["file_bytes"], len(raw))
        self.assertEqual(h["sha256"], hashlib.sha256(raw[8192:]).hexdigest())
        header = raw[:8192].replace(h["header_sha256"].encode(), b"0" * 64)
        self.assertEqual(h["header_sha256"], hashlib.sha256(header).hexdigest())
        self.assertEqual(set(h["tensors"]), set(state))
        end = 8192
        for name, x in state.items():
            entry = h["tensors"][name]
            self.assertEqual(entry["shape"], list(x.shape))
            self.assertEqual(entry["offset"], end)
            data = raw[end:end + entry["nbytes"]]
            if x.ndim == 1 or fmt == "fp16":
                y = x if x.ndim == 1 else x.half()
                self.assertEqual(data, y.numpy().tobytes())
            else:
                rows, cols = x.shape
                groups = (cols + 31) // 32
                self.assertEqual(len(data), rows * groups * 17)
                blocks = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(-1, 17)
                scale = (blocks[:, :1].float() - 127).exp2()
                codes = torch.cat((blocks[:, 1:] & 15, blocks[:, 1:] >> 4), 1).long()
                lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
                decoded = lut[codes & 7] * (1 - 2 * (codes >> 3)) * scale
                padded = torch.nn.functional.pad(x, (0, groups * 32 - cols)).view(-1, 32)
                self.assertTrue(((decoded - padded).abs() <= 2 * scale).all())
                self.assertFalse(decoded.view(rows, -1)[:, cols:].any())
            end += len(data)
            self.assertEqual(raw[end:end + (-end % 256)], bytes(-end % 256))
            end += -end % 256
        self.assertEqual(end, len(raw))

    def test_six_steps_and_resume(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "draft.pt"
            args = ("--smoke", "--steps", "6", "--save-every", "3", "--grad-accum", "2",
                    "--lr-schedule", "cosine", "--warmup-steps", "2", "--ema-decay", ".8",
                    "--fredraft", "--eal-weight", ".1", "--kl-temp", "1.2")
            save = torch.save
            saved = []

            def snapshot(ck, f):
                save(ck, f)
                saved.append(ck["step"])
                if ck["step"] == 3:
                    save(ck, resumed)

            resumed = Path(tmp) / "resumed.pt"
            with patch.object(torch, "save", snapshot):
                losses = run_cli(out, *args)
            self.assertEqual(saved, [3, 6])
            self.assertEqual(len(losses), 6)
            self.assertLess(losses[-1], losses[0])
            self.assertEqual(run_cli(resumed, *args, "--resume"), losses[3:])
            ck = torch.load(out, weights_only=True)
            other = torch.load(resumed, weights_only=True)
            self.assertEqual(other["step"], 6)
            self.assertEqual(ck["rng"], other["rng"])
            for key in ("model", "raw_model"):
                for name, value in ck[key].items():
                    self.assertTrue(torch.equal(value, other[key][name]))
            for fmt in ("fp16", "mxfp4"):
                self.check_export(resumed, fmt, ck["model"])

    def test_capture_block_eight(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.pt"
            tokens = torch.arange(12, 24)[None]
            torch.save(dict(tokens=tokens, hidden=torch.ones(1, 12, 3, 5),
                            top_ids=(tokens + 1).unsqueeze(-1),
                            top_logits=torch.ones(1, 12, 1)), data)
            out = Path(tmp) / "draft.pt"
            run_cli(out, "--data", str(data), "--block-size", "8", "--steps", "1",
                    "--hidden", "16", "--n-layers", "2", "--rank", "0", "--vocab", "32")
            state = torch.load(out, weights_only=True)["model"]
            self.assertEqual(state["slots"].shape, (8, 16))
            self.assertNotIn("up.weight", state)
            self.check_export(out, "mxfp4", state)


if __name__ == "__main__":
    unittest.main()
