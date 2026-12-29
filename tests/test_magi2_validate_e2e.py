"""Run with the CPU binaries on PATH to include native integration checks."""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import magi2_validate_e2e as validate

CLI = shutil.which("strix-magi2-cli")


class Readiness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name) / "paths example.json"
        self.data = dict(magi2_dir="models/MAGI-2 NVFP4", text_encoder="encoder.gguf",
                         turbo_vaed="TurboVAED", ear_vae="ear.pyt", wan22_vae="wan.pth")
        self.save(self.data)

    def save(self, data):
        self.config.write_text(json.dumps(data), encoding="utf-8")

    def test_paths(self):
        env = {"STRIX_MAGI2_DIR": "fallback"}
        self.assertEqual(validate.resolve(self.config, "i2v", env),
                         dict(self.data, config_json=str(self.config)))
        del self.data["wan22_vae"]
        self.data["magi2_dir"] = ""
        self.save(self.data)
        paths = validate.resolve(self.config, "t2v", env)
        self.assertIsNone(paths["wan22_vae"])
        self.assertEqual(paths["magi2_dir"], "fallback")
        self.assertIsNone(validate.resolve(self.config, "t2i", env)["wan22_vae"])
        for mode in ("i2i", "i2v", "r2v"):
            with self.assertRaisesRegex(ValueError, "wan22_vae"):
                validate.resolve(self.config, mode, env)

    def test_invalid(self):
        for data in ([], {}, dict(self.data, typo="x"), dict(self.data, ear_vae=None),
                     dict(self.data, text_encoder="bad\0path")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.save(data)
                validate.resolve(self.config, "t2v", {})

    @unittest.skipUnless(os.name == "posix" and CLI, "requires POSIX and strix-magi2-cli")
    def test_plan_matrix(self):
        script = Path(validate.__file__).parent / "bench/magi2_strix_plan_matrix.sh"
        for options, estimates in [([], [60469, 120938, 126888, 127340]),
                                   (["--reserve-gib", "10"], [58648, 117296, 123246, 123698]),
                                   (["--reserve-gib", "15"], [55614, 111228, 117178, 117630])]:
            output = subprocess.check_output(["sh", script, *options], text=True)
            rows = [line.split() for line in output.splitlines()[2:]]
            self.assertEqual([(r[0], r[1], int(r[2]), int(r[3]), r[-1]) for r in rows],
                             [(mode, name, slots, slots, "PASS")
                              for mode in ("t2i", "i2i", "t2v", "i2v", "r2v")
                              for name, slots in zip(validate.PAYLOAD, estimates)])

    def test_topologies(self):
        for name, ranks, payload in (("1x", 1, 0), ("ep2-rep", 2, 4831838208),
                                     ("ep2-hybrid", 2, 16106127360), ("pp2", 2, 402653184)):
            split = name in ("ep2-hybrid", "pp2")
            slots = 63444 if name == "ep2-hybrid" else 63670 if split else 60469
            fixed = 6063872584 if name == "ep2-hybrid" else 5663872584 if split else 11327745168
            plan = dict(dry_run=True, mode="t2v", topology=name, tokens=8192,
                        paths=self.data, usb4_payload_bytes_per_step=payload,
                        residency=dict(ranks=ranks, reserve_gib_per_rank=7,
                                       usable_bytes_per_rank=118326349004,
                                       fixed_bytes_per_rank=fixed, slots_per_rank=slots,
                                       resident_slots=ranks * slots, total_slots=147456,
                                       overflow_bytes=(147456 - ranks * slots) * 1769472),
                        lifecycle=dict(order_and_dit_budget_ok=True, reference_enabled=False,
                                       peak_dit_bytes_per_rank=fixed + slots * 1769472,
                                       stages=validate.STAGES))
            if name == "pp2":
                plan.update(additional_return_bytes_per_video_row=96,
                            additional_return_bytes_per_audio_row=128)
            validate.check_plan(plan, name, self.data, "t2v")
            for section, key in ((plan, "usb4_payload_bytes_per_step"),
                                 (plan["residency"], "ranks"), (plan["lifecycle"], "stages")):
                with patch.dict(section, {key: None}), self.assertRaisesRegex(ValueError, key):
                    validate.check_plan(plan, name, self.data, "t2v")

    @patch.object(validate, "check_plan")
    @patch.object(subprocess, "run")
    def test_verifier(self, run, check):
        run.return_value.stdout = "{}"
        args = ["--config", str(self.config)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(validate.main(args), 0)
            self.assertEqual(run.call_count, 4)
            self.assertEqual(validate.main(args + ["--sha256"]), 0)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0].stem, "magi2_shard_verify")
            self.assertEqual(cmd[1:], [self.data["magi2_dir"], "--sha256"])
            run.side_effect = [run.return_value] * 4 + [subprocess.CalledProcessError(1, cmd)]
            self.assertEqual(validate.main(args + ["--verify-shards"]), 1)
            self.assertEqual(run.call_args.args[0][1:], [self.data["magi2_dir"]])

    @unittest.skipUnless(CLI, "put strix-magi2-cli on PATH")
    def test_sequence_export(self):
        for mode in ("t2v", "i2v", "r2v", "t2i", "i2i"):
            out = self.config.with_name(mode + ".json")
            video = mode.endswith("v")
            args = [CLI, "--config", self.config, "--mode", mode, "--width", "32",
                    "--height", "16", "--frames", "5" if video else "1",
                    "--steps", "2", "--text-rows", "2", "--out", out]
            if video:
                args += ["--audio-len", "3", "--fps", "25", "--prompt", 'a "clip"']
            else:
                args += ["--prompt-features", "features.bin"]
            if mode.startswith("i"):
                args += ["--input-image", "image.png"]
            if mode == "i2i":
                args += ["--strength", "0.5"]
            plan = json.loads(subprocess.check_output([*args, "--dry-run", "--print-plan"]))
            self.assertFalse(out.exists())
            self.assertEqual(plan["latent_grid"], [2 if video else 1, 1, 2])
            subprocess.check_call(args)
            seq = json.loads(out.read_text())
            self.assertEqual(len(seq["coords"]), 9 if video else 4)
            self.assertEqual(seq["clean_video_rows"], 2 if mode == "i2v" else 0)
            self.assertEqual(seq["schedule"][1]["video"], .875)
            self.assertEqual(seq["schedule"][1]["audio"], .75 if video else 0)
            self.assertEqual(seq["prompt_features"], None if video else "features.bin")

    @unittest.skipUnless(CLI, "put strix-magi2-cli on PATH")
    def test_image_modes(self):
        del self.data["wan22_vae"]
        self.save(self.data)
        args = ["--config", str(self.config), "--steps", "25", "--width", "768",
                "--height", "512", "--seed", str(2**64 - 1)]
        image = ["--input-image", 'source "one".png', "--strength", "1"]
        with patch.dict(os.environ, STRIX_MAGI2_WAN22_VAE=""):
            plan = json.loads(subprocess.check_output([CLI, "--dry-run", "--mode", "t2i", *args]))
            self.assertIsNone(plan["paths"]["wan22_vae"])
            self.assertFalse(plan["lifecycle"]["reference_enabled"])
            for key, value in dict(steps=25, width=768, height=512, seed=2**64 - 1).items():
                self.assertEqual(plan[key], value)
            bad = subprocess.run([CLI, "--dry-run", "--mode", "i2i", *args, *image],
                                 capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("wan22_vae", bad.stderr)
        with patch.dict(os.environ, STRIX_MAGI2_WAN22_VAE="wan"):
            plan = json.loads(subprocess.check_output([CLI, "--print-plan", "--mode", "i2i",
                                                       *args, *image]))
            self.assertEqual(plan["input_image"], image[1])
            self.assertEqual(plan["strength"], 1)
            self.assertTrue(plan["lifecycle"]["reference_enabled"])
            self.assertEqual(validate.main(["--bin-dir", str(Path(CLI).parent), "--mode", "i2i",
                                            *args, *image]), 0)

    @unittest.skipUnless(CLI, "put strix-magi2-cli on PATH")
    def test_rejections(self):
        cases = [["--mode", "unknown"], ["--input-image", "img"], ["--mode", "t2i", "--strength", "1"],
                 ["--mode", "i2i", "--strength", "1"], ["--mode", "i2i", "--input-image", "img"]]
        for flag in ("--steps", "--width", "--height"):
            cases.extend([flag, n] for n in ("0", "-1", "1.5", str(2**31)))
        cases.extend(["--seed", n] for n in ("-1", "1x", str(2**64)))
        cases.extend(["--mode", "i2i", "--input-image", "img", "--strength", n]
                     for n in ("0", "-0.1", "1.01", "nan", "inf", "0.6x"))
        for args in cases:
            with self.subTest(args=args):
                result = subprocess.run([CLI, "--dry-run", "--config", self.config, *args],
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)

    @unittest.skipUnless(CLI, "put strix-magi2-cli on PATH")
    def test_native(self):
        del self.data["ear_vae"]
        self.save(self.data)
        with patch.dict(os.environ, STRIX_MAGI2_EAR_VAE="ear.pyt", STRIX_MAGI2_DIR="ignored"):
            self.assertEqual(validate.main(["--bin-dir", str(Path(CLI).parent),
                                            "--config", str(self.config), "--mode", "r2v"]), 0)


if __name__ == "__main__":
    unittest.main()
