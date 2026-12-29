import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "rot_lut_sensitivity_from_panel.py"


class PanelTest(unittest.TestCase):
    def run_report(self, report, *options, suffix=".json"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("report" + suffix)
            path.write_text(report, encoding="utf-8")
            return subprocess.run([sys.executable, str(SCRIPT), str(path), *options],
                                  text=True, capture_output=True)

    def test_csv_to_tsv(self):
        result = self.run_report("layer,matrix,bpw,sens\n3,mlp.gate_proj.weight,2.5,0.12\n",
                                 suffix=".csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "layer.3.gate_proj\t2.5\t0.12\t275\n")

    def test_widths(self):
        targets = [1.75, 2.49, 2.5, 2.99, 3, 3.68, 3.69, 4.5, 5.13]
        report = json.dumps({"rows": [{"tensor": f"bank#{i}", "target_bpw": v}
                                      for i, v in enumerate(targets)]})
        for flags, tail in [([], [4, 4, 6]), (["--ncrtlt01"], [325, 325, 325])]:
            result = self.run_report(report, "--format", "json", *flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = json.loads(result.stdout)
            self.assertEqual(rows[0], dict(key="bank#0", target_bpw=1.75,
                                           sensitivity=0, bits_override=225))
            self.assertEqual([r["bits_override"] for r in rows],
                             [225, 225, 275, 275, 325, 325] + tail)

    def test_invalid_reports(self):
        valid = dict(layer=1, matrix_kind="up_proj", bpw=3)
        for report in [[], [valid, valid], [{"key": "x", "sens": 1}],
                       [dict(valid, bpw="NaN")], [dict(valid, key="x\ty")]]:
            result = self.run_report(json.dumps(report))
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
