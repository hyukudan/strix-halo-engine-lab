"""Exercise panel conversion and held-out NCRTLT01 selection with the CPU packer."""

import json
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from rot_lut_pack_build_cone_cache_test import write_moments_v4


CONVERTER = Path(__file__).resolve().parents[1] / "tools" / "rot_lut_sensitivity_from_panel.py"
N = 128


def calibration(heldout="test", start=40):
    return ["--moments", "fit", "--heldout-moments", heldout,
            "--fit-start", "0", "--test-start", str(start)]


def fixture(d):
    # Identical weights and training statistics. Only the held-out covariance
    # differs, so W1 should improve while W2 should retain the plain payload.
    matrix = random.Random(42).randbytes(N * N // 2) + bytes([127]) * (N * N // 32)
    (d / "weights").write_bytes(matrix * 2)
    corr = [1.0 if i == j else 0.9 for i in range(N) for j in range(i + 1)]
    eye = [float(i == j) for i in range(N) for j in range(i + 1)]
    for name, start, second in [("fit", 100, corr), ("test", 200, eye)]:
        write_moments_v4(d / name, N, [("3.0.w1", 40, corr, ["w1"]),
                                       ("3.0.w2", 40, second, ["w2"])], first_id=start)


def check(exe, d):
    fixture(d)
    out = d / "packed"

    def run(*args, refusal=None):
        out.unlink(missing_ok=True)
        result = subprocess.run([exe, "--in", "weights", "--out", out.name, "--layer", "3",
                                 "--expert-count", "1", "--hidden", str(N), "--latent", str(N),
                                 *args], cwd=d, capture_output=True, text=True)
        if refusal:
            assert result.returncode != 0 and refusal in result.stderr, result
            assert not out.exists() and not result.stdout, result
            return
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout)
        del receipt["seconds"]
        return receipt, result.stderr, out.read_bytes()

    banks = {}
    for bpw, bits in [(2.25, 225), (2.5, 275), (4.5, 325)]:
        panel = [dict(layer=3, matrix=m, bpw=bpw, sens=0.25) for m in ("w1", "w2")]
        (d / "panel.json").write_text(json.dumps(panel), encoding="ascii")
        explicit = ["--layer-bits", str(bits)]
        baseline = run(*explicit)[2]
        reference = run(*explicit, *calibration())
        receipt, errors, payload = reference
        size = N * N * bits // 800
        banks[bits] = payload[64:64 + size], payload[64 + size:]
        assert payload[:8] == b"NCRTLT01" and struct.unpack_from("<H", payload, 12) == (bits,)
        assert receipt["bits"] == bits and receipt["backend"] == "cpu"
        assert receipt["bytes"] == len(payload) == 64 + 2 * size
        assert receipt["calibrated_matrices"] == 1 and receipt["calibrated"] is False
        assert payload[64:64 + size] != baseline[64:64 + size]
        assert payload[64 + size:] == baseline[64 + size:]
        rows = re.findall(r"^3\.0\.(w[12]) plain=(\S+) calibrated=(\S+) selected=(\w+)$", errors, re.M)
        assert [(r[0], r[3]) for r in rows] == [("w1", "calibrated"), ("w2", "plain")], errors
        assert float(rows[0][2]) < float(rows[0][1]) and float(rows[1][2]) > float(rows[1][1])
        for table in ("widths.tsv", "widths.json"):
            subprocess.run([sys.executable, CONVERTER, "panel.json", "--ncrtlt01", "-o", table],
                           cwd=d, check=True)
            actual = run("--sensitivity", table, *calibration())
            assert actual == reference, (bits, table, actual[:2], reference[:2])

    (d / "mixed").write_text("layer.3\t2.75\n3:w1\t3\t0\t225\n3:w2\t2.75\t0.5")
    receipt, _, mixed = run("--sensitivity", "mixed", "--bpw-per-score", "1", *calibration())
    assert struct.unpack_from("<IHH", mixed, 8) == (2, 225, 325)
    assert receipt["bits"] == 225 and receipt["w2_bits"] == 325
    assert mixed[64:] == banks[225][0] + banks[325][1]
    (d / "mixed").write_text("layer.3\t2.75\n3:w1\t2.25")
    assert run("--sensitivity", "mixed", *calibration())[2][64:] == banks[225][0] + banks[275][1]

    # Reverse file order and alternate held-out statistics to catch stale layer selection.
    corr = [1.0 if i == j else 0.9 for i in range(N) for j in range(i + 1)]
    eye = [float(i == j) for i in range(N) for j in range(i + 1)]
    for layer in range(36):
        (d / f"moe-{layer:02}.bin").write_bytes((d / "weights").read_bytes())
    for name, start in [("fit", 100), ("test", 200)]:
        records = [(f"{l}.0.w{m}", 40, corr if name == "fit" or l % 2 == m % 2 else eye, [f"w{m}"])
                   for m in (2, 1) for l in reversed(range(36))]
        write_moments_v4(d / name, N, records, first_id=start)
    subprocess.run([exe, "--in-dir", ".", "--out-dir", "layers", "--expert-count", "1",
                    "--hidden", str(N), "--latent", str(N), "--bits", "325", *calibration()],
                   cwd=d, capture_output=True, check=True)
    for layer in range(36):
        data = (d / "layers" / f"moe-{layer:02}.rotlut").read_bytes()
        assert data[:64] == payload[:64]
        w1, w2 = banks[325]
        assert data[64:] == (w1 + w2 if layer % 2 else w2 + w1)
    assert run("--bits", "325", *calibration())[2] == payload

    for text, reason in [("# no rows", "empty sensitivity table"), ("[]", "empty sensitivity table"),
                         ("layer.3\tnan", "invalid target_bpw"), ("[{", "invalid sensitivity JSON"),
                         ("layer.3\t4\t0\t4", "unsupported W1 width 4")]:
        (d / "bad").write_text(text, encoding="ascii")
        run("--sensitivity", "bad", refusal=reason)
    run("--layer-bits", "275,", refusal="invalid --layer-bits width")
    run("--layer-bits", "225,275", refusal="one width per selected layer")
    run("--layer-bits", "275", "--sensitivity", "widths.tsv", refusal="conflicts")
    run("--sensitivity", "widths.tsv", *calibration(start=39), refusal="windows overlap")
    run("--layer-bits", "275", *calibration(heldout="fit"), refusal="share window")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]).resolve(), Path(tmp))
