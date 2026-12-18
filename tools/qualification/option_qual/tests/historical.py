"""Reproduce the exact option-qualification revisions used by the compatibility tests.

The original commits predate the squash and are absent from public clones.
The fixture stores only differences against a published base. A pair copies
base lines [start:stop], a string inserts literal UTF-8. Never execute a
reconstruction unless its bytes match the original module's SHA-256.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

KIT = Path(__file__).resolve().parents[1]
BASE = "1bb94ba4ba4f47c5b6559b8a0247c85503f23021"
PINS = {
    "9344a7aeae2a0fe05125a9007f0ff5063fc3d0d0": {
        "analyze": "74490c50da9d35d46627e847c535ea904b8adf7b27793748d8063c24f366bf28",
        "plan": "1ef835b7cfa00ec3e6b147f1c193510c26546002b9b0d1260f7b353cf60e7c17"
    },
    "cd13ad3692c3513fe6ddcd23a24315d2fe4a035a": {
        "analyze": "c38b3e264c2228755a5dd5bb02b03e0949d4fac5393477a275123f429df4ee96",
        "evidence": "1e0c931c59480f73c7b275bea7e7892fd51a3d1fbd7de10629bf0e2ed56eed9a",
        "plan": "1ef835b7cfa00ec3e6b147f1c193510c26546002b9b0d1260f7b353cf60e7c17",
        "receipt": "aee2464426315ab8a0aab57918faade99ce0c9f19ef065d3e9ec2aa3adb7a65a",
        "reduce": "c7626b59f79834e018402ad2711b4ca642f618e4c89f7483de497336ebe432f8",
        "run": "eb4e2d01331271b0024b42309f25049fc4b8076d1cd12b6e47a1df087ade903c"
    },
    "ded24908b905262a33eefdb5bcb9c34c43947d25": {
        "analyze": "bfe4024b10c5dbd24a8ba4e16f7112dac2ead6932da2c169f990975617f6043a",
        "plan": "8d17113400faf6ea6989eed71360e64d1738b2b5338681a714debc4c764ddaa8"
    },
    "e2f0d9b95d65bf2b331161ace1332f4a720bdc0b": {
        "run": "a389b715a423284395e2a589c224dcb41696032fad5944f372375632c33f2c76"
    }
}
PARTS = json.loads((KIT / "tests/fixtures/historical.json").read_text(encoding="utf-8"))


def reconstruct(base, parts):
    # A Windows checkout may use CRLF. The pinned Git blobs use LF.
    lines = base.replace(b"\r\n", b"\n").splitlines(keepends=True)
    return b"".join(part.encode("utf-8") if isinstance(part, str) else b"".join(lines[slice(*part)])
                    for part in parts)


def source(commit, name):
    revision, = (rev for rev in PINS if rev[:9] == commit)
    expected = PINS[revision][name]
    parts = PARTS[f"{commit}/{name}.py"]
    data = reconstruct((KIT / f"{name}.py").read_bytes(), parts)
    if hashlib.sha256(data).hexdigest() != expected:
        # The working file may have evolved. Fall back only to the pinned
        # repo base, without changing the checkout or trusting new bytes.
        original = subprocess.check_output(
            ["git", "show", f"{BASE}:tools/qualification/option_qual/{name}.py"], cwd=KIT)
        data = reconstruct(original, parts)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"historical source digest mismatch: {revision}/{name}.py")
    return data


def verify():
    count = 0
    for revision, names in PINS.items():
        for name in names:
            source(revision[:9], name)
            count += 1
    print(f"Verified {count} historical modules from {len(PINS)} revisions")


if __name__ == "__main__":
    try:
        verify()
    except subprocess.CalledProcessError:
        if sys.argv[1:] != ["--fetch-base"]:
            raise
        # CI only needs history if a later commit edits a base module.
        subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "origin", BASE], cwd=KIT, check=True)
        verify()
