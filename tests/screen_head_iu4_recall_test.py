"""Exercise the raw dump contract and promotion thresholds on synthetic rows."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory() as directory:
    codes, scales, hidden = (Path(directory) / name for name in ("codes", "scales", "hidden"))
    matched = struct.pack("<ff", 1, 0) * 1536
    tail = bytes(1024) + bytes([7]) * 512

    def run(vocab, states, status, *fields):
        codes.write_bytes(bytes([1]) * 1536 + tail + bytes((vocab - 2) * 1536))
        scales.write_bytes(struct.pack("<e", 1) * (48 * vocab))
        hidden.write_bytes(states)
        result = subprocess.run([sys.argv[1], codes, scales, hidden, "1", "1"],
                                capture_output=True, text=True, check=False)
        if result.returncode != status or not set(fields).issubset(result.stdout.split()):
            raise AssertionError(result)

    # Suppress the tail so the prefix alone certifies the first token.
    easy = matched[:8192] + bytes(4096)
    run(101, easy * 9, 0, "rows=9", "top1_recall=1", "full_scans=0")
    run(100, easy, 1, "median_survivor_pct=1", "misses=0")
    # The last row's winner is invisible to the prefix. Median still passes.
    run(101, easy * 8 + matched, 1, "misses=1", "final_misses=0", "full_scans=1")
    run(101, easy + bytes(len(easy)), 1, "full_scans=1", "misses=0")
    run(101, easy[:-1], 2)
