"""Two rank processes against one process on the real checkpoint probe.

Every arm writes the same two-position probe. One process holds all experts,
with and without replayed launches, and two ranks hold half each and join
their expert slots over a loopback TCP link. The probe bytes must be equal."""
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

exe, index, experts = sys.argv[1:]
with tempfile.TemporaryDirectory() as temp:
    def command(name, *extra):
        return [exe, "--model", str(Path(index).parent), "--experts-dir", experts, "--probe",
                str(Path(temp) / name), "--vram-total-gib", "6", "--ram-total-gib", "8", *extra]

    subprocess.run(command("one"), check=True)
    subprocess.run(command("graphs", "--hip-hit-graphs"), check=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        peer = f"127.0.0.1:{probe.getsockname()[1]}"
    # The second rank also replays, so a direct and a replayed rank meet.
    ranks = [subprocess.Popen(command(f"rank{rank}", "--ep2-rank", str(rank), "--ep2-peer", peer,
                                      *(["--hip-hit-graphs"] if rank else [])))
             for rank in range(2)]
    codes = [rank.wait(timeout=1800) for rank in ranks]
    if any(codes):
        raise SystemExit(f"EP2 ranks exited {codes}")
    one = (Path(temp) / "one").read_bytes()
    if not one or not any(one):
        raise SystemExit("empty probe")
    for name in ["graphs", "rank0", "rank1"]:
        if (Path(temp) / name).read_bytes() != one:
            raise SystemExit(f"{name} differs from one process")
    print(f"{len(one)} probe bytes equal: one process, replayed launches and both EP2 ranks")
