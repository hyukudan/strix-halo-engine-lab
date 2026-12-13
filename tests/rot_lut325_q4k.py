"""Feed the host test's exact matrices through the shared Q4_K encoder."""
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("Q4_K conversion needs numpy")
    sys.exit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "weight"))
from ggml_ref_quant import quant_q4_k  # noqa: E402


def main(binary):
    with tempfile.TemporaryDirectory() as directory:
        samples = Path(directory) / "samples.f32"
        encoded = Path(directory) / "weights.q4k"
        subprocess.run([binary, "--samples", samples], check=True)
        weights = np.fromfile(samples, dtype=np.float32).reshape(-1, 256)
        encoded.write_bytes(quant_q4_k(weights))
        subprocess.run([binary, "--q4k", encoded], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
