"""CPU-only source contracts for H3 CUDA forward-step telemetry."""
from pathlib import Path
import unittest


SOURCE = (Path(__file__).resolve().parents[3] / "src/h3/cuda/h3_cuda_forward.cu").read_text()
STEP = SOURCE.split("CudaDitEngine::forward_step(", 1)[1]


class ForwardTelemetryTests(unittest.TestCase):
    def test_resident_bytes(self):
        counter = SOURCE.split("CudaDitEngine::resident_bytes() const", 1)[1].split("}", 1)[0]
        self.assertIn("impl_->resident + impl_->sparse_ws.bytes + impl_->ada_cache.capacity_bytes()", counter)
        self.assertIn("timings->resident_gb = static_cast<double>(resident_bytes()) / "
                      "(1024.0 * 1024.0 * 1024.0)", STEP)

    def test_readback_order(self):
        tail = STEP.split('"Euler update"', 1)[1]
        self.assertIn("cudaMallocHost(", STEP)
        self.assertNotIn("download_vec", tail)
        self.assertEqual(tail.count("cudaMemcpyDeviceToHost"), 2)
        self.assertEqual(tail.count("cudaStreamSynchronize("), 1)
        self.assertIn("(!euler || final_euler) ? row_count : 0", tail)
        self.assertIn("euler ? I.euler_state.p : I.d_out_rows.p", tail)
        wait = tail.index("cudaStreamSynchronize(I.stream)")
        for copy in ("cuda_check(cudaMemcpyAsync(flushed, I.d_flushed.p, sizeof(unsigned)",
                     "count ? cudaMemcpyAsync(out_rows, src, count * sizeof(float)"):
            self.assertLess(tail.index(copy), wait)
        for use in ("cuda_check(copied,", "cuda_check(synced,", "std::copy_n(out_rows",
                    "euler->complete = true", "timings->flushed_groups = *flushed",
                    "unpatchify_video(out_rows,"):
            self.assertGreater(tail.index(use), wait)


if __name__ == "__main__":
    unittest.main()
