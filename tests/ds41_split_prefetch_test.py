"""Run the production exchange callback and native weight selection without HIP."""

from pathlib import Path
import shutil
import subprocess
import tempfile


def test_split_prefetch():
    root = Path(__file__).resolve().parents[1]
    src = (root / "src/hip_deepseek41_batch_forward.hip").read_text(encoding="utf-8")
    combine = src.split("case Op::combine: {", 1)[1].split("pending_sum = PendingSum", 1)[0]
    assert combine.count("during_exchange();") == 2  # packed and posted
    assert combine.count("}, during_exchange,") == 2  # staged and ready
    assert combine.count("}, during_exchange);") == 2  # copied halves
    callback = combine[combine.index("const auto during_exchange"):combine.index("ds41::HalfSumView v;")]
    pf = src.split("const auto prefetch_after =", 1)[1].split("check(hipGetLastError()", 1)[0]
    assert "if (whole_graph || m.prefetch_bytes == 0U) return;" in pf
    assert pf.index("hipEventRecord") < pf.index("hipStreamWaitEvent") < pf.index("ps = m.prefetch_stream")
    native = pf[pf.index("if (m.shared_mode == 2 && w.ends_with"):pf.rindex("left -= size;")]
    program = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string_view>
struct alignas(16) uint4 { unsigned x[4]; };
int main() {
    struct { unsigned shared_mode, prefetch_bytes; struct { unsigned rank; } options; } m{};
    int s = 0;
    for (bool partial_shared : {false, true})
    for (bool deferred : {false, true})
    for (unsigned budget : {0U, 64U}) {
        m.prefetch_bytes = budget;
        auto* deferred_shared = deferred ? &s : nullptr;
        int reads = 0, launches = 0;
        auto enqueue_shared = [&](int) { ++launches; };
        auto prefetch_after = [&](int&) { ++reads; };
        """ + callback + r"""
        during_exchange();
        assert(launches == (!partial_shared && deferred));
        assert(reads == (budget && !launches));
    }
    constexpr bool tp = false;
    m.shared_mode = 2;
    struct { alignas(16) std::uint8_t p[256]; std::uint64_t n = 256; } d{};
    for (unsigned rank : {0U, 1U})
    for (std::uint64_t left : {0U, 15U, 16U, 127U, 128U, 512U})
    for (std::string_view w : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
        m.options.rank = rank;
        unsigned calls = 0;
        auto touch = [&](const uint4* ptr, std::uint64_t count) {
            assert(reinterpret_cast<const std::uint8_t*>(ptr) == d.p + rank * 128U);
            assert(count == std::min<std::uint64_t>(128U, left) / 16U);
            ++calls;
        };
        do {
            """ + native + r"""
        } while (false);
        assert(calls == (left >= 16U && !w.starts_with("ffn_down")));
    }
}
"""
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        Path(tmp, "check.cpp").write_text(program, encoding="utf-8")
        if shutil.which("cl"):
            cmd = ["cl", "/nologo", "/std:c++20", "/EHsc", "check.cpp"]
        else:
            cmd = ["c++", "-std=c++20", "check.cpp", "-o", "check.exe"]
        subprocess.run(cmd, cwd=tmp, check=True)
        subprocess.run([str(Path(tmp, "check.exe"))], cwd=tmp, check=True)


if __name__ == "__main__":
    test_split_prefetch()
