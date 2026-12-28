"""Integration checks for host paths whose enclosing engines require GPU kernels."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
served = (root / "apps/cuda_qwen_serve_main.cu").read_text()
assert "model_id{qx::kShape.name}" in served and "bind_declared_arms(qx::kDrafterArms" in served
assert "step_lone(*live.front(), streams.front(), opt.depth, opt.min_p)" in served
assert "s.lane->plan_draft(depth, min_p)" in served and "step.drafted = s.lane->drafted()" in served
hip_root = root / "src/qwen35/hip"
hip = "\n".join((hip_root / f"engine{suffix}").read_text()
                for suffix in (".hip", "_impl.hpp", "_decode.hip", "_prefill.hip", "_verify.hip"))
assert "g_wide" not in hip
# All HIP MTP routes must bind the extracted core kernels, including the host-fed path.
for retired in ("embed_kernel", "concat2_kernel"):
    assert not re.search(r"\b" + retired + r"\s*<<<", hip), f"stale private launch: {retired}"
impl = hip[hip.index("struct HipEngine::Impl"):]
assert "WideScratch wide;" in impl
destructor = impl[impl.index("~Impl()"):impl.index("template <class T>")]
assert destructor.index("hipStreamSynchronize") < destructor.index("hipFree")
for member in ("codes", "deltas", "g", "u"):
    assert f"fr(wide.{member})" in destructor
for line in impl.splitlines():
    code = line.split("//", 1)[0]
    # Word boundary: only the dense linear()/glu() calls, not attend_core_linear() or attend_linear().
    if re.search(r"\b(?:linear|glu)\(", code):
        assert code.rstrip().endswith(", stream, wide, iu4);")  # every dense call carries both engine-owned scratches

cuda_root = root / "src/qwen35/cuda"
cuda = (cuda_root / "engine.cu").read_text()
state = (cuda_root / "engine_impl.cuh").read_text()
assert state.index("pf.sl.clear();") < state.index("allocations.clear();")
for name in ("CudaEngine::from_gguf(", "CudaEngine::synthetic("):
    factory = cuda[cuda.index(name):]
    assert factory.index("opt.prefill_slots < 1 || opt.prefill_slots > 2") < factory.index("P.opt = opt;")
prefill = (cuda_root / "engine_prefill.cu").read_text()
assert "prefill effective slots:" in prefill and "prefill-admission:" in cuda
assert "dense_big_fast8_supported()" in prefill
big = (root / "src/cuda/core/dense/dense_big.cu").read_text()
assert "get_table(S, mode," in big
assert '#include "../lowprec/bound_fp8.cuh"' in big
# The e4m3 GEMM body and its quantizer live in the shared low-precision home; check their guards too.
fp8 = (root / "src/cuda/core/lowprec/bound_fp8.cuh").read_text()
# Track conditional scopes: an else/elif must not inherit the positive guard.
scopes = []
conversions = 0
for number, line in enumerate(big.splitlines() + fp8.splitlines(), 1):
    directive = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
    if directive:
        kind, condition = directive.groups()
        guarded = condition.strip() == "defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890"
        if kind in ("if", "ifdef", "ifndef"):
            scopes.append(guarded if kind == "if" else False)
        elif kind in ("else", "elif"):
            scopes[-1] = guarded if kind == "elif" else False
        else:
            scopes.pop()
    uses = re.findall(r"\bcvt(?:\.[A-Za-z0-9_]+)*\.e4m3[A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*\b", line.split("//", 1)[0])
    if uses:
        assert any(scopes), f"unguarded E4M3 conversion at dense_big.cu + bound_fp8.cuh line {number}"
        conversions += len(uses)
assert conversions >= 1, "expected E4M3 conversion instructions"  # one guarded e4m3_pair helper serves every quantizer
assert not scopes, "unbalanced preprocessor scopes"
for marker, guard in (("cudaError_t dense_big_split(", "f8"), ("cudaError_t dense_big_gemm(", "a.f8")):
    function = big[big.index(marker):]
    assert function.index(f"if ({guard} && !dense_big_fast8_supported())") < function.index("Scratch& S")
print("engine ownership, dispatch wiring, slot bounds and FAST8 guards: PASS")
# Every main-session window entry runs the shared input prologue (bounds + decode_attn8 shadow catch-up) before run_rows.
windows = (cuda_root / "engine_decode.cu").read_text() + (cuda_root / "engine_verify.cu").read_text()
calls = [m.start() for m in re.finditer(r"\brun_rows\(rows, want\)", windows)]
assert len(calls) >= 2, "expected forward and forward_fed to reach run_rows"
for call in calls:
    header = windows.rfind("\nRowsOut CudaEngine::Impl::", 0, call)
    entry = windows[header:call]
    assert "window_prologue(rows);" in entry, "a run_rows entry skips window_prologue: " + entry[:80].strip()
assert windows.count("decode8_catch_up();") == 1, "the decode_attn8 catch-up belongs to window_prologue only"
print("window entries share the input prologue: PASS")
