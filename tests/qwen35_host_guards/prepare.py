"""Extract unchanged host dispatch/control code for CPU-only regression tests.
CUDA kernels are not compiled or emulated; route and ownership behavior is exercised.
"""
from pathlib import Path
import re
import sys
root = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
def extract(path, begin, end):
    text = (root / path).read_text()
    return text[text.index(begin):text.index(end, text.index(begin))]

def body(path, marker):
    text = (root / path).read_text()
    a = text.index(marker)
    b = text.index("{", a)
    depth = 1
    i = b + 1
    while depth:
        depth += (text[i] == "{") - (text[i] == "}")
        i += 1
    return text[a:i]

# Dispatch tests exercise this host function, not unrelated CUDA launchers
# that may be added between it and embedding_rows.
(out / "dispatch.inc").write_text("\n".join(
    body("src/cuda/core/dense/dense.cu", marker)
    for marker in ("cudaError_t dense_rows(", "cudaError_t dense_rows_multi(")
))
# The support predicates only: the SP4 MMA1 row launch between them is a device launch the host guard does not model.
(out / "mma_support.inc").write_text(
    body("src/cuda/core/dense/dense_mma.cu", "static bool dense_mma_supported_up_to(") + "\n" +
    extract("src/cuda/core/dense/dense_mma.cu", "bool dense_mma_supported(const MmaCall& c)", "cudaError_t dense_mma_launch("))
text = (root / "src/cuda/core/dense/nvfp4.cu").read_text()
parts = []
for begin, end in [
    ("using WorkspaceKey", "template <"),
    ("std::map<WorkspaceKey, UniqueHandle<void*, cudaFree>> norm_counters;", "cudaError_t norm_counters_for("),
    ("cudaError_t ensure_ws(", "__global__ void amax_kernel_bf16"),
    ("cudaError_t nvfp4_reserve_workspace(", "bool nvfp4_norm_tail_enabled()"),
]:
    a = text.index(begin)
    parts.append(text[a:text.index(end, a)])
(out / "workspace.inc").write_text("\n".join(parts))
text = (root / "apps/cuda_qwen35_decode_main.cu").read_text()
a = text.index("#ifdef _WIN32", text.index("struct Clock")) if "struct Clock" in text else text.index("#ifdef _WIN32")
opening = text[a:text.index("#endif", a)+len("#endif")]
a = text.index("#ifdef _WIN32", a+len(opening))
closing = text[a:text.index("#endif", a)+len("#endif")]
(out / "sampler.inc").write_text("#undef _WIN32\n#define _popen forbidden_windows_popen\n#define _pclose forbidden_windows_pclose\n#define popen qwen35_guard_popen\n#define pclose qwen35_guard_pclose\nstatic FILE* popen(const char*, const char*) { return stdout; }\nstatic int pclose(FILE*) { return 0; }\nstatic int portable_sampler() {\n" + opening + "\n" + closing + "\nreturn p ? 0 : 1;\n}\n")
(out / "maxrel.inc").write_text(extract("tests/cuda_core/cuda_core_test.cu", "static double maxrel(", "static std::uint32_t* dpos("))

# Audit 686: compile host control code verbatim against an instrumented CUDA runtime.
big = "src/cuda/core/dense/dense_big.cu"
eng = "src/qwen35/cuda/engine_impl.cuh"
decode = "src/qwen35/cuda/engine_decode.cu"
prefill = "src/qwen35/cuda/engine_prefill.cu"
verify = "src/qwen35/cuda/engine_verify.cu"
hip = "src/qwen35/hip/engine.hip"

def engine_method(path, signature):
    return body(path, signature).replace("CudaEngine::Impl::", "", 1)

parts = [body(big, "struct Table {") + ";", body(big, "struct BigCtx {") + ";",
         "using Scratch = BigCtx; enum Mode { kChain, kFold, kSplit };",
         body(big, "constexpr tall::Reduction reduction("),
         body(big, "Scratch& scratch()"), body(big, "cudaError_t bind_device("),
         body(big, "cudaError_t get_table("), body(big, "void dense_big_release("),
         body(big, "BigCtx::~BigCtx()"), body(big, "BigCtx* dense_big_ctx_create()"),
         body(big, "void dense_big_ctx_destroy("), body(big, "bool launch_cache_enabled()"),
         body(big, "bool dense_big_fast8_supported()"),
         body(big, "bool dense_big_fast4_supported()"),
         body(big, "bool dense_big_supported(")]
(out / "audit_big.inc").write_text("\n".join(parts))
parts = [body(eng, "struct Slot {") + ";", body(eng, "struct Pf {") + " pf;",
         engine_method(prefill, "[[nodiscard]] const char* CudaEngine::Impl::big_fallback()"),
         body(eng, "[[nodiscard]] int pf_terms()"),
         engine_method(prefill, "void CudaEngine::Impl::pf_make_slot("),
         engine_method(prefill, "void CudaEngine::Impl::pf_init(")]
text = (root / prefill).read_text()
a = text.index("    if (n == 0)", text.index("RowsOut CudaEngine::Impl::prefill("))
b = text.index("    last_rows = 0;", a)
parts.append("void admit(const std::uint32_t* tokens, std::uint32_t n) {\n" + text[a:b] + "last_rows = 0; ++work; }")
a = text.index("CK(cc::dense_rows(head, xn, logits, 1,")
b = text.index(";", a) + 1
parts.append("void final_head() { " + text[a:b] + " }")
parts.append(body(prefill, "struct Events {") + ";")
(out / "audit_engine.inc").write_text("\n".join(parts))
parts = [body(hip, "bool wide_ok("), body(hip, "struct SiluMul ") + ";"]
# The first linear marker is a declaration; use the definition after glu16.
text = (root / hip).read_text()
a = text.index("void linear(const Tensor&", text.index("void glu16("))
b = text.index("void rmsnorm(", a)
code = text[a:b]
code = code.replace("ops::glu::swiglu_grid_kernel<<<1024, 256, 0, s>>>", "silu_mul_host")
code = code.replace(", ops::glu::NoPreparedStore{}", "")
# The arch launch requirement is a device-side refusal; the host audit runs the bare call.
code = re.sub(r"STRIX_HIP_LAUNCH\(\w+, (.*)\);", r"\1;", code)
(out / "audit_hip.inc").write_text("\n".join(parts) + "\n" + code)
text = (root / "apps/hip_qwen35_spec_main.hip").read_text()
a = text.index("        if (pf_twice) {")
b = text.index("            const unsigned S = 9;", a)
code = text[a:b] + "sampled = true; } }"
(out / "audit_bench.inc").write_text("void bench() {" + code)
text = (root / "apps/cuda_qwen35_decode_main.cu").read_text()
a = text.index("        if (pf_repeat == 0)")
# This fixture supplies only the prefill arguments. Other route checks have their own inputs.
last_prefill_check = text.index("        if (pf_slots < 1 || pf_slots > 2)", a)
b = text.index(";", last_prefill_check) + 1
(out / "audit_cli.inc").write_text("void cli(unsigned pf_repeat, unsigned pf_slots) {" + text[a:b] + "}")

# Keep host attribute initialization verbatim, replacing only the kernel symbol/size. The ceiling goes through
# reserve_smem (verbatim too) and the real per-context table; the fixture supplies the context id and the symbol.
import re
parts = ["template <class Kernel>\n" + body(big, "cudaError_t reserve_smem(")]
big8 = "src/cuda/core/lowprec/bound_fp8.cuh"  # the e4m3 launcher moved to the shared low-precision home
for name, path, marker, stop, kernel in [("big", big, "cudaError_t launch(", "    BigArgs b = a;", 1),
                                         ("big8", big8, "cudaError_t enqueue_bound_fp8(", "    BigArgs b = a;", 2)]:
    text = body(path, marker)
    text = text[text.index("{", text.index(marker)) + 1:text.index(stop)]
    text = re.sub(r"    using C = [^;]+;", "", text)
    text = re.sub(r"    if \(!epilogue_alias_ok\([^;]+;", "", text)  # argument contract, not attribute initialisation
    text = re.sub(r"big_kernel(?:_f8)?<[^>]+>", f"audit_symbol({kernel})", text).replace("C::SMEM", "1")
    assert "reserve_smem(audit_symbol(" in text, "the launcher reserves its shared memory through reserve_smem"
    parts.append("cudaError_t attr_" + name + "() {" + text + "return cudaSuccess; }")
text = body("src/cuda/core/attn_flash.cu", "cudaError_t attention_prefill_flash(")
flash_sms = text[text.index("\n", text.index("if (!can_launch_prefill_flash")):text.index("    const FlashPlan pl")]
parts.append("cudaError_t flash_sms(int& count, bool tail = true) {" +
             flash_sms.replace("FlashTail::off", "false") + "count = sms; return cudaSuccess; }")
shape = body("src/cuda/models/qwen/qwen_qsa.cu", "bool graph_shape(")
qsa_sms = shape[shape.index("\n", shape.index("if (rows > ws.chunk_rows")):shape.index("    shape.rows = rows;")]
parts.append("bool qsa_sms(std::uint32_t& result) {" + qsa_sms + "result = sms; return true; }")
a = text.index("const dim3 grid(pl.jobs);") + len("const dim3 grid(pl.jobs);")
text = re.sub(r"flash_kernel<\w+><<<.*?\);", "", text[a:text.index("    return cudaGetLastError();", a)], flags=re.S)
text = re.sub(r"smem_bytes<\w+>\(\)", "1", re.sub(r"flash_kernel<\w+>", "3", text)).replace("FlashPipe::swz3", "1")
parts.append("cudaError_t attr_flash(int pipe) {" + text + "return cudaSuccess; }")
(out / "audit_attributes.inc").write_text("\n".join(parts))
served = "apps/cuda_qwen_serve_main.cu"
(out / "audit_draft.inc").write_text(
    body(served, "void plan_draft(") + "\n" +
    body(served, "void draft(std::span<const std::uint32_t>").replace(" override", ""))
text = (root / "apps/hip_qwen35_spec_main.hip").read_text()
a = text.index("    std::size_t bad =")
b = text.index(";", a) + 1
(out / "audit_lengths.inc").write_text("std::size_t incomplete(const std::vector<unsigned>& out, const std::vector<unsigned>& ref, unsigned n_gen) { const unsigned n_run = n_gen;" + text[a:b] + "return bad; }")

# The host window guard records scratch writes with its existing CPU mocks.
# Project the shared scatter views into the mocks' by-value inputs.
(out / "window_types.inc").write_text(f'#include "{(root / "src/core/step_inputs_plan.hpp").as_posix()}"\n' + r'''
#include "strix/spec/verify/linear_verify_step.hpp"
#include <array>
#include <bit>
#include <cstring>
namespace session = strix::session;
namespace exec = strix::exec;
namespace si = strix::cuda::core::step_inputs;
namespace spec = strix::spec;
constexpr auto kFeedHostRow = spec::DraftFeed::kHost;
''' + "\n".join([body(eng, "struct StepUpload {") + ";", body(eng, "exec::StepBlock linear_inputs(")]))
parts = [engine_method(decode, "void CudaEngine::Impl::reset() {"),
         engine_method(decode, "void CudaEngine::Impl::window_prologue("),
         engine_method(decode, "RowsOut CudaEngine::Impl::forward("),
         engine_method(verify, "RowsOut CudaEngine::Impl::forward_fed("),
         engine_method(decode, "RowsOut CudaEngine::Impl::forward_top_fed("),
         engine_method(decode, "RowsOut CudaEngine::Impl::run_rows("),
         engine_method(decode, "void CudaEngine::Impl::commit_rows("),
         body(eng, "[[nodiscard]] bool decode8_on()"), body(eng, "[[nodiscard]] bool q4_on()"),
         body(eng, "[[nodiscard]] bool shadow_on()"), body(eng, "[[nodiscard]] std::uint32_t& decode_valid_end()"),
         engine_method(decode, "void CudaEngine::Impl::decode8_catch_up()")]
# Exercise the same prefix selection and publication as a successful large prefill.
parts += [body(eng, "[[nodiscard]] bool attn8_on()"),
          "void prefill_big(std::uint32_t n) {\n" +
          extract(prefill, "    if (attn8_on()) {\n        pf_shadow_init();", "    const std::uint32_t nslots") +
          extract(prefill, "    committed += n;", "    RowsOut o;") + "}"]
code = "\n".join(parts)
# FedRows: forward_fed (MTP feed slots) and forward_top_fed (the previous window's argmax).
for view, uses in (("Linear", 1), ("Tree", 1), ("FedRows", 2)):
    launch = f"si::enqueue(&d_step->step, si::{view}"
    assert code.count(launch) == uses, launch
    code = code.replace(launch, f"mock_enqueue(&d_step->step, si::{view}")
(out / "window.inc").write_text(r'''
    StepUpload step_storage{};
    StepUpload* d_step = &step_storage;
    // forward() refuses a tree window when the KV reader cannot read indexed leaf keys
    // (cuda_core::attention_decode_kv_supports_tree). The mock e4m3 reader has no indexed capacity, so a tree window
    // under decode_attn8 is refused before any launch, as is one under the packed four-bit reader.
    [[nodiscard]] bool supports_tree_kv() const { return !q4_on() && !decode8_on(); }

    void upload_step(StepUpload* dst, const StepUpload& in, std::size_t bytes = sizeof(exec::StepBlock)) {
        check(!capturing, "step upload must run outside graph capture");
        std::memcpy(dst, &in, bytes);
    }

    template <class View>
    static cudaError_t mock_enqueue(const exec::StepBlock* step, View view, unsigned rows, cudaStream_t) {
        const auto threads = si::scatter_rows(view, rows);
        check(threads > 0U, "invalid scatter geometry");
        if constexpr (std::is_same_v<View, si::Tree>) calls += 'R';
        else if constexpr (std::is_same_v<View, si::FedRows>) calls += 'F';
        else calls += 'I';
        for (std::uint32_t i = 0; i < threads; ++i)
            check(si::detail::scatter_row(*step, view, i, rows, threads), "device scatter width mismatch");
        return cudaSuccess;
    }

''' + code)
