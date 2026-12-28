"""Compile production host orchestration with fake allocation/stream operations.

Only HIP launch syntax is replaced; kernel arithmetic and native event semantics
are deliberately outside this host fixture's coverage.
"""
from pathlib import Path
import re
import sys

root, out = map(Path, sys.argv[1:3])
def read(path):
    return (root / path).read_text()
source = read("src/hip_deepseek41_prefill.hip")



def function(marker, body_marker="{"):
    start = source.index(marker)
    brace = source.index(body_marker, start)
    if body_marker != "{":
        brace = source.index("{", brace)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]

# PR720: exercise the actual allocation transaction with fault-injected HIP allocation.
(out / "shared_dev.inc").write_text("template <typename T>\n" + function("struct Dev {") + ";\n" +
                                    function("void clear_allocation_error()") + "\n" + function("void reserve_shared_fast("))
start = source.index("                        reserve_shared_fast(m.sh_gate,")
end = source.index("                        for (std::uint32_t r = 0; r < no;", start)
(out / "shared_alloc.inc").write_text(source[start:end])
start = source.index("if (bytes <= free_bytes && !ds41::try_grow_moe_scratch(")
end = source.index("}", source.index("moe_growth_failed = true;", start)) + 1
(out / "optional_growth.inc").write_text(source[start:end])


# Bind the actual byte counts (the planner's constexpr sizes are inside
# __HIPCC__) and admission transaction to the host fixture's memory readings.
def section(text, first, after):
    start = text.index(first)
    return text[start:text.index(after, start)]


rows = read("src/moe_core/expert_rows_plan.hpp")
plan = read("src/moe_core/device_plan.hpp")
(out / "w4a4_plan.inc").write_text(
    '#include "moe_core/expert_rows_plan.hpp"\nnamespace strix::moe_core::device_plan {\n' +
    section(plan, "template<class P> struct PackedPlan {", "// Scratch is reserved") + "};\n}\n" +
    "namespace strix::moe_core::expert_rows {\n" +
    section(rows, "template <unsigned Experts, unsigned TopK>\nstruct Policy {", "struct View {") + "};\n" +
    section(rows, "template <unsigned Experts, unsigned TopK>\nusing Planner =", "// Slices") + "}\n")
(out / "w4a4_temp.inc").write_text(
    function("struct LayerTemps {") + ";\nnamespace strix::deepseek41 {\n" +
    function("std::uint32_t split_threshold(") + "\n" +
    function("ds41::w4a4_cache::RowStorage prefill_row_storage(") + "\n" +
    function("std::uint64_t DevicePrefill::whole_prompt_row_savings(") + "\n}\n")
(out / "w4a4_admission.inc").write_text(
    section(source, "    [[nodiscard]] bool distributed() const", "    // The MoE geometry") +
    section(source, "    [[nodiscard]] std::unique_ptr<ds41::PrefillMoe> make_moe_scratch(",
            # The load-time step build reads process options and env policy; the
            # fixture drives Routed::prebuild directly (ds41-w4a4-serve-load).
            "    // STRIX_DS41_W4A4_STEPS_AT_LOAD (default on)").replace("::strix::host_memory::read_meminfo()", "snapshot()"))
(out / "w4a4_vote.inc").write_text(
    section(source, "    const auto agreed = ds41::w4a4_cache::agree(", "    if (w4a4_pair && !m.snap_next.empty())") +
    function("if (d1_w4a4) {"))

methods = function("bool flash_attn_at(") + "\n"
if "std::uint32_t min_ratio() const" in source:
    methods += function("std::uint32_t min_ratio() const") + "\n"
if "void prepare_flash_mirrors(" in source:
    methods += function("void prepare_flash_mirrors(")
(out / "methods.inc").write_text(methods)
# DAYAUDIT 2: every run installs its own FAST dense / MoE precision before any dispatch
run_from = function("PrefillResult DevicePrefill::run_from(")
head = run_from[:run_from.index("const strix::session::EmbedSplice embeds")]
assert "PrefillPrecisionScope" in head and "m.options.fast_dense, m.options.fast_moe" in head, "run_from must install its own precision first"
(out / "execution_precision.inc").write_text(re.search(r"    const ds41::PrefillPrecisionScope[^;]+;", head)[0])
group = function("std::vector<PrefillResult> DevicePrefill::run_group(")
assert "common = run_from(tokens, 0U);" in group, "group dispatch must use the scoped run_from"
assert "prefill_plan::fingerprint(member_plans)" in group and "n, cls & 0xFFU, rows_fnv" in group, "exchange canonical plans, not local dense ordinals"
assert "static_cast<std::uint32_t>(dense_fingerprint >> 32)" in group, "exchange both fingerprint words"
classes = function("void rebuild_dense_classes()")
assert "if (options.chunk_rows != 0U && rows > options.chunk_rows) continue;" in classes, "unrepresented multi-chunk rows stay solo"
planner = function("prefill_plan::DensePlan dense_plan(")
(out / "planner_fast.inc").write_text("return " + re.search(r"u.fast = ([^;]+);", planner)[1] + ";")
# DAYAUDIT 5: export_state() after run_group (single sequence discarded: rows 0, last row "local") must refuse
(out / "export_state.inc").write_text(function("AttentionState DevicePrefill::export_state() const"))
exp_seq = function("static AttentionState export_sequence(")
assert exp_seq.index("last_local_row && local_rows == 0U") < exp_seq.index("local_rows - 1U"), "export_sequence must guard local_rows - 1"
grp_end = source[source.index("m.group_used = nseg;"):]
assert grp_end.index("m.solo_discarded = true;") < grp_end.index("} else {"), "run_group marks the single sequence discarded"
assert "m.solo_discarded = false;    // the single sequence is the imported one again" in function("void DevicePrefill::import_state("), "import restores it"
(out / "setter.inc").write_text(
    function("void DevicePrefill::set_precision_for_new_sequence(bool") + "\n" +
    function("void DevicePrefill::set_precision_for_new_sequence(const PrefillOptions&"))
start = source.index("                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {", source.index("recv_words = static_cast<const std::uint32_t*>(entries_exchange->finish(st))"))
end = source.index("                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {", start + 1)
unpack = source[start:end]
unpack = re.sub(r"final_entries_kernel<false><<<[^\n]+>>>\(fe\);", "unpack_entries(fe);", unpack)
if "<<<" in unpack:
    raise RuntimeError("unrecognized launch syntax")
# The common block must follow both receive paths and precede lane publication.
assert source.index("entries_exchange->finish(st)") < start
assert source.index("exchange_rows(m.pack_send.p, own_words") < start
assert end < source.index('hipEventRecord(m.chunk_ready, st)', end)
(out / "unpack.inc").write_text(unpack)

# Resume needs both the previous ring window and the entire compressed history.
# Exercise the launch arguments and ordering using the same fake mirror as the peer test.
start = source.index('check(hipGetLastError(), "ring restore");')
mirror = source.index("if (m.flash_attn_at(layer))", start)
end = source.index("}", source.index("}, st);", mirror) + 1)
assert end < source.index('hipEventRecord(m.chunk_ready, st)', end)
(out / "restore.inc").write_text(
    re.search(r"m.flash_run = [^;]+;", run_from)[0] + "\n" + function("if (d1_resume) {") + "\n" +
    source[mirror:end] + "\n" + function("if (m.flash_attn_at(layer) && r.ratio != 0U)"))

source = read("src/hip/weight/ggml_sources.hpp")
(out / "weight_supported.inc").write_text(function("template<class V> static bool supported("))
source = read("src/core/f16_dense_q8a8.hpp")
(out / "parts.inc").write_text(function("inline void enqueue_parts("))
(out / "dense_supported.inc").write_text(function("inline bool supported("))
source = read("src/hip_ds41_layer.hip")
(out / "dense_dispatch.inc").write_text(re.search(r"if \(!v.exact && fast_dense_on\(\) && enqueue_fast_dense\(v, stream\)\) return false;", source)[0])
helper = function("static strix::core::f16_dense_tall::q8a8::View fast_dense_view(")
(out / "dense.inc").write_text(helper + "\n" + function("static bool enqueue_fast_dense(") + "\n" +
                              function("bool q8_0_a8_fast_core_supported(") + "\n" +
                              function("bool enqueue_q8_0_a8_fast_core("))
(out / "dense_validation.inc").write_text(function("static bool valid_q8_0_a8_dense_prefill_view("))
(out / "dense_groups.inc").write_text(function("bool enqueue_q8_0_a8_fast_dense_groups("))
(out / "fast_dense_on.inc").write_text(function("static bool fast_dense_on()"))
source = read("src/hip_ds41_prefill.hip")
(out / "w4a4_moe.inc").write_text(function("PrefillMoe::PrefillMoe(") + "\n" +
                                  function("PrefillMoe::~PrefillMoe()") + "\n" +
                                  function("void PrefillMoe::reserve_joint()"))
(out / "fast_moe.inc").write_text(function("bool fast_moe() {"))

# Exercise the exact raw-slot addressing used by the bounded W4A4 launch loop.
source = read("src/hip_deepseek41_prefill_w4a4.inc")
(out / "w4a4_routed.inc").write_text(section(source, "namespace csr =", "// FAST / TURBO class") +
                                     function("inline std::optional<::strix::ds41::w4a4_cache::A8Override> extra_a8(") + "\n" +
                                     function("inline void decline_once(") + "\n" + function("class Routed {") + ";\n")
(out / "w4a4_slices.inc").write_text(function("for (std::size_t row = 0; row < rows; row += window_)"))

source = read("apps/deepseek41_serve_main.cpp")
(out / "cohort_continue.inc").write_text(function("struct PrefillOutcome {") + ";\n" +
                                         function("PrefillOutcome continue_slot(", ") {"))
source = source[source.index("struct CohortEngineOps {"):]
(out / "cohort_checkpoint.inc").write_text(function("struct Checkpoint {") + ";\n" +
                                           function("strix::session::RankState capture(") + "\n" +
                                           function("bool restore(std::uint32_t slot, const strix::session::RankState&"))
