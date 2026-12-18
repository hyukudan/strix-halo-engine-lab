"""Compile the actual engine predicates and dense workspace planner without HIP.

Only resident buffers and device item metadata are doubles. No route decision or
workspace calculation is reimplemented. ENGINE_SOURCE can select an older engine
to run the same regression cases against it.
"""
from pathlib import Path
import sys

root, out, engine_path = map(Path, sys.argv[1:])
engine = engine_path.read_text(encoding="utf-8")
prefill = (root / "src/minimax/moe/mmx_prefill.hip").read_text(encoding="utf-8")
header = (root / "src/minimax/moe/mmx_prefill.hpp").read_text(encoding="utf-8")


def between(text, start, end):
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


state_path = engine_path.with_name("engine_impl.hpp")
decode_path = engine_path.with_name("engine_decode.hip")
split = state_path.is_file() and '#include "engine_impl.hpp"' in engine
state = state_path.read_text(encoding="utf-8") if split else engine
decode = decode_path.read_text(encoding="utf-8") if split else engine
methods = between(state, "    static constexpr std::size_t kDenseQkvMinRows", "    bool stage_attn(")
ffn = between(decode, "else if (const mmoe::PrefillDenseJob gu[2]", "mmoe::enqueue_prefill_dense(gu,")
out.joinpath("dense_mlp.inc").write_text(ffn[5:ffn.rindex("{")] +
                                        "return true;\nreturn false;\n", encoding="utf-8")
has_startup = "void require_invariant_dense() const" in methods
if engine_path.resolve() == (root / "src/minimax/engine/engine.hip").resolve():
    # Check that tested methods are wired into startup and both actual projection sites.
    assert has_startup
    assert engine.index("alloc();") < engine.index("require_invariant_dense();") < engine.index("route_levers();")
    assert "; dense_qkv(n, qkv))" in decode and "; dense_o(n, o1))" in decode
out.joinpath("engine.inc").write_text(methods, encoding="utf-8")
out.joinpath("startup.inc").write_text(
    "e.require_invariant_dense();" if has_startup else
    'throw std::runtime_error("missing invariant startup validation");', encoding="utf-8")
parts = [
    between(header, "inline constexpr unsigned kMaxDenseJobs", "\n"),
    between(header, "inline constexpr int kDenseFixedSplits", "\n"),
    between(prefill, "unsigned prefill_dense_splits(", "\nnamespace {"),
    between(prefill, "constexpr std::size_t align256(", "\n"),
    between(prefill, "constexpr std::size_t kDenseItems", "// Pinned host staging"),
    between(prefill, "bool prefill_dense_supported(", "\nvoid enqueue_prefill_dense("),
    between(prefill, "struct PGroup {", "struct Tables {"),
    between(prefill, "struct Plan {", "// STRIX_MMX_PREFILL_TILE:"),
]
out.joinpath("planner.inc").write_text("\n".join(parts), encoding="utf-8")

# Compile the actual effective-config startup branches with the host resolver.
# Native CTest runs the same checks through both full executables.
rank = (root / "apps/minimax_rank_main.cpp").read_text(encoding="utf-8")
out.joinpath("rank.inc").write_text(
    between(rank, "    (void)strix::minimax::defaults::apply_implicit_profile(\"rank\"", "    if (argc < 5)"), encoding="utf-8")
serve = (root / "src/minimax/serve/session_service.cpp").read_text(encoding="utf-8")
out.joinpath("serve.inc").write_text(
    between(serve, "    ServePreparation p;", "    if (argc == 1"), encoding="utf-8")
