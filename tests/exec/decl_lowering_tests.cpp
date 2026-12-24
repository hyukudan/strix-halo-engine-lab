// The executable TOML specs (models/spec/*.toml) lower completely onto the HIP catalogue: every declared stage of
// hy4-flash and inkling2-mini resolves to a gfx1151 row bound to an existing shared launcher, a fused call or an
// executor command; the inkling2 spec keeps the stage graph of its host parity fixture; the models name their spec.
#include "exec/executor_hip.hpp"
#include "exec/hip_binders_inkling2.hpp"
#include "exec/hip_stage_binders.hpp"
#include "strix/exec/compiler.hpp"
#include "strix/graph/launch_plan.hpp"
#include "strix/exec/lowering.hpp"
#include "strix/model_description.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ex = strix::exec;
namespace gr = strix::graph;
namespace md = strix::model_description;
namespace fs = std::filesystem;

void check(bool ok, std::string_view what) {
    if (!ok) throw std::runtime_error(std::string(what));
}

gr::ModelDecl load(const fs::path& root, const fs::path& file) {
    return gr::inspect_model_decl(md::load(file.string(), md::TableSyntax::root_array_tables),
                                  gr::ModelDeclOptions{root / "data/graph/templates"});
}

std::size_t lowered(const fs::path& root, std::string_view name, std::size_t min_rows) {
    const auto decl = load(root, root / "models/spec" / (std::string(name) + ".toml"));
    const auto lowering = ex::lower(decl, ex::Backend::hip, strix::device::ArchMask::gfx1151);
    for (const auto& miss : lowering.missing) std::cerr << "  missing " << miss << '\n';
    check(lowering.complete(), std::string(name) + ": every stage must resolve to a HIP catalogue row");
    std::size_t entries = 0, fused = 0, native = 0;
    for (const auto& s : lowering.stages) {
        if (s.kind == ex::LowerKind::fused) { ++fused; continue; }
        if (s.kind == ex::LowerKind::native) { ++native; continue; }
        ++entries;
        check(s.entry && (s.entry->arch & strix::device::ArchMask::gfx1151) != strix::device::ArchMask::none,
              s.stage + ": row is not a gfx1151 row");
        check(s.entry->exact == strix::lever::Exactness::bitwise, s.stage + ": EXACT spec bound a bit-changing row");
        check(fs::exists(root / std::string(s.entry->launcher->source)), s.stage + ": launcher source missing");
    }
    check(entries >= min_rows, std::string(name) + ": too few bound rows");
    // A binder per resolved launcher makes the spec compilable; none leaves every non-fused stage unbound.
    std::vector<ex::HipStageBinder> binders;
    const auto noop = [](const ex::LaunchBindingRequest&, const ex::LoweredStage&) { return ex::KernelBinding{}; };
    for (const auto& s : lowering.stages) {
        if (s.kind == ex::LowerKind::entry) binders.push_back({s.entry->launcher->symbol, s.entry->launcher->mode, noop});
        if (s.kind == ex::LowerKind::native)
            binders.push_back({"native", s.op == gr::Op::copy ? "copy" : s.op == gr::Op::clear ? "clear" : "upload", noop});
    }
    check(ex::unbound_stages(lowering, {}).size() == entries + native, "unbound count without binders");
    check(ex::unbound_stages(lowering, binders).empty(), "every lowered stage has a binder");
    (void)ex::hip_stage_resolver(lowering, binders);
    // The production binder sets (hip_binders_hy4.hip, hip_binders_inkling2.cpp) serve every lowered stage, and only those.
    {
        const auto table = name == "hy4-flash" ? ex::hy4_binder_launchers() : ex::inkling2_binder_launchers();
        const auto unbound = ex::unbound_stages(lowering, ex::name_only_binders(table));
        for (const auto& u : unbound) std::cerr << "  unbound " << u << '\n';
        check(unbound.empty(), std::string(name) + ": every lowered stage has a production binder");
        for (const auto& n : table) {
            const bool used = std::ranges::any_of(lowering.stages, [&](const ex::LoweredStage& s) {
                if (s.kind == ex::LowerKind::native)
                    return n.symbol == "native" && n.mode == (s.op == gr::Op::copy ? "copy" : s.op == gr::Op::clear ? "clear" : "upload");
                return s.entry && s.entry->launcher->symbol == n.symbol && s.entry->launcher->mode == n.mode;
            });
            check(used, std::string(name) + ": binder table row " + std::string(n.symbol) + "/" + std::string(n.mode) + " serves no stage");
        }
    }
    if (::strix::levers::raw("TOMLEXEC_ROWS"))
        for (const auto& s : lowering.stages)
            if (s.kind == ex::LowerKind::entry)
                std::cout << "ROW " << name << " " << s.stage << " " << s.entry->launcher->symbol << " " << s.entry->launcher->mode << '\n';
    std::cout << "TOMLEXEC " << name << ": " << lowering.stages.size() << " stage keys -> " << entries
              << " HIP rows, " << fused << " fused, " << native << " executor commands\n";
    return entries;
}

// Records the production calls the inkling2 spec program issues (Inkling2StepCalls), in program order.
struct Recorder final : ex::Inkling2StepCalls {
    std::vector<std::string> log;
    void note(std::string_view what, ex::Inkling2Visit v) {
        log.push_back(std::string(what) + (v.layer >= 0 ? " " + std::to_string(v.layer) + "." + std::to_string(v.pass) : ""));
    }
    void embed(const ex::HipStepHost&) override { note("embed", {}); }
    void copy(ex::Inkling2Copy what, ex::Inkling2Visit v) override {
        constexpr std::string_view names[] = {"save_core_entry", "restore_core_entry", "capture_boundary", "save_block"};
        note(names[static_cast<unsigned>(what)], v);
    }
    void attention_input(ex::Inkling2Visit v) override { note("attention_input", v); }
    void attention(ex::Inkling2Visit v) override { note("attention", v); }
    void moe(ex::Inkling2Visit v) override { note("moe", v); }
    void capture_bank(ex::Inkling2Visit v) override { note("capture_bank", v); }
    void final_norm() override { note("final_norm", {}); }
    void head(const ex::HipStepHost&) override { note("head", {}); }
    void pick(ex::HipStepOut* out) override { note("pick", {}); out->id = 7U; }
};

// The inkling2 plan binds with the production binders into one launch per production call, and running the launches
// issues the calls of the resident forward's walk in its order (run / run_layer over the 48 scheduled visits).
void inkling2_program(const fs::path& root) {
    const auto decl = load(root, root / "models/spec/inkling2-mini.toml");
    const auto lowering = ex::lower(decl, ex::Backend::hip, strix::device::ArchMask::gfx1151);
    Recorder calls;
    ex::HipStepHost step;
    ex::HipStepOut out{};
    ex::HipBindContext ctx;
    ctx.step = &step;
    ctx.step_output = &out;
    const ex::Inkling2BindState state{&calls};
    const auto& g = decl.graphs().front().stages;
    const auto plan = gr::launch_plan(g, 0U, 1U, gr::FusionPolicy{});
    // The stage graph walks the declared schedule (48 visits, per-visit traits): the looped declaration compiles.
    check(g.visits.size() == decl.schedule.size() && g.visits.size() == 48U, "inkling2: one stage-graph visit per scheduled visit");
    for (std::size_t i = 0; i < g.visits.size(); ++i)
        check(g.visits[i].layer == decl.schedule[i].physical_layer && g.visits[i].pass == decl.schedule[i].pass,
              "inkling2: stage-graph visits follow the schedule");
    {
        ex::Compiler compiler(g, [](const ex::ProgramKey&, const gr::Instance&) { return ex::BufferLayout{ex::BufferStorage::arena, 16U, 0U}; },
                              ex::hip_stage_resolver(lowering, ex::inkling2_stage_binders(ctx, state)));
        const auto program = compiler.compile(ex::ProgramKey{}, plan);
        check(program.launches.size() == plan.launches.size(), "inkling2: the looped program compiles every launch");
    }
    // Bind every planned launch through the production resolver and run it (the arena plays no part: the walk owns
    // the images).
    const auto resolve = ex::hip_stage_resolver(lowering, ex::inkling2_stage_binders(ctx, state));
    const ex::ProgramKey key{};
    std::size_t launches = 0;
    for (std::uint32_t i = 0; i < plan.launches.size(); ++i) {
        ex::BoundLaunch bound;
        bound.kernels = plan.launches[i].kernels;
        for (const auto stage : plan.launches[i].stages)
            bound.stages.push_back({stage, {ex::no_buffer, ex::no_buffer, ex::no_buffer, ex::no_buffer}, ex::no_buffer});
        const auto k = resolve({key, plan, i, bound, {}});
        check(k.fn != nullptr && k.predicted.launches == bound.kernels, "inkling2: every launch is a bound production call");
        k.fn(k.args, ex::Grid{}, nullptr);
        ++launches;
    }
    std::vector<std::string> expected{"embed"};
    std::size_t attention_calls = 0;
    for (const auto& visit : decl.schedule) {
        const auto l = visit.physical_layer, p = visit.pass;
        const auto at = [&](std::string_view what) {
            expected.push_back(std::string(what) + " " + std::to_string(l) + "." + std::to_string(p));
        };
        if (l == 6 && p == 0) at("save_core_entry");
        if (l == 6 && p > 0) at("restore_core_entry");
        if (l == 12 && p < 2) at("capture_boundary");
        at("attention_input");
        at("attention");
        ++attention_calls;
        if (l % 6 == 0) at("save_block");
        at("moe");
        if (l == 17 && p < 2) at("capture_bank");
    }
    check(attention_calls == 48U, "inkling2: 48 attention visits");
    for (const std::string_view tail : {"final_norm", "head", "pick"}) expected.emplace_back(tail);
    if (calls.log != expected) {
        for (std::size_t i = 0; i < std::max(calls.log.size(), expected.size()); ++i)
            std::cerr << "  " << (i < calls.log.size() ? calls.log[i] : "-") << " | " << (i < expected.size() ? expected[i] : "-") << '\n';
        check(false, "inkling2: the spec program issues the production calls in the walk's order");
    }
    check(out.id == 7U, "inkling2: the pick writes the executor output");
    std::cout << "TOMLEXEC inkling2 program: " << launches << " launches = production calls\n";
}

// The spec adds entries, fused calls and the greedy pick; the graph itself is the parity fixture's.
void same_graph(const fs::path& root) {
    const auto fixture = load(root, root / "tests/data/model_decl/inkling2-mini.toml");
    const auto spec = load(root, root / "models/spec/inkling2-mini.toml");
    const auto tables = [](const gr::StageGraph& g) { return std::array{g.before, g.layer, g.after}; };
    const auto a = tables(fixture.stages), b = tables(spec.stages);
    for (std::size_t t = 0; t < a.size(); ++t) {
        check(b[t].size() == a[t].size() + (t == 2 ? 1U : 0U), "inkling2 spec table size drifted from the fixture");
        for (std::size_t i = 0; i < a[t].size(); ++i) {
            const auto &x = a[t][i], &y = b[t][i];
            bool same = x.id == y.id && x.op == y.op && x.form == y.form && x.out == y.out &&
                        x.operand.tensor == y.operand.tensor && x.operand.rows == y.operand.rows &&
                        x.operand.cols == y.operand.cols && x.when_all == y.when_all && x.when_none == y.when_none;
            for (std::size_t p = 0; p < std::size(x.in); ++p) same = same && x.in[p] == y.in[p];
            check(same, "inkling2 spec stage drifted from the fixture: " + std::string(x.id));
        }
    }
    check(b[2].back().op == gr::Op::argmax, "inkling2 spec ends with the greedy pick");
    check(fixture.stages.layers == spec.stages.layers, "inkling2 spec layer traits drifted from the fixture");
}

// save_block states the production block hand-over (run_layer, block_start): x goes to the block bank, conv_attn alone
// becomes the residual (the attention call convolves into it; no add). Malformed `moves` are refused.
void save_block_moves(const fs::path& root) {
    const auto decl = load(root, root / "models/spec/inkling2-mini.toml");
    const auto& rows = decl.graphs().front().rows;
    const auto row = std::ranges::find_if(rows, [](const gr::StageFields& r) { return r.id == "save_block"; });
    check(row != rows.end(), "inkling2: save_block declared");
    const auto* moves = row->fields.find("moves") != row->fields.end() ?
        std::get_if<md::Value::Table>(&row->fields.at("moves").data) : nullptr;
    const auto target = [&](const char* from) -> std::string {
        if (!moves || !moves->contains(from)) return {};
        const auto* text = std::get_if<std::string>(&moves->at(from).data);
        return text ? *text : std::string{};
    };
    check(moves && moves->size() == 2U && target("x") == "residual_bank" && target("conv_attn") == "residual",
          "inkling2: save_block moves x -> residual_bank, conv_attn -> residual");
    std::ifstream file(root / "models/spec/inkling2-mini.toml", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    constexpr std::string_view good = R"(moves = { x = "residual_bank", conv_attn = "residual" })";
    check(text.find(good) != std::string::npos, "inkling2: save_block moves text");
    const auto refused = [&](std::string_view replacement) {
        auto copy = text;
        copy.replace(copy.find(good), good.size(), replacement);
        try {
            (void)gr::inspect_model_decl(md::parse(copy, md::TableSyntax::root_array_tables),
                                         gr::ModelDeclOptions{root / "data/graph/templates"});
        } catch (const std::exception&) { return true; }
        return false;
    };
    check(refused(R"(moves = { x = "residual_bank" })"), "moves must name every input");
    check(refused(R"(moves = { x = "residual_bank", y = "residual" })"), "moves must name declared inputs");
    check(refused(R"(moves = { x = "residual_bank", conv_attn = "residual_bank" })"), "one move must write out");
    check(refused(R"(moves = { x = "residual", conv_attn = "residual" })"), "only one move into out");
    check(!refused(good), "the declared moves load");
    std::cout << "TOMLEXEC inkling2 save_block: x -> residual_bank, conv_attn -> residual\n";
}

void cost_based_selection() {
    using strix::device::ArchMask;
    using strix::lever::Exactness;
    const auto& cuda = ex::Catalog::builtin(ex::Backend::cuda);
    ex::KernelKey key{};
    // Builtin CUDA rows.multi/plain.bf16 has both f32_fma and bf16_mma bitwise entries.
    // Cost comparison must select the faster bf16_mma entry instead of blindly picking f32_fma.
    const auto* picked = ex::select_kernel(cuda, ArchMask::sm120, gr::Op::linear, "rows.multi", {"plain.bf16", 1U},
                                           ex::RowsClass::r2_8, key);
    check(picked && key.act == ex::OperandClass::bf16_mma && picked->launcher->mode == "mma3",
          "select_kernel must pick faster bf16_mma over f32_fma when both are bitwise-exact");

    // Exactness preservation: a faster bit_changing entry must NOT displace a bitwise entry unless opted in.
    static constexpr ex::LauncherRef slow_ref{"test::slow_f32", "src/exec/lowering.cpp", "f32", 32U};
    static constexpr ex::LauncherRef fast_ref{"test::fast_fp8", "src/exec/lowering.cpp", "fp8", 32U};
    const auto slow_cost = [](const ex::LaunchSite& s, const strix::device::Profile&) -> ex::EntryCost {
        return {10.0, s.weight_bytes, s.state_bytes, s.macs, 1U};
    };
    const auto fast_cost = [](const ex::LaunchSite& s, const strix::device::Profile&) -> ex::EntryCost {
        return {2.0, s.weight_bytes, s.state_bytes, s.macs, 1U};
    };
    const auto no_ws = [](const ex::LaunchSite&, ex::WorkspaceNeed& n) { n = {}; };
    const auto no_bind = [](const ex::LaunchSite&, ex::EntryBinder&) { return ex::EntryLaunch{}; };
    const std::array entries{
        ex::KernelEntry{.key = {gr::Op::linear, "cost.test", {"plain.bf16", 1U}, ex::OperandClass::f32_fma,
                                ex::RowsClass::r9_32},
                        .arch = ArchMask::sm120,
                        .identity = "test-slow-exact",
                        .exact = Exactness::bitwise,
                        .cost = slow_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &slow_ref},
        ex::KernelEntry{.key = {gr::Op::linear, "cost.test", {"plain.bf16", 1U}, ex::OperandClass::fp8_mma,
                                ex::RowsClass::r9_32},
                        .arch = ArchMask::sm120,
                        .identity = "test-fast-approx",
                        .exact = Exactness::bit_changing,
                        .cost = fast_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &fast_ref},
    };
    ex::Catalog custom;
    custom.add(entries);
    const auto* exact_pick = ex::select_kernel(custom, ArchMask::sm120, gr::Op::linear, "cost.test", {"plain.bf16", 1U},
                                               ex::RowsClass::r9_32, key);
    check(exact_pick && exact_pick->identity == "test-slow-exact" && key.act == ex::OperandClass::f32_fma,
          "default lowering must preserve bitwise exactness over faster bit_changing kernel");
    ex::LowerOptions fast_opts{};
    fast_opts.allow_bit_changing = true;
    const auto* fast_pick = ex::select_kernel(custom, ArchMask::sm120, gr::Op::linear, "cost.test", {"plain.bf16", 1U},
                                              ex::RowsClass::r9_32, key, {}, fast_opts);
    check(fast_pick && fast_pick->identity == "test-fast-approx" && key.act == ex::OperandClass::fp8_mma,
          "allow_bit_changing must pick lower-cost kernel");

    // Builtin CUDA r1.bf16_image.group has both f32_fma and bf16_mma registered as unpriced_single_launch.
    // Calibrated roofline fallback must select bf16_mma instead of silently falling back to f32_fma.
    const auto* group_pick = ex::select_kernel(cuda, ArchMask::sm120, gr::Op::linear, "r1.bf16_image.group",
                                               {"plain.bf16", 1U}, ex::RowsClass::r1, key);
    check(group_pick && key.act == ex::OperandClass::bf16_mma && group_pick->launcher->mode == "mma3",
          "select_kernel must pick bf16_mma over f32_fma even when both are unpriced_single_launch");

    // Memory-bound tie-break: when both f32_fma and bf16_mma hit the exact same weight_bytes roof,
    // select_kernel must still prefer higher-throughput bf16_mma.
    ex::LaunchSite mem_bound{};
    mem_bound.rows = 1U;
    mem_bound.weight_bytes = 32ULL * 1024ULL * 1024ULL;
    mem_bound.macs = 4096ULL * 4096ULL;
    const auto* mem_pick = ex::select_kernel(cuda, ArchMask::sm120, gr::Op::linear, "rows.multi", {"plain.bf16", 1U},
                                             ex::RowsClass::r1, key, mem_bound);
    check(mem_pick && key.act == ex::OperandClass::bf16_mma,
          "memory-bound tie must prefer higher-throughput bf16_mma over f32_fma");

    // RDNA 3.5 a4_imma (118.8 TOPS) beats a8_imma (59.4 TOPS), and capturable beats non-capturable on a cost tie.
    static constexpr ex::LauncherRef imma8_ref{"test::a8_imma", "src/exec/lowering.cpp", "a8", 32U};
    static constexpr ex::LauncherRef imma4_ref{"test::a4_imma", "src/exec/lowering.cpp", "a4", 32U};
    const auto unpriced_cost = [](const ex::LaunchSite& s, const strix::device::Profile&) -> ex::EntryCost {
        return {std::numeric_limits<double>::infinity(), s.weight_bytes, s.state_bytes, s.macs, 1U};
    };
    const std::array rdna_entries{
        ex::KernelEntry{.key = {gr::Op::linear, "wmma.test", {"gguf.iu4_g64.strix", 1U}, ex::OperandClass::a8_imma,
                                ex::RowsClass::r9_32},
                        .arch = ArchMask::gfx1151,
                        .identity = "test-rdna-a8",
                        .exact = Exactness::bitwise,
                        .cost = unpriced_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &imma8_ref},
        ex::KernelEntry{.key = {gr::Op::linear, "wmma.test", {"gguf.iu4_g64.strix", 1U}, ex::OperandClass::a4_imma,
                                ex::RowsClass::r9_32},
                        .arch = ArchMask::gfx1151,
                        .identity = "test-rdna-a4",
                        .exact = Exactness::bitwise,
                        .cost = unpriced_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &imma4_ref},
    };
    ex::Catalog rdna_cat;
    rdna_cat.add(rdna_entries);
    const auto* rdna_pick = ex::select_kernel(rdna_cat, ArchMask::gfx1151, gr::Op::linear, "wmma.test",
                                              {"gguf.iu4_g64.strix", 1U}, ex::RowsClass::r9_32, key);
    check(rdna_pick && key.act == ex::OperandClass::a4_imma && rdna_pick->identity == "test-rdna-a4",
          "gfx1151 select_kernel must prefer a4_imma (118.8 TOPS) over a8_imma (59.4 TOPS)");

    // i8_dp4a beats f32_fma when roofline fallback prices DP4A at 4x fp32.
    static constexpr ex::LauncherRef dp4a_ref{"test::dp4a", "src/exec/lowering.cpp", "dp4a", 32U};
    const std::array dp4a_entries{
        ex::KernelEntry{.key = {gr::Op::linear, "dp4a.test", {"gguf.q8_0", 1U}, ex::OperandClass::f32_fma,
                                ex::RowsClass::r2_8},
                        .arch = ArchMask::sm120,
                        .identity = "test-f32",
                        .exact = Exactness::bitwise,
                        .cost = unpriced_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &slow_ref},
        ex::KernelEntry{.key = {gr::Op::linear, "dp4a.test", {"gguf.q8_0", 1U}, ex::OperandClass::i8_dp4a,
                                ex::RowsClass::r2_8},
                        .arch = ArchMask::sm120,
                        .identity = "test-dp4a",
                        .exact = Exactness::bitwise,
                        .cost = unpriced_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &dp4a_ref},
    };
    ex::Catalog dp4a_cat;
    dp4a_cat.add(dp4a_entries);
    const auto* dp4a_pick = ex::select_kernel(dp4a_cat, ArchMask::sm120, gr::Op::linear, "dp4a.test",
                                              {"gguf.q8_0", 1U}, ex::RowsClass::r2_8, key);
    check(dp4a_pick && key.act == ex::OperandClass::i8_dp4a && dp4a_pick->identity == "test-dp4a",
          "select_kernel must prefer i8_dp4a (4x fp32) over f32_fma");

    // Capturable kernel wins over non-capturable kernel when cost and peak tie.
    const auto flat_cost = [](const ex::LaunchSite& s, const strix::device::Profile&) -> ex::EntryCost {
        return {5.0, s.weight_bytes, s.state_bytes, s.macs, 1U};
    };
    const std::array cap_entries{
        ex::KernelEntry{.key = {gr::Op::linear, "cap.test", {"plain.bf16", 1U}, ex::OperandClass::f16_mma,
                                ex::RowsClass::r1},
                        .arch = ArchMask::sm120,
                        .identity = "test-noncap",
                        .exact = Exactness::bitwise,
                        .cost = flat_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &slow_ref,
                        .capturable = false},
        ex::KernelEntry{.key = {gr::Op::linear, "cap.test", {"plain.bf16", 1U}, ex::OperandClass::bf16_mma,
                                ex::RowsClass::r1},
                        .arch = ArchMask::sm120,
                        .identity = "test-cap",
                        .exact = Exactness::bitwise,
                        .cost = flat_cost,
                        .workspace = no_ws,
                        .bind = no_bind,
                        .launcher = &fast_ref,
                        .capturable = true},
    };
    ex::Catalog cap_cat;
    cap_cat.add(cap_entries);
    const auto* cap_pick = ex::select_kernel(cap_cat, ArchMask::sm120, gr::Op::linear, "cap.test", {"plain.bf16", 1U},
                                             ex::RowsClass::r1, key);
    check(cap_pick && cap_pick->capturable && cap_pick->identity == "test-cap",
          "capturable kernel must beat non-capturable kernel on equal cost and peak");

    // Rollback option (price_unpriced_fallback=false, price_dp4a_from_fp32=false) restores legacy +inf tie order.
    ex::LowerOptions rollback_opts{};
    ex::CostCalibration rollback_cal{};
    rollback_cal.price_unpriced_fallback = false;
    rollback_cal.price_dp4a_from_fp32 = false;
    rollback_opts.calibration = rollback_cal;
    const auto* rollback_dp4a = ex::select_kernel(dp4a_cat, ArchMask::sm120, gr::Op::linear, "dp4a.test",
                                                  {"gguf.q8_0", 1U}, ex::RowsClass::r2_8, key, {}, rollback_opts);
    check(rollback_dp4a && key.act == ex::OperandClass::f32_fma,
          "rollback calibration must fall back to f32_fma when DP4A pricing is disabled");

    // Verify STRIX_EXEC_COST_ROOFLINE=0 env rollback disables default unpriced/DP4A fallback.
    {
        const char* prev = strix::envcfg::lookup_unrecorded("STRIX_EXEC_COST_ROOFLINE");
        const bool had_prev = prev != nullptr;
        const std::string saved = had_prev ? prev : std::string{};
#if defined(_WIN32)
        (void)_putenv_s("STRIX_EXEC_COST_ROOFLINE", "0");
#else
        (void)setenv("STRIX_EXEC_COST_ROOFLINE", "0", 1);
#endif
        const auto env_cal = ex::default_cost_calibration();
        const auto* env_pick = ex::select_kernel(dp4a_cat, ArchMask::sm120, gr::Op::linear, "dp4a.test",
                                                 {"gguf.q8_0", 1U}, ex::RowsClass::r2_8, key);
#if defined(_WIN32)
        (void)_putenv_s("STRIX_EXEC_COST_ROOFLINE", had_prev ? saved.c_str() : "");
#else
        if (had_prev) (void)setenv("STRIX_EXEC_COST_ROOFLINE", saved.c_str(), 1);
        else (void)unsetenv("STRIX_EXEC_COST_ROOFLINE");
#endif
        check(!env_cal.price_unpriced_fallback && !env_cal.price_dp4a_from_fp32,
              "STRIX_EXEC_COST_ROOFLINE=0 must disable default roofline fallback");
        check(env_pick && key.act == ex::OperandClass::f32_fma,
              "STRIX_EXEC_COST_ROOFLINE=0 must restore legacy f32_fma selection on unpriced dp4a");
    }
}

void models_name_their_spec(const fs::path& root) {
    for (const std::string_view name : {"hy4-flash", "inkling2-mini"}) {
        const auto desc = md::load((root / "models" / (std::string(name) + ".toml")).string());
        const auto* spec = desc.find("exec.spec");
        const auto* text = spec ? std::get_if<std::string>(&spec->data) : nullptr;
        check(text && *text == "spec/" + std::string(name) + ".toml" && fs::exists(root / "models" / *text),
              std::string(name) + ": [exec] spec must name models/spec/<model>.toml");
    }
}

} // namespace

int main(int argc, char** argv) try {
    check(argc == 2, "expected the source root");
    const fs::path root(argv[1]);
    (void)lowered(root, "hy4-flash", 30);
    (void)lowered(root, "inkling2-mini", 7);
    inkling2_program(root);
    same_graph(root);
    save_block_moves(root);
    models_name_their_spec(root);
    cost_based_selection();
    std::cout << "TOMLEXEC PASS hy4 + inkling2 specs lower onto the HIP catalogue\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "TOMLEXEC FAIL " << error.what() << '\n';
    return 1;
}
