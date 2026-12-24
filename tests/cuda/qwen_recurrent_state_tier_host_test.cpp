// Host-only regression for P1-2: tier-aware recurrent state policy wiring in CUDA Qwen
// (strix/cuda/qwen_options.hpp, strix/cuda/qwen_prefill.hpp, qwen_prefix_identity.cpp).
#include "strix/cuda/qwen_options.hpp"
#include "strix/cuda/qwen_prefix_identity.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace qo = strix::cuda::qwen_options;
namespace px = strix::cuda::qwen_prefix;
namespace qp = strix::cuda::qwen_prefill;
namespace fs = std::filesystem;
using Args = std::vector<std::string>;
using Env = std::map<std::string, std::string>;

namespace {
int failures = 0;
void check(bool ok, const std::string& why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", why.c_str());
        ++failures;
    }
}

qo::Request parse(const Args& args, const Env& env) {
    std::vector<std::string> storage{"app"};
    for (const auto& a : args) storage.push_back(a);
    std::vector<char*> argv;
    for (auto& s : storage) argv.push_back(s.data());
    qo::Request r;
    r.inputs.env = [&env](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    const int argc = static_cast<int>(argv.size());
    for (int i = 1; i < argc; ++i)
        if (!qo::take(argc, argv.data(), i, r))
            throw std::invalid_argument("unknown " + storage[static_cast<std::size_t>(i)]);
    return r;
}

const Args kPaths{"--model", "m.gguf", "--tables", "t", "--rope-table", "r.bin"};
Args with_paths(Args a) {
    a.insert(a.end(), kPaths.begin(), kPaths.end());
    return a;
}
qo::Resolved one(const Args& a, qo::Entry e, const Env& env = {}) {
    return qo::resolve(parse(with_paths(a), env), e);
}
bool refuses(const Args& a, const Env& env = {}, qo::Entry e = qo::Entry::serve) {
    try { (void)one(a, e, env); } catch (const std::invalid_argument&) { return true; }
    return false;
}
}  // namespace

int main() {
    try {
        // Resident entries (serve, and CLI with export_state=false) promote FAST -> bf16+row and TURBO -> bf16+window.
        for (const auto entry : {qo::Entry::serve, qo::Entry::cli}) {
            const auto resolve_resident = [&](const Args& a, const Env& env = {}) {
                auto req = parse(with_paths(a), env);
                if (entry == qo::Entry::cli) req.engine.export_state = false;
                return qo::resolve(req, entry);
            };
            const auto exact_r = resolve_resident({"--profile", "exact"});
            const auto quality_r = resolve_resident({"--profile", "quality"});
            const auto fast_r = resolve_resident({"--profile", "fast"});
            const auto turbo_r = resolve_resident({"--profile", "turbo"});
            check(exact_r.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      exact_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row &&
                      exact_r.config.recurrent_state_resolved,
                  "resident EXACT stays f32 + row");
            check(quality_r.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      quality_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row,
                  "resident quality stays f32 + row");
            check(fast_r.config.recurrent_state == strix::RecurrentStateType::bf16 &&
                      fast_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row,
                  "resident FAST promotes recurrent state to bf16 + row");
            check(turbo_r.config.recurrent_state == strix::RecurrentStateType::bf16 &&
                      turbo_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::window,
                  "resident TURBO promotes recurrent state to bf16 + window");
        }

        // Export routes (prefill_service and default export_state=true CLI) decline automatic profile promotion to bf16
        // so startup does not crash against the f32-only v1 handoff contract, while still failing closed on explicit env.
        const auto has_diff = [](const qo::Resolved& r, const char* name, const char* value) {
            for (const auto& d : r.differences)
                if (d.name == name && d.value == value && !d.reason.empty()) return true;
            return false;
        };
        for (const auto entry : {qo::Entry::prefill_service, qo::Entry::cli}) {
            const auto exact_r = one({"--profile", "exact"}, entry);
            const auto quality_r = one({"--profile", "quality"}, entry);
            const auto fast_r = one({"--profile", "fast"}, entry);
            const auto turbo_r = one({"--profile", "turbo"}, entry);
            check(exact_r.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      exact_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row &&
                      exact_r.differences.empty(),
                  "export EXACT stays f32 + row with no differences");
            check(quality_r.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      quality_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row &&
                      quality_r.differences.empty(),
                  "export quality stays f32 + row with no differences");
            check(fast_r.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      fast_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row &&
                      has_diff(fast_r, "recurrent_state", "f32"),
                  "export FAST declines automatic bf16 promotion and records serve_differences");
            check(turbo_r.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      turbo_r.config.recurrent_state_cadence == strix::RecurrentStateCadence::row &&
                      has_diff(turbo_r, "recurrent_state", "f32") &&
                      has_diff(turbo_r, "recurrent_state_cadence", "row"),
                  "export TURBO declines automatic bf16+window promotion and records serve_differences");
            const auto fast_f32_exp = one({"--profile", "fast"}, entry, Env{{"STRIX_RECURRENT_STATE", "f32"}});
            check(fast_f32_exp.config.recurrent_state == strix::RecurrentStateType::f32 &&
                      fast_f32_exp.differences.empty(),
                  "export FAST explicit f32 rollback succeeds with no declined-promotion difference");
            check(refuses({"--profile", "fast"}, Env{{"STRIX_RECURRENT_STATE", "bf16"}}, entry),
                  "export FAST fails closed on explicit STRIX_RECURRENT_STATE=bf16");
            check(refuses({"--profile", "turbo"}, Env{{"STRIX_RECURRENT_STATE", "bf16"}}, entry),
                  "export TURBO fails closed on explicit STRIX_RECURRENT_STATE=bf16");
            check(refuses({"--profile", "turbo"}, Env{{"STRIX_RECURRENT_STATE", "f16"}}, entry),
                  "export TURBO fails closed on explicit STRIX_RECURRENT_STATE=f16");
        }

        const auto exact_r = one({"--profile", "exact"}, qo::Entry::serve);
        const auto fast_r = one({"--profile", "fast"}, qo::Entry::serve);
        const auto turbo_r = one({"--profile", "turbo"}, qo::Entry::serve);
        const auto fast_f32 = one({"--profile", "fast"}, qo::Entry::serve, Env{{"STRIX_RECURRENT_STATE", "f32"}});
        const auto turbo_f32 = one({"--profile", "turbo"}, qo::Entry::serve, Env{{"STRIX_RECURRENT_STATE", "f32"}});
        const auto turbo_row = one({"--profile", "turbo"}, qo::Entry::serve, Env{{"STRIX_RECURRENT_STATE_ACCUM", "row"}});
        const auto turbo_f16 = one({"--profile", "turbo"}, qo::Entry::serve, Env{{"STRIX_RECURRENT_STATE", "f16"}});
        const auto fast_base = one({"--profile", "fast"}, qo::Entry::serve, Env{{"STRIX_BASELINE", "1"}});
        const auto turbo_base = one({"--profile", "turbo"}, qo::Entry::serve, Env{{"STRIX_BASELINE", "1"}});

        check(fast_f32.config.recurrent_state == strix::RecurrentStateType::f32 &&
                  fast_f32.config.recurrent_state_cadence == strix::RecurrentStateCadence::row,
              "FAST rollback via STRIX_RECURRENT_STATE=f32");
        check(turbo_f32.config.recurrent_state == strix::RecurrentStateType::f32 &&
                  turbo_f32.config.recurrent_state_cadence == strix::RecurrentStateCadence::row,
              "TURBO rollback via STRIX_RECURRENT_STATE=f32");
        check(turbo_row.config.recurrent_state == strix::RecurrentStateType::bf16 &&
                  turbo_row.config.recurrent_state_cadence == strix::RecurrentStateCadence::row,
              "TURBO explicit row cadence override");
        check(turbo_f16.config.recurrent_state == strix::RecurrentStateType::f16 &&
                  turbo_f16.config.recurrent_state_cadence == strix::RecurrentStateCadence::window,
              "TURBO explicit f16 inherits window cadence");
        check(fast_base.config.recurrent_state == strix::RecurrentStateType::f32 &&
                  fast_base.config.recurrent_state_cadence == strix::RecurrentStateCadence::row &&
                  turbo_base.config.recurrent_state == strix::RecurrentStateType::f32 &&
                  turbo_base.config.recurrent_state_cadence == strix::RecurrentStateCadence::row,
              "STRIX_BASELINE=1 keeps f32 + row in FAST and TURBO");

        check(refuses({"--profile", "exact"}, Env{{"STRIX_RECURRENT_STATE", "bf16"}}),
              "EXACT refuses STRIX_RECURRENT_STATE=bf16");
        check(refuses({"--profile", "quality"}, Env{{"STRIX_RECURRENT_STATE", "bf16"}}),
              "quality refuses STRIX_RECURRENT_STATE=bf16");
        check(refuses({"--profile", "fast"}, Env{{"STRIX_RECURRENT_STATE_ACCUM", "window"}}),
              "FAST refuses STRIX_RECURRENT_STATE_ACCUM=window");
        check(refuses({"--profile", "turbo"}, Env{{"STRIX_RECURRENT_STATE", "fp16"}}),
              "invalid STRIX_RECURRENT_STATE throws");
        check(refuses({"--profile", "turbo"}, Env{{"STRIX_RECURRENT_STATE_ACCUM", "rows"}}),
              "invalid STRIX_RECURRENT_STATE_ACCUM throws");

        // Identity separation and EXACT legacy-byte preservation
        check(qo::numerical_identity(fast_r.config).hash != qo::numerical_identity(fast_f32.config).hash &&
                  qo::numerical_identity(turbo_r.config).hash != qo::numerical_identity(turbo_row.config).hash &&
                  qo::numerical_identity(turbo_r.config).hash != qo::numerical_identity(turbo_f16.config).hash &&
                  qo::handoff_numerical_id_config("base", fast_r.config) != qo::handoff_numerical_id_config("base", fast_f32.config),
              "bf16/f16/window recurrent state separates numerical and handoff identities from f32/row");
        check(qo::serve_execution_levers(fast_r.config, "pack", false, false) !=
                  qo::serve_execution_levers(fast_f32.config, "pack", false, false) &&
                  qo::serve_execution_levers(turbo_r.config, "pack", false, false) !=
                      qo::serve_execution_levers(turbo_row.config, "pack", false, false),
              "serve_execution_levers distinguishes f32, bf16+row, and bf16+window");
        check(qo::serve_execution_levers(exact_r.config, "pack", false, false).find("rstate=") == std::string::npos,
              "EXACT serve_execution_levers preserves legacy string (no rstate tag)");

        // Effective config JSON fields
        const auto exact_json = strix::serve::parse_json(qo::effective_config_json(exact_r));
        const auto fast_json = strix::serve::parse_json(qo::effective_config_json(fast_r));
        const auto turbo_json = strix::serve::parse_json(qo::effective_config_json(turbo_r));
        check(exact_json.find("gdn_recurrent_state")->as_string() == "f32" &&
                  exact_json.find("gdn_recurrent_state_cadence")->as_string() == "row" &&
                  fast_json.find("gdn_recurrent_state")->as_string() == "bf16" &&
                  fast_json.find("gdn_recurrent_state_cadence")->as_string() == "row" &&
                  turbo_json.find("gdn_recurrent_state")->as_string() == "bf16" &&
                  turbo_json.find("gdn_recurrent_state_cadence")->as_string() == "window",
              "effective_config_json reports tier-resolved gdn_recurrent_state and cadence");

        // Prefix cache identity separation and f32 byte preservation
        const auto dir = fs::temp_directory_path() / "strix_qwen_cuda_rstate_tier_host_test";
        fs::remove_all(dir);
        fs::create_directories(dir / "tables");
        {
            std::ofstream(dir / "tables" / "a.bin") << "x";
            std::ofstream(dir / "rope.bin") << "y";
            std::ofstream(dir / "m.gguf") << "z";
        }
        qp::Config pc;
        pc.model_gguf = (dir / "m.gguf").string();
        pc.tables_dir = (dir / "tables").string();
        pc.rope_table = (dir / "rope.bin").string();
        const auto pf_f32 = px::identity_fields(pc, 1024);
        bool has_rstate_field = false;
        for (const auto& [k, v] : pf_f32) has_rstate_field |= (k == "recurrent_state");
        check(!has_rstate_field, "f32 prefix identity omits recurrent_state field (legacy bytes preserved)");
        pc.recurrent_state = strix::RecurrentStateType::bf16;
        pc.recurrent_state_cadence = strix::RecurrentStateCadence::row;
        const auto pf_bf16_row = px::canonical_identity(px::identity_fields(pc, 1024));
        pc.recurrent_state_cadence = strix::RecurrentStateCadence::window;
        const auto pf_bf16_win = px::canonical_identity(px::identity_fields(pc, 1024));
        const auto pf_f32_s = px::canonical_identity(pf_f32);
        check(pf_f32_s != pf_bf16_row && pf_bf16_row != pf_bf16_win && pf_f32_s != pf_bf16_win,
              "prefix cache identity distinguishes f32, bf16+row, and bf16+window");
        fs::remove_all(dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 2;
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("qwen_recurrent_state_tier_host_test: ok");
    return 0;
}
