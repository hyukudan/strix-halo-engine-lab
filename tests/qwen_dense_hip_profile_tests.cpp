// Host coverage of the dense HIP profile binding and prefill routes.
#include "strix/profiles/qwen_dense_hip.hpp"

#include <algorithm>
#include <cstdio>
#include <string_view>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
namespace q = strix::qwen35;
namespace hp = q::hip_profile;
namespace sp = strix::profile;
using Args = std::vector<std::string>;
constexpr std::uint32_t max_rows = 16;
constexpr std::uint32_t default_rows = 64;
int failures = 0;

void require(bool ok, const char* check) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", check);
}

const sp::Lookup no_env = [](const char*) -> const char* { return nullptr; };
const sp::Lookup layers_env = [](const char* key) -> const char* {
    return key == hp::kLayersEnv ? "48-63" : nullptr;
};
const sp::Lookup layers_off = [](const char* key) -> const char* {
    return key == hp::kLayersEnv ? "none" : nullptr;
};

const sp::Entry& window(const sp::Resolution& resolution, hp::App app) {
    return *resolution.find(hp::window_lever(app));
}
const sp::Entry& layers(const sp::Resolution& resolution) {
    return *resolution.find("a4w4_layers");
}

struct Parsed {
    q::PrefillFlags flags;
    sp::Resolution receipt;
};

Parsed run(hp::App app, Args args, const sp::Lookup& env = no_env) {
    args.insert(args.begin(), "strix");
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    hp::Command command(app, static_cast<int>(argv.size()), argv.data());
    command.inputs.env = env;
    Parsed result;
    const auto& remaining = command.args;
    for (std::size_t i = 0; i < remaining.size(); ++i) {
        const auto& arg = remaining[i];
        const auto next_rows = [&] { return static_cast<std::uint32_t>(std::stoul(remaining.at(++i))); };
        if (hp::take_window_flag(app, arg, next_rows, result.flags)) continue;
        if (app == hp::App::decode && arg == "--rows") result.flags.rows = next_rows();
        else if (app == hp::App::decode && arg == "--dump-logits") result.flags.dump = !remaining.at(++i).empty();
        else if (app == hp::App::decode && arg == "--dump-window") result.flags.dump_window = true;
        else if (app == hp::App::decode && arg == "--gen") (void)next_rows();
        else require(false, "unexpected fixture argument");
    }
    result.receipt = hp::resolve_prefill(app, command.inputs, result.flags, max_rows);
    return result;
}

std::uint32_t dumped_prompt_rows(const q::PrefillPlan& plan) {
    std::uint32_t rows = 0;
    for (const auto& w : plan.windows) rows += w.tops();
    return rows;
}

void loop_adapter_attention() {
    const auto profile = run(hp::App::decode, {"--profile", "quality"}).receipt;
    const auto route = hp::resolve_decode_kv(profile.profile, {}, true, no_env);
    const auto config = hp::effective_config(hp::App::decode, profile, &route.kv, R"({"passes":4})");
    require(config.find(R"("loop":{"passes":4})") != std::string::npos &&
                config.find("\"decode_kv\":" + route.kv.json()) != std::string::npos,
            "inspection reports the loop and the attention decision together");
    for (const auto tier : {sp::Name::standard, sp::Name::quality, sp::Name::fast, sp::Name::turbo}) {
        for (const auto value : {"", "native", "bf16"}) {
            hp::KvFlags flags;
            if (*value) hp::kvp::set(flags.kv, value);
            for (const auto walk : {hp::DecodeWalk::tier, hp::DecodeWalk::exact}) {
                flags.walk = walk;
                const auto r = hp::resolve_decode_kv(tier, flags, true, no_env);
                require(!r.split && !r.shadow() && !r.bf16_tail && r.kv.precision == hp::kvp::Precision::bf16 &&
                            r.kv.note.find("exact") != std::string::npos, "adapter uses per-pass exact BF16");
            }
        }
        // Only an explicit FAST request admits the experimental per-visit split walk and its Int8 / Int4 mirrors.
        const auto refuse = [tier](std::string_view key, const std::string& value, bool fast_admits) {
            hp::KvFlags flags;
            hp::take_kv_flag(key, [&] { return value; }, flags);
            const bool admitted = fast_admits && tier == sp::Name::fast;
            try {
                (void)hp::resolve_decode_kv(tier, flags, true, no_env);
                require(admitted, "loop accepted incompatible attention");
            } catch (const hp::kvp::RequestError& e) {
                const std::string_view reason = e.what();
                require(!admitted, "FAST loop refused its explicit split or integer mirror");
                // The tail needs a shadow; the refusal names the override (no loop KV has one without split).
                require(reason.find(key) != reason.npos &&
                            (key == "--kv-bf16-tail" || reason.find("--loop") != reason.npos),
                        "decline names depth and conflicting override");
            }
        };
        refuse("--decode-attn", "split", true);
        refuse("--kv-bf16-tail", "0", false);
        for (const auto value : {"int8", "int4"}) refuse("--kv", value, true);
        for (const auto value : {"nvfp4", "nvfp4-rne", "k8v4"}) refuse("--kv", value, false);
        try {
            (void)hp::resolve_decode_kv(tier, {}, true, [](const char* key) {
                return std::string_view(key) == q::decode_attn_core::kEnv ? "1" : nullptr;
            });
            require(false, "loop accepted prepared attention override");
        } catch (const hp::kvp::RequestError& e) {
            require(std::string_view(e.what()).find(q::decode_attn_core::kEnv) != std::string_view::npos,
                    "loop refusal names prepared attention override");
        }
    }
    // Quality falls back to its EXACT arithmetic base (strix/profile/quality.hpp): the exact walk, no shadow.
    require(!hp::resolve_decode_kv(sp::Name::quality, {}, false).split &&
                hp::resolve_decode_kv(sp::Name::fast, {}, false).kv8 &&
                hp::resolve_decode_kv(sp::Name::turbo, {}, false).kv4,
            "native schedule keeps tier defaults");
}

void pending_composite_and_exact_identity() {
    const sp::Regime regimes[] = {
        {}, {sp::Phase::prefill, 2048, 1, "gfx1151", "solo-iu4-plain"},
        {sp::Phase::prefill, 8192, 1, "gfx1151", "solo-iu4-plain"},
        {sp::Phase::prefill, 8193, 1, "gfx1151", "solo-iu4-plain"},
        {sp::Phase::prefill, 32500, 1, "gfx1151", "solo-iu4-plain"},
        {sp::Phase::prefill, 8192, 1, "gfx1151", "tp2-iu4-plain"},
        {sp::Phase::prefill, 8192, 2, "gfx1151", "solo-iu4-plain"},
        {sp::Phase::prefill, 8192, 1, "gfx1100", "solo-iu4-plain"},
        {sp::Phase::prefill, 8192, 1, "gfx1151", "solo-q8-plain"},
        {sp::Phase::prefill, 8192, 1, "gfx1151", "solo-iu4-mtp"},
    };
    for (const auto app : {hp::App::decode, hp::App::spec}) {
        const auto bare = run(app, {});
        const auto exact = run(app, {"--profile", "exact"});
        const auto dflt = run(app, {"--profile=default"});
        require(bare.receipt.fingerprint() == exact.receipt.fingerprint() &&
                    exact.receipt.fingerprint() == dflt.receipt.fingerprint(),
                "EXACT and its aliases retain the implicit engine route");
        require(window(exact.receipt, app).value == hp::kExactWindow &&
                    sp::profile_args(exact.receipt).empty(), "EXACT adds no width option");
        for (const auto& regime : regimes) {
            for (const auto tier : {sp::Name::fast, sp::Name::turbo}) {
                sp::Inputs inputs;
                inputs.profile = tier;
                inputs.regime = regime;
                inputs.env = no_env;
                inputs.allow_pending = true;
                const auto r = hp::resolve_prefill(app, inputs, {}, max_rows);
                require(r.profile == tier && window(r, app).status == sp::Status::pending &&
                            layers(r).status == sp::Status::pending && sp::profile_args(r).empty() &&
                            window(r, app).value == window(exact.receipt, app).value &&
                            layers(r).value == layers(exact.receipt).value,
                        "FAST and TURBO fall back together until the composite has a final scoped gate");
                require(hp::effective_config(app, r).find(hp::kPending) != std::string::npos,
                        "fallback receipt names the missing evidence");
                require(hp::effective_config(app, r).find("\"device_probe\":\"skipped for inspection\"") != std::string::npos,
                        "host inspection explains why device-conditioned cells may be pending");
            }
        }

        const char* width = app == hp::App::decode ? "--wide" : "--prefill-rows";
        for (const auto* value : {"16", "128", "512"}) {
            const auto overridden = run(app, {"--profile", "turbo", width, value});
            require(window(overridden.receipt, app).value == value &&
                        !sp::applied(layers(overridden.receipt).status),
                    "an explicit width cannot inherit A4W4");
        }
        const auto explicit_composite = run(app, {"--profile", "fast", width, "512"}, layers_env);
        require(layers(explicit_composite.receipt).status == sp::Status::explicit_env &&
                    layers(explicit_composite.receipt).value == "48-63",
                "explicit benchmark can request the two settings");
        const sp::Lookup master_off = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_DENSE_A4W4" ? "0" : layers_env(key);
        };
        const auto master_disabled = run(app, {"--profile", "fast", width, "512"}, master_off);
        require(layers(master_disabled.receipt).status == sp::Status::off &&
                    layers(master_disabled.receipt).value == "none",
                "global A4W4 off switch wins with an explicit layer list");
        const auto layers_disabled = run(app, {"--profile", "fast"}, layers_off);
        require(window(layers_disabled.receipt, app).value == hp::kExactWindow &&
                    layers(layers_disabled.receipt).status == sp::Status::off,
                "layer off switch cannot retain an automatic 512-row window");
    }
}

void diagnostic_windows() {
    const auto app = hp::App::decode;
    const auto plain = run(app, {"--profile", "fast", "--dump-logits", "out", "--gen", "1"});
    const auto row_plan = q::plan_prefill(plain.flags, 513, default_rows, max_rows);
    require(window(plain.receipt, app).value == "1" && row_plan.row_path &&
                dumped_prompt_rows(row_plan) == 513, "plain dump preserves all 513 prompt rows");
    const auto rows = run(app, {"--profile", "turbo", "--rows", "4"});
    const auto rows_plan = q::plan_prefill(rows.flags, 513, default_rows, max_rows);
    require(window(rows.receipt, app).value == "4" && rows_plan.row_path && rows_plan.width == 4,
            "explicit row width keeps the diagnostic route");
    const auto wide = run(app, {"--profile", "fast", "--rows", "4", "--wide", "128", "--dump-logits", "out"});
    const auto wide_plan = q::plan_prefill(wide.flags, 640, 128, max_rows);
    require(!wide_plan.row_path && dumped_prompt_rows(wide_plan) == 1, "explicit wide dump keeps the last row");
    const auto full = run(app, {"--profile", "fast", "--wide", "128", "--dump-logits", "out", "--dump-window"});
    require(dumped_prompt_rows(q::plan_prefill(full.flags, 640, 128, max_rows)) == 128,
            "explicit wide dump-window keeps the last window");
}

void exact_window_receipt() {
    const auto check = [](hp::App app, const Args& args) {
        const auto parsed = run(app, args, layers_env);
        const auto& receipt = parsed.receipt;
        require(parsed.flags.exact && parsed.flags.width == 64 && window(receipt, app).value == "64" &&
                    window(receipt, app).status == sp::Status::explicit_cli &&
                    layers(receipt).status == sp::Status::off && layers(receipt).value == "none" &&
                    hp::effective_config(app, receipt).find("\"prefill_route\":\"explicit exact window\"") != std::string::npos,
                "effective config reports the exact width and inactive A4W4");
    };
    check(hp::App::decode, {"--profile", "fast", "--wide", "512", "--wide-exact", "64"});
    check(hp::App::spec, {"--profile", "fast", "--prefill-rows", "64", "--prefill-exact"});
    check(hp::App::spec, {"--profile", "turbo", "--prefill-exact", "--prefill-rows", "64"});
    const auto last = run(hp::App::decode, {"--profile", "fast", "--wide-exact", "64", "--wide", "128"}, layers_env);
    require(!last.flags.exact && window(last.receipt, hp::App::decode).value == "128" &&
                layers(last.receipt).status == sp::Status::explicit_env,
            "last decode width wins in both the receipt and execution");
}

void documentation_receipt(const char* path) {
    std::ifstream input(path);
    require(input.good(), "open the documented timing receipt");
    const std::string text{std::istreambuf_iterator<char>(input), {}};
    const auto start = text.find("Window timing on");
    const auto end = text.find("FAST gate v2", start);
    const auto timing = start == std::string::npos ? std::string() : text.substr(start, end - start);
    require(timing.find("ca2de6ae8") != std::string::npos && timing.find("gfx1151") != std::string::npos &&
                timing.find("MTP enabled") != std::string::npos && timing.find("MHz") != std::string::npos,
            "timing receipt identifies the revision, device, command mode and measured GPU clocks");
    require(timing.find("| 8192 | 115.7 | 547.8 |") != std::string::npos &&
                timing.find("| 32500 | timeout at 470 s | 436.8 |") != std::string::npos,
            "timing receipt uses the matching 8K arms and records 32.5K EXACT as a timeout");
}

// FAST and TURBO resolve the gated route (the 512-row window; + A4W4 48-63 only where its own row passed) only inside a
// regime ledger row on gfx1151, one rank, one lane, the IU4 pack and a known execution (band timing rows bind to it);
// the previous route elsewhere.
// The promotion key of a run: a known scope spells pack / route / ranks beside the unchanged ordinary execution; an
// unknown scope (or an unknown device product) leaves the promotion execution empty.
void promotion_key() {
    const std::string product = "gfx1151|AMD Radeon Graphics|cu40|mem137438953472|clk2900000|hip70253211|drv70253211";
    const std::string sha(64, 'b');
    const auto plain = hp::run_regime(product, 8192U, 8272U, 1U, "mtp=off|tp=off");
    require(!plain.execution.empty() && plain.promotion_execution.empty(), "no scope: ordinary execution only");
    const sp::PromotionScope scope{product, sha, "cli", 1U};
    const auto keyed = hp::run_regime(product, 8192U, 8272U, 1U, "mtp=off|tp=off", scope);
    require(keyed.execution == plain.execution, "the ordinary execution spelling is unchanged by a scope");
    require(keyed.promotion_execution.find("pack=" + sha + "|route=cli|ranks=1") != std::string::npos &&
                keyed.regime(8192U).promotion_execution == keyed.promotion_execution,
            "a known scope spells pack / route / ranks in the promotion key");
    require(hp::run_regime("", 8192U, 8272U, 1U, "mtp=off|tp=off", scope).promotion_execution.empty(),
            "an unknown device product has no promotion key");
}

void scoped_fast_route() {
    const std::string execution = "exec/v1 backend=hip device=gfx1151|fixture prompt=8192 context=8272 lanes=1";
    const hp::Scope solo{true, true};
    struct Case {
        std::uint64_t prompt = 0;
        std::string_view device = "gfx1151";
        std::uint32_t lanes = 1;
        bool known = true;
        hp::Scope scope{true, true};
    };
    const auto resolve = [&](const Case& c, sp::Name tier, const sp::Lookup& env, const q::PrefillFlags& flags,
                             hp::App app = hp::App::decode) {
        sp::Inputs inputs;
        inputs.profile = tier;
        inputs.env = env;
        inputs.regime = {sp::Phase::prefill, c.prompt, c.lanes, c.device, c.known ? std::string_view(execution) : std::string_view()};
        return hp::resolve_prefill(app, inputs, flags, max_rows, c.scope);
    };
    // The FAST route of a gated band: the 512-row window (bound to its band receipt), plus the A4W4 layers only where
    // the ledger also holds a passing A4W4 row for that prompt length (none today: the composite failed the gate).
    const auto composite = [&](const sp::Resolution& r, std::uint64_t prompt) {
        const sp::Regime regime{sp::Phase::prefill, prompt, 1, "gfx1151", execution};
        const bool a4w4 = hp::qualification("a4w4_layers", "48-63", regime) != nullptr;
        const bool window_ok = window(r, hp::App::decode).status == sp::Status::set &&
                               window(r, hp::App::decode).value == "512" &&
                               !window(r, hp::App::decode).ladder_reference.empty();
        const bool layers_ok = a4w4 ? layers(r).status == sp::Status::set && layers(r).value == "48-63"
                                    : !sp::applied(layers(r).status);
        return window_ok && layers_ok;
    };
    const auto previous = [&](const sp::Resolution& r) {
        return !sp::applied(window(r, hp::App::decode).status) && !sp::applied(layers(r).status) &&
               window(r, hp::App::decode).value == hp::kExactWindow && layers(r).value == "none";
    };
    bool window_rows = false;
    std::uint64_t top = 0;
    for (const auto& row : hp::kQualified) {
        require(row.gate.lever == "wide_rows" || row.gate.lever == "a4w4_layers", "the ledger holds only the two cells");
        window_rows = window_rows || row.gate.lever == "wide_rows";
        if (row.gate.lever == "wide_rows") top = std::max(top, row.gate.max_prompt_tokens);
    }
    require(window_rows, "the ledger holds the window rows");
    // The window applies from the band's first winning timing point (sp::ladder_min_context), not from an untimed edge.
    const auto band_floor = [](std::uint64_t prompt) {
        for (const auto& band : hp::kBandRows)
            if (prompt >= band.min_context && prompt <= band.max_context) return sp::ladder_min_context(band);
        return std::uint64_t{0};
    };
    require(band_floor(1) == 64 && band_floor(2049) == 2049 && band_floor(8193) == 8193 && band_floor(24577) == 24577,
            "the timed floors of the window bands (64, 2,049, 8,193, 24,577: timed at 24,576, within the edge tolerance)");
    require(top == 32768, "the window ledger ends at the 32,768-token gate");
    // One ladder, two spellings: the spec rows are the decode rows under the spec app's window lever.
    require(std::size(hp::kSpecBandRows) == std::size(hp::kBandRows), "one band ladder for both apps");
    for (std::size_t i = 0; i < std::size(hp::kBandRows) && i < std::size(hp::kSpecBandRows); ++i) {
        const auto& d = hp::kBandRows[i];
        const auto& s = hp::kSpecBandRows[i];
        require(d.lever == "wide_rows" && s.lever == "prefill_rows" && d.value == s.value && d.min_context == s.min_context &&
                    d.max_context == s.max_context && d.speedup == s.speedup && d.receipt == s.receipt &&
                    d.band_evidence.timed == s.band_evidence.timed && d.band_evidence.gated == s.band_evidence.gated,
                "the spec band row equals the decode band row but for the lever");
    }
    for (const auto& row : hp::kQualified) {
        if (row.gate.lever != "wide_rows") continue;
        for (const auto prompt : {row.gate.min_prompt_tokens, (row.gate.min_prompt_tokens + row.gate.max_prompt_tokens) / 2,
                                  row.gate.max_prompt_tokens}) {
            for (const auto tier : {sp::Name::fast, sp::Name::turbo}) {
                const auto r = resolve({prompt}, tier, no_env, {});
                if (prompt < band_floor(prompt)) {
                    require(previous(r), "a prompt below the band's first winning timing keeps EXACT windows");
                    continue;
                }
                require(composite(r, prompt), "FAST and TURBO resolve the gated route from the band's timed floor");
                q::PrefillFlags flags;
                hp::apply_window(hp::App::decode, r, flags);
                require(flags.width == 512 && !flags.exact, "the applied window reaches the engine flags");
            }
            require(previous(resolve({prompt}, sp::Name::standard, no_env, {})), "EXACT keeps its windows inside the band");
            // The speculative app prefills through the same plan: the same resolver, gate rows and band ladder (its own
            // execution spelling binds the band row as its own reference).
            const auto spec = resolve({prompt}, sp::Name::fast, no_env, {}, hp::App::spec);
            const auto& sw = window(spec, hp::App::spec);
            if (prompt < band_floor(prompt)) {
                require(!sp::applied(sw.status) && !sp::applied(layers(spec).status), "spec below the band floor: EXACT windows");
            } else {
                require(sw.status == sp::Status::set && sw.value == "512" && !sw.ladder_reference.empty() &&
                            !sp::applied(layers(spec).status),
                        "the spec app resolves the band's window through the decode app's resolver");
                q::PrefillFlags sf;
                hp::apply_window(hp::App::spec, spec, sf);
                require(sf.width == 512 && !sf.exact, "the spec app's applied window reaches the engine flags");
            }
            const auto spec_exact = resolve({prompt}, sp::Name::standard, no_env, {}, hp::App::spec);
            require(!sp::applied(window(spec_exact, hp::App::spec).status), "spec EXACT keeps its windows inside the band");
        }
    }
    const std::uint64_t inside = top;
    for (const auto& c : {Case{0}, Case{top + 1}, Case{inside, "gfx1100"}, Case{inside, "gfx1151", 2},
                          Case{inside, "gfx1151", 1, false}, Case{inside, "gfx1151", 1, true, {false, true}},
                          Case{inside, "gfx1151", 1, true, {true, false}}})
        for (const auto tier : {sp::Name::fast, sp::Name::turbo})
            require(previous(resolve(c, tier, no_env, {})),
                    "unknown prompt, beyond the bands, other device, lanes, unknown execution, TP or pack: previous route");

    q::PrefillFlags exact64;
    exact64.width = 64;
    exact64.exact = true;
    const auto e = resolve({inside}, sp::Name::fast, no_env, exact64);
    require(window(e, hp::App::decode).value == "64" && !sp::applied(layers(e).status), "explicit EXACT window: no A4W4");
    q::PrefillFlags w256;
    w256.width = 256;
    require(!sp::applied(layers(resolve({inside}, sp::Name::fast, no_env, w256)).status), "another width: no A4W4");
    q::PrefillFlags w512;
    w512.width = 512;
    const bool a4w4_inside =
        hp::qualification("a4w4_layers", "48-63", {sp::Phase::prefill, inside, 1, "gfx1151", execution}) != nullptr;
    require(sp::applied(layers(resolve({inside}, sp::Name::fast, no_env, w512)).status) == a4w4_inside,
            "the gated width spelled explicitly: A4W4 exactly where its row passed");
    q::PrefillFlags rows;
    rows.rows = 4;
    require(!sp::applied(layers(resolve({inside}, sp::Name::fast, no_env, rows)).status), "row diagnostics: no A4W4");
    q::PrefillFlags dump_window;  // the gate's FAST arm: --dump-logits --dump-window measures the resolved default
    dump_window.dump = dump_window.dump_window = true;
    const auto dw = resolve({inside}, sp::Name::fast, no_env, dump_window);
    require(composite(dw, inside), "--dump-logits --dump-window: the profile's route runs");
    hp::apply_window(hp::App::decode, dw, dump_window);
    require(dump_window.width == 512 && !dump_window.row_path(), "--dump-window takes the applied 512-row window");
    q::PrefillFlags dump_only;
    dump_only.dump = true;
    require(!sp::applied(layers(resolve({inside}, sp::Name::fast, no_env, dump_only)).status),
            "--dump-logits alone: row path, no A4W4");
    const sp::Lookup master_off = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_DENSE_A4W4" ? "0" : nullptr;
    };
    const auto off = resolve({inside}, sp::Name::fast, master_off, {});
    require(sp::applied(window(off, hp::App::decode).status) && !sp::applied(layers(off).status),
            "STRIX_DENSE_A4W4=0 turns the layer table off and keeps the window");
    const auto none = resolve({inside}, sp::Name::fast, layers_off, {});
    require(sp::applied(window(none, hp::App::decode).status) && layers(none).value == "none",
            "STRIX_DENSE_A4W4_LAYERS=none keeps the window alone");
    (void)solo;
}
// A --tp-rank run (the pair) prefills the whole prompt on each rank with the same windows as one rank: the FAST window
// cell resolves there exactly as on one node (the execution spells tp=on; the band receipts bind to it), for every band.
void tensor_parallel_rank_route() {
    for (const std::uint64_t prompt : {2048ULL, 8192ULL, 24576ULL, 32500ULL}) {
        std::string width[2];
        for (const char* tp : {"off", "on"}) {
            const auto run = hp::run_regime("gfx1151|fixture:40cu", prompt, prompt + 64U + max_rows, 64U,
                                            std::string("mtp=off|tp=") + tp);
            sp::Inputs inputs;
            inputs.profile = sp::Name::fast;
            inputs.regime = run.regime(prompt);
            const auto r = hp::resolve_prefill(hp::App::decode, inputs, {}, max_rows, {true, true});
            const auto& w = window(r, hp::App::decode);
            require(w.status == sp::Status::set && w.value == "512" && !w.ladder_reference.empty(),
                    "FAST resolves the 512-row window on a tensor-parallel rank as on one node");
            width[tp[1] == 'n' ? 1 : 0] = w.value;
        }
        require(width[0] == width[1], "the window of a rank equals the window of one node");
    }
}
}  // namespace

int main(int argc, char** argv) {
    loop_adapter_attention();
    pending_composite_and_exact_identity();
    promotion_key();
    scoped_fast_route();
    tensor_parallel_rank_route();
    diagnostic_windows();
    exact_window_receipt();
    if (argc == 2) documentation_receipt(argv[1]);
    else require(false, "timing receipt path required");
    if (failures == 0) std::printf("qwen dense hip profile: PASS\n");
    return failures == 0 ? 0 : 1;
}
