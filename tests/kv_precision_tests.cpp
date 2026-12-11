// Host tests of the shared KV precision toggle (strix/session/kv_precision.hpp): words, the --kv option and its
// serve-config key, per-tier resolution (exact / fast = native, turbo = fp8 where the engine has it), named refusals per
// engine capability, receipts, and the CUDA Qwen dense adapter that folds --kv into its attn8 levers.
#include "strix/session/kv_precision.hpp"

#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/profiles/ds41_rtx.hpp"
#include "strix/profiles/qwen_dense_cuda.hpp"
#include "strix/serve/serve_config.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

namespace kvp = strix::session::kv_precision;
using kvp::Precision;
using strix::profile::Name;

// Engine capabilities used by the fixtures (the bound engines' own constants where the header is host-only).
constexpr kvp::Caps kHip{"qwen-hip", Precision::bf16, kvp::bit(Precision::int8), {}, {},
                         "the HIP 8-bit KV form is --kv int8 (kv-int8-tok-v1)"};
constexpr kvp::Caps kBf16Only{"glm-pair", Precision::bf16, 0U, "bf16 (MLA latent)", {}, {}};
constexpr kvp::Caps kF32Native{"f32-engine", Precision::fp32, kvp::bit(Precision::fp16), {}, {}, {}};
const kvp::Caps& kCuda = strix::qwen35::profile::kKvCaps;
const kvp::Caps& kDs41 = strix::deepseek41::pair_defaults::kKvCaps;

kvp::Request request(std::string_view word) {
    kvp::Request r;
    kvp::set(r, word);
    return r;
}

void words() {
    for (const auto w : kvp::kWords) check(kvp::parse(w) && kvp::word(*kvp::parse(w)) == w, "every word round-trips");
    check(!kvp::parse("fp4").has_value() && !kvp::parse("kv8").has_value() && !kvp::parse("native").has_value(),
          "unknown words and `native` are not precisions");
    check(kvp::default_form(Precision::fp8) == "kv-e4m3-tok-v1" && kvp::default_form(Precision::int8) == "kv-int8-tok-v1" &&
              kvp::default_form(Precision::bf16) == "bf16",
          "default forms are strix/kv_storage.hpp's identities");
    check(kHip.supported_text() == "bf16|int8" && kBf16Only.supported_text() == "bf16" && kCuda.supported_text() == "bf16|fp8|int4|nvfp4|nvfp4-rne",
          "supported list");
}

void options() {
    const char* a1[] = {"bin", "--kv", "fp8", "x"};
    kvp::Request r;
    int i = 1;
    check(kvp::take(4, a1, i, r) && i == 2 && r.value == Precision::fp8 && r.spelling == "--kv", "--kv VALUE");
    const char* a2[] = {"bin", "--kv=bf16"};
    kvp::Request r2;
    i = 1;
    check(kvp::take(2, a2, i, r2) && i == 1 && r2.value == Precision::bf16, "--kv=VALUE");
    const char* a3[] = {"bin", "--kvx", "--kv-heads"};
    kvp::Request r3;
    i = 1;
    check(!kvp::take(3, a3, i, r3) && (i = 2, !kvp::take(3, a3, i, r3)) && !r3.given(), "other options are not --kv");
    const char* a4[] = {"bin", "--kv"};
    i = 1;
    check(!refusal([&] { kvp::Request x; (void)kvp::take(2, a4, i, x); }).empty(), "--kv without a value is refused");
    check(refusal([] { (void)request("fp4"); }).find("expects native|fp32|fp16|bf16|fp8|int8") != std::string::npos,
          "unknown word refused with the list");
    check(refusal([] { auto x = request("fp8"); kvp::set(x, "bf16", "--legacy"); }) ==
              "--legacy: the KV precision is already set by --kv",
          "a second setting (any spelling) is refused");
    check(request("native").native && !request("native").value, "--kv native");

    // extract(): compacts argv in place and stops at "--".
    std::vector<std::string> storage{"bin", "--a", "--kv", "fp8", "--b", "--", "--kv", "bf16"};
    std::vector<char*> argv;
    for (auto& s : storage) argv.push_back(s.data());
    argv.push_back(nullptr);
    int argc = static_cast<int>(storage.size());
    const auto got = kvp::extract(argc, argv.data());
    check(got.value == Precision::fp8 && argc == 6 && std::string_view(argv[1]) == "--a" && std::string_view(argv[2]) == "--b" &&
              std::string_view(argv[3]) == "--" && std::string_view(argv[4]) == "--kv" && argv[6] == nullptr,
          "extract removes --kv before -- and keeps the rest");


}

void tiers() {
    const kvp::Request none;
    for (const auto* caps : {&kHip, &kBf16Only, &kCuda, &kDs41, &kF32Native})
        for (const auto tier : {Name::standard, Name::fast, Name::quality}) {
            const auto r = kvp::resolve(tier, none, *caps);
            check(r.precision == caps->native && r.source == kvp::Source::native && !r.changes_output() && r.note.empty(),
                  "exact / fast / quality: the native KV");
        }
    check(refusal([] { (void)kvp::resolve(Name::quality, request("int8"), kHip); }).find("exact requires native KV")
              != std::string::npos, "quality on the exact base rejects a shadow");
    auto t = kvp::resolve(Name::turbo, none, kCuda);
    check(t.precision == Precision::fp8 && t.source == kvp::Source::tier && t.changes_output() &&
              t.form == "kv-e4m3-tok-v1 (e4m3 shadow, attn8)",
          "turbo defaults to fp8 where the engine has it");
    t = kvp::resolve(Name::turbo, none, kHip);
    check(t.precision == Precision::bf16 && t.source == kvp::Source::native &&
              t.note.find("turbo default fp8 unavailable on this engine: native kept") != std::string::npos &&
              t.note.find("--kv int8") != std::string::npos,
          "turbo without fp8 keeps native with a note (no silent switch to int8)");
    // An engine that opts in (TierDefault::eight_bit_if_supported) reads its int8 form under turbo, stated as the tier
    // default; fp8 still wins where it exists; native / exact are unchanged.
    t = kvp::resolve(Name::turbo, none, kHip, kvp::TierDefault::eight_bit_if_supported);
    check(t.precision == Precision::int8 && t.source == kvp::Source::tier && t.changes_output() && t.note.empty() &&
              t.json().find("turbo-default") != std::string::npos,
          "eight_bit_if_supported: turbo reads int8 on a backend without fp8, named in the receipt");
    t = kvp::resolve(Name::turbo, none, kCuda, kvp::TierDefault::eight_bit_if_supported);
    check(t.precision == Precision::fp8, "eight_bit_if_supported: fp8 first where it exists");
    t = kvp::resolve(Name::turbo, request("native"), kHip, kvp::TierDefault::eight_bit_if_supported);
    check(t.precision == Precision::bf16 && !t.changes_output(), "eight_bit_if_supported: --kv native opts out");
    t = kvp::resolve(Name::fast, none, kHip, kvp::TierDefault::eight_bit_if_supported);
    check(t.precision == Precision::bf16, "eight_bit_if_supported: fast keeps native (8-bit KV is a turbo default)");
    // decline_tier_default: a route without the 8-bit readers keeps native, stated in the receipt; explicit never.
    t = kvp::resolve(Name::turbo, none, kHip, kvp::TierDefault::eight_bit_if_supported);
    check(kvp::decline_tier_default(t, "graph capture", kHip) && t.precision == Precision::bf16 &&
              t.source == kvp::Source::native && !t.changes_output() && t.form == kvp::resolve(Name::fast, none, kHip).form &&
              t.note == "turbo int8 declined: graph capture" &&
              t.json().find("turbo int8 declined: graph capture") != std::string::npos,
          "decline_tier_default: turbo int8 -> native with the reason in the receipt");
    check(!kvp::decline_tier_default(t, "again", kHip) && t.note == "turbo int8 declined: graph capture",
          "decline_tier_default: a native resolution is unchanged");
    t = kvp::resolve(Name::turbo, none, kHip, kvp::TierDefault::eight_bit_if_supported);
    check(!kvp::decline_tier_default(t, "", kHip) && t.precision == Precision::int8, "decline_tier_default: no reason, kept");
    t = kvp::resolve(Name::fast, request("int8"), kHip);
    check(!kvp::decline_tier_default(t, "graph capture", kHip) && t.precision == Precision::int8 &&
              t.source == kvp::Source::explicit_option,
          "decline_tier_default: an explicit --kv int8 is never declined");
    t = kvp::resolve(Name::turbo, none, kDs41);
    check(t.precision == Precision::fp8 && t.source == kvp::Source::native && !t.changes_output() &&
              t.form == "ds41-fp8-ring+fp4-compressed (model-defined)",
          "a native fp8 model stays native under turbo");
    t = kvp::resolve(Name::turbo, request("native"), kCuda);
    check(t.precision == Precision::bf16 && t.note.empty(), "--kv native opts turbo out of fp8");
    t = kvp::resolve(Name::turbo, request("bf16"), kCuda);
    check(t.precision == Precision::bf16 && t.source == kvp::Source::explicit_option, "explicit wins over the tier default");
    t = kvp::resolve(Name::fast, request("fp8"), kCuda);
    check(t.precision == Precision::fp8 && t.source == kvp::Source::explicit_option && t.note.empty(), "explicit fp8 under fast");
    for (const auto* caps : {&kHip, &kBf16Only, &kCuda, &kDs41, &kF32Native}) {
        for (const auto precision : kvp::kWords) {
            const auto error = refusal([&] { (void)kvp::resolve(Name::standard, request(precision), *caps); });
            if (precision == kvp::word(caps->native)) {
                check(error.empty(), "EXACT accepts explicit native precision");
            } else {
                check(error.find(" refused: ") != std::string::npos &&
                          error.ends_with(kvp::receipt_line(kvp::resolve(Name::standard, {}, *caps))),
                      "EXACT refuses every non-native precision and reports its effective tier and KV");
            }
        }
    }
    t = kvp::resolve(Name::standard, request("bf16"), kCuda);
    check(t.source == kvp::Source::explicit_option && !t.changes_output() && t.note.empty(), "explicit native: no note");
    // The same inputs give the same resolution: nothing else (slots, memory, context) is an input.
    const auto a = kvp::resolve(Name::turbo, none, kCuda), b = kvp::resolve(Name::turbo, none, kCuda);
    check(a.json() == b.json(), "deterministic");
}

void refusals() {
    check(refusal([] { (void)kvp::resolve(Name::turbo, request("fp8"), kHip); }).starts_with(
              "qwen-hip: --kv fp8 refused: this engine has no fp8 KV path (supported: bf16|int8; native bf16); "
              "the HIP 8-bit KV form is --kv int8 (kv-int8-tok-v1); strix-kv: "),
          "HIP refuses fp8 by name and points at int8");
    check(refusal([] { (void)kvp::resolve(Name::fast, request("fp8"), kBf16Only); }).starts_with(
              "glm-pair: --kv fp8 refused: this engine has no fp8 KV path (supported: bf16; native bf16); strix-kv: "),
          "a BF16-only engine refuses fp8");
    check(!refusal([] { (void)kvp::resolve(Name::fast, request("int8"), kBf16Only); }).empty(), "and int8");
    check(refusal([] { (void)kvp::resolve(Name::standard, request("bf16"), kDs41); }).find(
              "deepseek41-pair: --kv bf16 refused: this engine has no bf16 KV path (supported: fp8; native fp8); "
              "the KV format is defined by the model") == 0,
          "a model-defined FP8 KV refuses bf16");
    check(!refusal([] { (void)kvp::resolve(Name::standard, request("fp16"), kCuda); }).empty(), "fp16 without a path");
    check(refusal([] { (void)kvp::resolve(Name::standard, request("fp16"), kF32Native); }).find(
              "exact requires native KV") != std::string::npos, "EXACT refuses FP16 with a path");
    check(strix::ds41::rtx::profile::kKvCaps.native == Precision::fp8, "DS41 RTX: native fp8");
    // An engine whose int8 path is another form names it (Caps::int8_form); the default stays kv-int8-tok-v1.
    constexpr kvp::Caps kShadow{"shadow-engine", Precision::bf16, kvp::bit(Precision::int8), {}, {}, {}, "kv-shadow-i8g16-v1"};
    const auto own = kvp::resolve(Name::fast, request("int8"), kShadow);
    check(own.form == "kv-shadow-i8g16-v1" && own.precision == Precision::int8, "int8_form names the engine's int8 form");
    check(kvp::resolve(Name::fast, request("int8"), kHip).form == "kv-int8-tok-v1", "default int8 form unchanged");
    check(kvp::resolve(Name::turbo, {}, kShadow).precision == Precision::bf16, "turbo without fp8 keeps the native KV");
}

void receipts() {
    const auto r = kvp::resolve(Name::turbo, {}, kCuda);
    check(r.identity() == "kv=fp8", "identity field");
    check(r.receipt() == "kv=fp8 native=bf16 source=turbo-default form=kv-e4m3-tok-v1 (e4m3 shadow, attn8) tier=turbo",
          "receipt text");
    check(r.json() == "{\"precision\":\"fp8\",\"native\":\"bf16\",\"source\":\"turbo-default\",\"form\":\"kv-e4m3-tok-v1 (e4m3 "
                      "shadow, attn8)\",\"tier\":\"turbo\",\"changes_output\":true}",
          "receipt json");
    const auto n = kvp::resolve(Name::turbo, {}, kHip);
    check(n.json().find("\"note\":\"turbo default fp8 unavailable") != std::string::npos &&
              kvp::receipt_line(n).starts_with("strix-kv: {\"precision\":\"bf16\""),
          "the note and the receipt line");
}

void serve_config() {
    namespace cf = strix::serve::config_file;
    const cf::Option table[] = {kvp::kServeConfigOption, {"attention_kv_storage", "--attention-kv-storage", cf::Kind::value, 0, {}}};
    auto e = cf::expand_text("kv = \"fp8\"\n", "/cfg/serve.toml", {"bin"}, table);
    check(e.argv.size() == 3 && e.argv[1] == "--kv" && e.argv[2] == "fp8", "kv = \"fp8\" expands to --kv fp8");
    const char* argv[] = {e.argv[0].c_str(), e.argv[1].c_str(), e.argv[2].c_str()};
    kvp::Request kv;
    int at = 1;
    check(kvp::take(3, argv, at, kv), "the expanded config uses the shared KV parser");
    check(refusal([&] { (void)kvp::resolve(Name::standard, kv, kCuda); }).find(
              "exact requires native KV; strix-kv: ") != std::string::npos,
          "the serve-config override cannot bypass EXACT");
    e = cf::expand_text("kv = \"fp8\"\n", "/cfg/serve.toml", {"bin", "--kv", "bf16"}, table);
    check(e.argv.size() == 3 && e.argv[2] == "bf16", "the CLI wins over the file");
}

void cuda_adapter() {
    namespace qp = strix::qwen35::profile;
    // --kv fp8 folds into both attn8 levers on the large-prefill route, decode_attn8 only on the windows route.
    strix::profile::Pairs cli;
    auto kv = qp::resolve_kv(Name::fast, request("fp8"), qp::Route::large_prefill, cli);
    check(cli.size() == 2 && cli[0] == std::pair<std::string, std::string>{"decode_attn8", "on"} &&
              cli[1] == std::pair<std::string, std::string>{"prefill_attn8", "on"} && kv.precision == Precision::fp8,
          "--kv fp8 = attn8 levers on (large prefill)");
    cli.clear();
    (void)qp::resolve_kv(std::nullopt, request("bf16"), qp::Route::windows, cli);
    check(cli.size() == 1 && cli[0] == std::pair<std::string, std::string>{"decode_attn8", "off"}, "--kv bf16 = off (windows)");
    cli.clear();
    (void)qp::resolve_kv(Name::fast, {}, qp::Route::large_prefill, cli);
    check(cli.empty(), "no --kv and no tier default: the levers stay with their own options and cells");
    cli = {{"decode_attn8", "off"}};
    check(refusal([&] { (void)qp::resolve_kv(Name::fast, request("fp8"), qp::Route::large_prefill, cli); }) ==
              "qwen35-cuda-dense: --kv sets decode_attn8; drop the --decode-attn8 option",
          "a lever option together with --kv is refused");
    // --kv nvfp4: the NVFP4 decode shadow, explicit only; both e4m3 levers are forced off (it is not a lever of the table).
    cli.clear();
    const auto q4 = qp::resolve_kv(Name::fast, request("nvfp4"), qp::Route::large_prefill, cli);
    check(qp::kv_nvfp4(q4) && q4.source == kvp::Source::explicit_option && q4.form == "kv-nvfp4-g16-row-pow2-v1" && q4.changes_output() &&
              cli.size() == 2 && cli[0] == std::pair<std::string, std::string>{"decode_attn8", "off"} &&
              cli[1] == std::pair<std::string, std::string>{"prefill_attn8", "off"},
          "--kv nvfp4 = NVFP4 shadow, explicit, e4m3 levers off");
    cli.clear();
    cli.clear();
    const auto rne = qp::resolve_kv(Name::fast, request("nvfp4-rne"), qp::Route::windows, cli);
    check(qp::kv_nvfp4(rne) && rne.form == "kv-nvfp4-g16-row-e4m3-rne-v1" &&
              rne.source == kvp::Source::explicit_option, "--kv nvfp4-rne has distinct explicit identity");
    check(refusal([&] { (void)qp::resolve_kv(Name::standard, request("nvfp4-rne"), qp::Route::windows, cli); })
              .find("--kv nvfp4-rne refused: exact requires native KV") != std::string::npos, "exact refuses RNE shadow");
    cli.clear();
    check(!qp::kv_nvfp4(qp::resolve_kv(Name::fast, request("fp8"), qp::Route::windows, cli)) &&
              !qp::kv_nvfp4(qp::resolve_kv(Name::fast, {}, qp::Route::windows, cli)),
          "fp8 and the absent word never select the NVFP4 shadow");
    cli.clear();
    for (const auto tier : {Name::standard}) {
        check(refusal([&] { (void)qp::resolve_kv(tier, request("nvfp4"), qp::Route::windows, cli); })
                  .find("--kv nvfp4 refused: exact requires native KV; strix-kv: ") != std::string::npos,
              "exact refuses --kv nvfp4");
    }
    // --kv int4: the Int4G16 trait of the same shadow (portable half scale), explicit only, e4m3 levers off, exact refuses it.
    cli.clear();
    const auto i4 = qp::resolve_kv(Name::fast, request("int4"), qp::Route::large_prefill, cli);
    check(qp::kv_int4(i4) && !qp::kv_nvfp4(i4) && i4.source == kvp::Source::explicit_option && i4.form == "kv-shadow-i4g16-v1" &&
              i4.changes_output() && cli.size() == 2 && cli[0] == std::pair<std::string, std::string>{"decode_attn8", "off"} &&
              cli[1] == std::pair<std::string, std::string>{"prefill_attn8", "off"},
          "--kv int4 = Int4G16 shadow trait, explicit, e4m3 levers off");
    cli.clear();
    check(!qp::kv_int4(qp::resolve_kv(Name::fast, request("nvfp4"), qp::Route::windows, cli)) &&
              !qp::kv_int4(qp::resolve_kv(Name::turbo, {}, qp::Route::windows, cli)),
          "nvfp4 and the absent word (turbo too) never select the Int4G16 trait");
    cli.clear();
    check(refusal([&] { (void)qp::resolve_kv(Name::standard, request("int4"), qp::Route::windows, cli); })
              .find("--kv int4 refused: exact requires native KV; strix-kv: ") != std::string::npos,
          "exact refuses --kv int4");
    cli.clear();
    cli = {{"decode_attn8", "on"}};
    check(refusal([&] { (void)qp::resolve_kv(Name::fast, request("nvfp4"), qp::Route::windows, cli); }) ==
              "qwen35-cuda-dense: --kv sets decode_attn8; drop the --decode-attn8 option",
          "a lever option together with --kv nvfp4 is refused");
    const auto turbo4 = [&] { cli.clear(); return qp::resolve_kv(Name::turbo, request("nvfp4"), qp::Route::windows, cli); }();
    check(qp::kv_nvfp4(turbo4) && turbo4.tier == Name::turbo && !cli.empty() && cli.back().first == "kv_fp8" && cli.back().second == "native",
          "turbo + --kv nvfp4: the fp8 cell is set native, the NVFP4 shadow is explicit");
    // observe_kv(): the receipt reports what the resolved levers do.
    cli = {{"decode_attn8", "on"}};
    const auto exact = qp::resolve(Name::standard, qp::Regime{qp::Weights::nvfp4_rtn, qp::Route::windows, 64}, cli);
    check(refusal([&] { qp::observe_kv(kv, *exact); }).starts_with(
              "qwen35-cuda-dense: --decode-attn8 fp8 refused: exact requires native KV; strix-kv: "),
          "the direct decode lever cannot bypass EXACT");
    const auto resolved = qp::resolve(Name::fast, qp::Regime{qp::Weights::nvfp4_rtn, qp::Route::windows, 64}, cli);
    kv = kvp::resolve(Name::fast, {}, qp::kKvCaps);
    qp::observe_kv(kv, *resolved);
    check(kv.precision == Precision::fp8 && kv.source == kvp::Source::lever && kv.note.find("decode_attn8 on") != std::string::npos,
          "a per-lever option that reads the e4m3 shadow is reported as fp8");
    cli = {{"prefill_attn8", "on"}};
    const auto exact_prefill = qp::resolve(Name::standard, qp::Regime{qp::Weights::nvfp4_rtn, qp::Route::large_prefill, 64}, cli);
    check(refusal([&] { qp::observe_kv(kv, *exact_prefill); }).starts_with(
              "qwen35-cuda-dense: --prefill-attn8 fp8 refused: exact requires native KV; strix-kv: "),
          "the direct prefill lever cannot bypass EXACT");
    const auto partial = qp::resolve(Name::fast, qp::Regime{qp::Weights::nvfp4_rtn, qp::Route::large_prefill, 64}, cli);
    kv = kvp::resolve(Name::fast, {}, qp::kKvCaps);
    qp::observe_kv(kv, *partial);
    check(kv.precision == Precision::bf16 && kv.note.find("prefill_attn8 on: attention reads the e4m3 KV shadow in that phase only") !=
                                                 std::string::npos,
          "one phase on: native precision with a note naming the phase");
}

}  // namespace

int main() {
    try {
        words();
        options();
        tiers();
        refusals();
        receipts();
        serve_config();
        cuda_adapter();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        ++failures;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d kv precision test(s) failed\n", failures);
        return 1;
    }
    std::printf("kv precision tests: ok\n");
    return 0;
}
