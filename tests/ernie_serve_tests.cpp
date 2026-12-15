// ERNIE serve binding (host only, no device): the strix-serve shell selects the ernie factory (--list-models, --inspect,
// --family-inspect, --print-effective-config, create refused without a device binding or without the rank options);
// ONE RESOLVER parity (the native rank's option parser and the service's family arguments give the same Settings and a
// byte-identical effective config); the follower role runs the loader's follow loop through the shared shell and receives
// the parsed options; the leader refuses incomplete assets. EXACT: one request through the shared server (CohortOwner:
// queue + CohortSession over the engine backend) gives the ids of the command line path (pair::generate's CohortDecoder
// with pair::cohort_config) on a host pair-slot fixture, with and without lone-lane speculation.
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/env_arms.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/replica_router.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <span>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace sv = strix::serve;
namespace e = strix::ernie::serve_engine;
namespace pr = strix::ernie::pair;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Invocation { int code; std::string out, error; };
Invocation invoke(std::vector<std::string> args, const sv::ServiceFactories& factories) {
    std::vector<char*> pointers;
    for (auto& s : args) pointers.push_back(s.data());
    std::ostringstream out, error;
    const int code = sv::run(static_cast<int>(pointers.size()), pointers.data(), factories, out, error);
    return {code, out.str(), error.str()};
}

void write(const std::filesystem::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f << text;
    check(bool(f), "write " + p.string());
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void shell_tests(const std::filesystem::path& root) {
    std::filesystem::create_directories(root / "models");
    write(root / "models" / "registry.toml",
          "schema = \"strix-registry/v1\"\n\n[models.ernie_5_5_flash_preview]\nname = \"ernie-5.5-flash-preview\"\n"
          "description = \"models/ernie-5.5-flash-preview.toml\"\nfamily = \"ernie\"\ncmake = \"\"\nprofile_tag = \"ernie\"\n"
          "allow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n");
    write(root / "models" / "ernie-5.5-flash-preview.toml", "name = \"ernie-5.5-flash-preview\"\nschema = \"strix-model/v1\"\n");
    const std::string r = root.string();
    const std::string model = "ernie-5.5-flash-preview";

    // No device binding: host inspection works, create is refused.
    sv::ServiceFactories host;
    e::install_session_service(host, {});
    const auto list = invoke({"serve", "--registry-root", r, "--list-models"}, host);
    check(list.code == 0 && contains(list.out, "ernie_5_5_flash_preview\t" + model + "\ternie\tbuilt"), "list-models: " + list.out + list.error);
    const auto inspect = invoke({"serve", "--registry-root", r, "--model", model, "--inspect"}, host);
    check(inspect.code == 0 && contains(inspect.out, "built"), "inspect: " + inspect.out + inspect.error);
    const auto family = invoke({"serve", "--registry-root", r, "--model", model, "--family-inspect", "--", "--max-tokens", "512",
                                "--rank", "0", "--model", "/rank0"}, host);
    check(family.code == 0 && contains(family.out, "\"max_tokens\":{\"value\":512,\"origin\":\"cli\"}") &&
              contains(family.out, "\"http_slots\":{\"value\":8,\"origin\":\"builtin\"}") &&
              contains(family.out, "\"draft\":{\"value\":\"auto\",\"origin\":\"model\"}") &&
              contains(family.out, "\"context_positions\":16384") && contains(family.out, "\"model\":{\"value\":\"/rank0\",\"origin\":\"cli\"}"),
          "family-inspect: " + family.out + family.error);
    const auto serial = e::parse_options(std::vector<std::string>{"--slots", "1", "--no-mtp"});
    const auto serial_config = e::effective_config(serial).dump();
    check(contains(serial_config, "\"http_slots\":{\"value\":1,\"origin\":\"cli\"}") &&
          contains(serial_config, "\"draft\":{\"value\":\"off\",\"origin\":\"cli-opt-out\"}"), "explicit single-slot plan");
    // Automatic lanes keep the default resident row budget (8 x 16K) at any --ctx instead of one serialized lane.
    check(e::auto_slots(4096U) == 8U && e::auto_slots(16384U) == 8U && e::auto_slots(16385U) == 7U &&
              e::auto_slots(32768U) == 4U && e::auto_slots(65536U) == 2U && e::auto_slots(131072U) == 1U &&
              e::auto_slots(pr::kContextMax) == 1U, "auto_slots keeps the resident row budget");
    for (const auto& [ctx, lanes] : std::vector<std::pair<std::string, std::uint32_t>>{
             {"8192", 8U}, {"16384", 8U}, {"32768", 4U}, {"65536", 2U}, {"131072", 1U}}) {
        const auto o = e::parse_options(std::vector<std::string>{"--ctx", ctx});
        const auto config = e::effective_config(o).dump();
        check(o.slots == lanes && !o.slots_given && o.pair_decode_batch == (lanes >= 2U) &&
                  std::uint64_t{o.slots} * o.pair.context <= e::kResidentRowBudget &&
                  contains(config, "\"http_slots\":{\"value\":" + std::to_string(lanes) + ",\"origin\":\"builtin\"}") &&
                  contains(config, "\"http_slots_rule\":\"resident row budget / ctx, 1..8\"") &&
                  contains(config, "\"resident_row_budget\":131072"),
              "--ctx " + ctx + " serves " + std::to_string(lanes) + " automatic lanes: " + config);
    }
    check(e::parse_options(std::vector<std::string>{"--ctx", "65536", "--slots", "1"}).slots == 1U &&
              e::parse_options(std::vector<std::string>{"--ctx", "32768", "--slots", "8"}).slots == 8U &&
              e::parse_options(std::vector<std::string>{"--slots", "1", "--ctx", "8192"}).slots == 1U,
          "--slots N overrides the automatic lanes in either order (--slots 1 is the serial fallback)");
    check(e::parse_options(std::vector<std::string>{"--tp", "--ctx", "32768"}).slots == 1U &&
              e::parse_options(std::vector<std::string>{"--tp", "--ctx", "32768"}).tensor_pair,
          "the tensor layout keeps one lane at any context");
    const auto rejects = [](std::vector<std::string> args, std::string_view reason) {
        try { (void)e::parse_options(args); }
        catch (const std::invalid_argument& error) { return reason == error.what(); }
        return false;
    };
    check(rejects({"--slots", "0"}, "--slots needs a positive integer, got '0'") &&
          rejects({"--max-tokens", "-1"}, "--max-tokens needs a positive integer, got '-1'") &&
          rejects({"--session-cache-mb", "4294967296"}, "--session-cache-mb needs a nonnegative integer") &&
          rejects({"--world", "3"}, "--world needs an integer in 1..2"), "family numeric diagnostics");
    check(rejects({"--prompt-u32"}, "--prompt-u32 needs a value") &&
          rejects({"--prefix-cache", "0"}, "--prefix-cache needs on or off") &&
          rejects({"--pair-decode-batch", "false"}, "--pair-decode-batch needs on or off"), "service option diagnostics");
    // Packed pair rounds are the default wherever they apply: the layer pair with two or more slots. Every other
    // geometry keeps one row per pass, and `off` restores it on the pair.
    {
        const auto parse = [](std::vector<std::string> args) { return e::parse_options(args); };
        const auto pair_default = parse({});
        check(pair_default.world == 2U && pair_default.slots == 8U && pair_default.pair_decode_batch &&
                  !pair_default.pair_decode_batch_given && pair_default.pair_decode_shape == "grouped",
              "the layer pair packs its decode rounds by default");
        const auto config = e::effective_config(pair_default).dump();
        check(contains(config, "\"pair_decode_batch\":true") && contains(config, "\"pair_decode_shape\":\"grouped\"") &&
                  contains(config, "shared CohortSession over packed pair decode rounds"),
              "the effective config reports the packed default: " + config);
        const auto off = parse({"--pair-decode-batch", "off"});
        check(!off.pair_decode_batch && off.pair_decode_batch_given &&
                  contains(e::effective_config(off).dump(), "\"pair_decode_batch\":false") &&
                  contains(e::effective_config(off).dump(), "one physical decode row per pass"),
              "--pair-decode-batch off restores the per-lane forward");
        check(!parse({"--slots", "1"}).pair_decode_batch && !parse({"--world", "1"}).pair_decode_batch &&
                  !parse({"--world", "1", "--slots", "8"}).pair_decode_batch && !parse({"--ctx", "131072"}).pair_decode_batch &&
                  parse({"--ctx", "65536"}).pair_decode_batch &&
                  parse({"--slots", "2"}).pair_decode_batch && parse({"--ctx", "65536", "--slots", "4"}).pair_decode_batch,
              "one slot, one node and the long-context single slot keep the unpacked route");
        check(parse({"--pair-decode-shape", "auto"}).pair_decode_shape == "auto" &&
                  parse({"--pair-decode-shape", "rotated"}).pair_decode_shape == "rotated",
              "the default packed plan admits the explicit decode shapes");
        // Greedy requests read ids, not score rows, unless the operator restores the score wire.
        check(pair_default.pair.greedy_id_only && contains(config, "\"greedy_scores\":\"ids only\"") &&
                  e::LeaderAssets{}.greedy_id_only,
              "greedy requests take the ID wire by default: " + config);
        const auto scores = parse({"--greedy-id-only", "0"});
        check(!scores.pair.greedy_id_only && contains(e::effective_config(scores).dump(), "\"greedy_scores\":\"full scores\""),
              "--greedy-id-only 0 restores full greedy score rows");
        check(!parse({"--profile", "exact", "--greedy-id-only", "0"}).pair.greedy_id_only &&
                  parse({"--profile", "exact"}).pair.greedy_id_only && parse({"--profile", "exact"}).pair_decode_batch,
              "EXACT keeps both exact schedules and both off switches");
    }
    // The prefill tiles on the served routes. They are FAST / TURBO cells, and the shared ladder rule keeps them off
    // until a timing receipt covers the regime: the served default reports the incumbent prefill and names the three
    // declines. The benchmark opt-in runs them on the pair; one node with resident reuse or sessions keeps exact rows.
    {
        const auto parse = [](std::vector<std::string> args) { return e::parse_options(args); };
        const auto tiles = [](const e::Options& o) {
            return std::array{o.pair.decoded_tile, o.pair.prompt_e4m3_f16, o.pair.index_bf16};
        };
        const auto on = std::array{true, true, true}, off = std::array{false, false, false};
        for (const auto& args : {std::vector<std::string>{}, std::vector<std::string>{"--profile", "turbo"}}) {
            const auto served = parse(args);
            const auto config = e::effective_config(served).dump();
            check(tiles(served) == off && pr::prompt_program(served.pair) == 0U && !served.pair.approximate_prefill() &&
                      contains(config, "\"decoded_tile\":false") && contains(config, "\"prompt_e4m3_f16\":false") &&
                      contains(config, "\"index_bf16\":false") && contains(config, "unmeasured regime") &&
                      served.pair.product.declines().size() == 3U,
                  "without a timing receipt the served FAST / TURBO default keeps the incumbent prefill: " + config);
        }
        const auto bench = parse({"--allow-pending"});
        const auto bench_config = e::effective_config(bench).dump();
        check(tiles(bench) == on && pr::prompt_program(bench.pair) != 0U && contains(bench_config, "\"decoded_tile\":true") &&
                  contains(bench_config, "\"prompt_e4m3_f16\":true") && contains(bench_config, "\"index_bf16\":true"),
              "the benchmark opt-in runs the three prefill tiles on the layer pair: " + bench_config);
        const auto pair_exact = parse({"--profile", "exact", "--allow-pending"});
        const auto exact_config = e::effective_config(pair_exact).dump();
        check(tiles(pair_exact) == off && pr::prompt_program(pair_exact.pair) == 0U &&
                  contains(exact_config, "\"decoded_tile\":false") && contains(exact_config, "\"prompt_e4m3_f16\":false") &&
                  contains(exact_config, "\"index_bf16\":false") && contains(exact_config, "\"prefill_program\":\"0\""),
              "EXACT keeps the checkpoint-order prefill on the pair: " + exact_config);
        const auto pair_off = parse({"--allow-pending", "--decoded-tile", "0", "--prompt-e4m3-f16", "0", "--index-bf16", "0"});
        check(tiles(pair_off) == off && pr::prompt_program(pair_off.pair) == 0U && !pair_off.pair.approximate_prefill(),
              "the three off switches restore the incumbent FAST prefill");
        check(tiles(parse({"--allow-pending", "--decoded-tile", "0"})) == std::array{false, true, true} &&
                  contains(e::effective_config(parse({"--allow-pending", "--decoded-tile", "0"})).dump(), "\"index_bf16\":false"),
              "index_bf16 has no effect without the flash attend and is reported so");
        // The rot-lut route of the effective config: no pack requested, no I/O.
        check(contains(bench_config, "\"rot_lut\":{") && contains(bench_config, "\"requested\":false") &&
                  contains(e::rot_lut_status(bench, "").dump(), "\"status\":\"off\""),
              "the effective config reports the rot-lut route, off without a pack: " + bench_config);
        {
            namespace rot_family = strix::ernie::rot_lut_family;
            rot_family::Binding bound;
            bound.pack = std::make_shared<const strix::weight::LowbitPack>();
            bound.summary.tag = "rot-lut6-g32-v1@0123456789abcdef";
            bound.summary.first_gate = "fast";
            bound.stage_forms = rot_family::stage_bit(rot_family::Stage::head);
            bound.bound[static_cast<std::size_t>(rot_family::Stage::head)] = 1U;
            const auto layer = e::rot_lut_status(bench, "head.pack", &bound).dump();
            const auto node = e::rot_lut_status(parse({"--world", "1"}), "head.pack", &bound).dump();
            const auto tensor = e::rot_lut_status(parse({"--pair-layout", "tensor"}), "head.pack", &bound).dump();
            const auto exact = e::rot_lut_status(pair_exact, "head.pack", &bound).dump();
            check(contains(layer, "\"status\":\"bound\"") && contains(layer, "\"stage\":\"head\"") &&
                      contains(layer, "\"bound_rank\":1") && contains(layer, "\"pack\":\"head.pack\"") &&
                      contains(layer, "\"tag\":\"rot-lut6-g32-v1@0123456789abcdef\"") && contains(layer, "\"verified\":true") &&
                      contains(node, "\"bound_rank\":0") && contains(tensor, "\"status\":\"declined\"") &&
                      contains(exact, "\"status\":\"refused\""),
                  "a requested pack reports its stage and rank, the tensor pair's decline and the EXACT refusal: " + layer +
                      tensor + exact);
            bound.summary.first_gate = "turbo";
            check(contains(e::rot_lut_status(bench, "head.pack", &bound).dump(), "\"status\":\"refused\""),
                  "a 4-bit pack is refused under FAST");
            bound.summary.first_gate = "fast";
            bound.bound[static_cast<std::size_t>(rot_family::Stage::head)] = 0U;
            check(contains(e::rot_lut_status(bench, "dense.pack", &bound).dump(), "\"status\":\"declined\""),
                  "a pack without a consumed head never reports a bound head");
            check(contains(e::rot_lut_status(bench, (root / "missing.pack").string()).dump(), "\"status\":\"refused\"") &&
                      contains(e::rot_lut_status(bench, "").dump(), "\"tag\":null"),
                  "a missing pack is refused and an absent pack has no tag");
        }
        const auto one = parse({"--world", "1"});
        check(tiles(one) == off && e::prefix_cache_status(one).active &&
                  contains(e::effective_config(one).dump(), "\"prefix_cache\":true"),
              "one node keeps exact KV rows and resident reuse by default");
        const auto one_asked = parse({"--world", "1", "--decoded-tile", "1"});
        check(one_asked.pair.decoded_tile && !e::prefix_cache_status(one_asked).active &&
                  contains(e::prefix_cache_status(one_asked).reason, "approximate prefill"),
              "an explicit tile request on one node keeps its effect: reuse is reported off");
        bool refused = false;
        try { (void)parse({"--world", "1", "--decoded-tile", "1", "--session-cache-mb", "8"}); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "an explicit tile request cannot enter named exact-session retention");
        refused = false;
        try { (void)parse({"--profile", "exact", "--index-bf16", "1"}); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "EXACT refuses the BF16 index scores");
    }
    // The served pair layout: the layer pair is the default; tensor is one lane on both ranks, by option.
    {
        const auto parse = [](std::vector<std::string> args) { return e::parse_options(args); };
        const auto layout = [](const e::Options& o) {
            const auto config = e::effective_config(o).dump();
            return contains(config, "\"pair_layout\":{\"value\":\"tensor\"") ? std::string("tensor")
                 : contains(config, "\"pair_layout\":{\"value\":\"layer-cut\"") ? std::string("layer-cut")
                 : contains(config, "\"pair_layout\":{\"value\":\"one-node\"") ? std::string("one-node") : config;
        };
        const auto served = parse({});
        check(!served.tensor_pair && served.pair_layout == "layer-cut" && served.slots == e::kCohortSlots &&
                  layout(served) == "layer-cut" && std::string_view(e::tensor_pair_refusal(served)) == "serves one lane (--slots 1)",
              "the served default is the layer pair with its resident lanes: " + layout(served));
        for (const auto& args : {std::vector<std::string>{"--pair-layout", "tensor"}, std::vector<std::string>{"--tp"},
                                 std::vector<std::string>{"--pair-layout", "tensor", "--slots", "1", "--rank", "1"},
                                 std::vector<std::string>{"--tp", "--profile", "exact"},
                                 std::vector<std::string>{"--tp", "--prompt-e4m3-f16", "1"}}) {
            const auto tp = parse(args);
            check(tp.tensor_pair && tp.slots == 1U && !tp.pair_decode_batch && !tp.lane_speculation &&
                      layout(tp) == "tensor" && e::tensor_pair_refusal(tp) == nullptr && !e::prefix_cache_status(tp).active,
                  "--pair-layout tensor serves one lane on both ranks: " + layout(tp));
        }
        check(!parse({"--tp", "--layer-cut"}).tensor_pair && parse({"--layer-cut", "--tp"}).tensor_pair,
              "the native rank's spellings are accepted; the last one wins");
        const auto one_lane = parse({"--pair-layout", "auto", "--slots", "1"});
        const auto lanes = parse({"--pair-layout", "auto"});
        const auto windows = parse({"--pair-layout", "auto", "--slots", "1", "--prefill-window", "1024"});
        const auto tiles = parse({"--pair-layout", "auto", "--slots", "1", "--decoded-tile", "1"});
        check(one_lane.tensor_pair && layout(one_lane) == "tensor" && !lanes.tensor_pair && lanes.slots == e::kCohortSlots &&
                  layout(lanes) == "layer-cut" && !windows.tensor_pair && !tiles.tensor_pair && tiles.pair.decoded_tile,
              "auto takes the tensor pair with one lane and TP-compatible options, and keeps the lanes otherwise");
        check(!parse({"--pair-layout", "auto", "--world", "1"}).tensor_pair &&
                  layout(parse({"--pair-layout", "auto", "--world", "1"})) == "one-node", "one node has no pair layout");
        for (const auto& args : {std::vector<std::string>{"--tp", "--slots", "2"}, std::vector<std::string>{"--tp", "--world", "1"},
                                 std::vector<std::string>{"--tp", "--decoded-tile", "1"},
                                 std::vector<std::string>{"--tp", "--prefill-window", "1024"},
                                 std::vector<std::string>{"--tp", "--pair-decode-batch", "on"},
                                 std::vector<std::string>{"--pair-layout", "rows"}, std::vector<std::string>{"--pair-layout"}}) {
            bool refused = false;
            try { (void)parse(args); } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "a tensor launch the pair cannot serve is refused: " + args.back());
        }
        check(contains(e::usage(), "--pair-layout layer-cut|tensor|auto"), "the usage names the layout option");
    }
    const auto packed = e::parse_options(std::vector<std::string>{
        "--rank", "0", "--slots", "8", "--pair-decode-batch", "on", "--prompt-u32", "prompt.u32"});
    check(packed.pair_decode_batch && packed.slots == 8U && packed.prompt_u32 == "prompt.u32",
          "raw CLI can use the packed pair plan");
    check(packed.pair_decode_shape == "grouped" &&
              contains(e::effective_config(packed).dump(), "\"pair_decode_shape\":\"grouped\""),
          "the packed round is the default decode shape");
    const auto rotated = e::parse_options(std::vector<std::string>{
        "--rank", "0", "--slots", "8", "--pair-decode-batch", "on", "--pair-decode-shape", "auto"});
    check(rotated.pair_decode_shape == "auto" &&
              contains(e::effective_config(rotated).dump(), "\"pair_decode_shape\":\"auto\""),
          "the measured cohort rotation is an explicit decode shape");
    for (const auto& args : std::vector<std::vector<std::string>>{{"--world", "1", "--pair-decode-batch", "on"},
                {"--slots", "1", "--pair-decode-batch", "on"}, {"--pair-decode-batch", "invalid"},
                {"--slots", "1", "--pair-decode-shape", "rotated"}, {"--world", "1", "--pair-decode-shape", "auto"},
                {"--pair-decode-batch", "off", "--pair-decode-shape", "rotated"},
                {"--pair-decode-batch", "on", "--pair-decode-shape", "lanes"}}) {
        bool refused = false;
        try { (void)e::parse_options(args); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "reject incompatible packed pair geometry");
    }
    const auto help = invoke({"serve", "--registry-root", r, "--model", model, "--", "--help"}, host);
    check(help.code == 0 && help.out == e::usage(), "family --help");
    const auto bad = invoke({"serve", "--registry-root", r, "--model", model, "--", "--bogus"}, host);
    check(bad.code == 2 && contains(bad.error, "unknown ernie option: --bogus"), "bad option: " + bad.error);
    const auto badrank = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "2"}, host);
    check(badrank.code == 2 && contains(badrank.error, "--rank must be 0 or 1"), "bad rank: " + badrank.error);
    const auto norank = invoke({"serve", "--registry-root", r, "--model", model, "--", "--model", "/rank0"}, host);
    check(norank.code == 2 && contains(norank.error, "--rank 0|1 is required"), "serve without rank: " + norank.error);
    const auto nodevice = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "0", "--model", "/rank0"}, host);
    check(nodevice.code == 2 && contains(nodevice.error, "device binding"), "serve without device binding: " + nodevice.error);

    const auto local = invoke({"serve", "--registry-root", r, "--model", model, "--",
                               "--world", "1", "--slots", "8", "--prefix-cache", "off", "--print-effective-config"}, host);
    check(local.code == 0 && contains(local.out, "\"world\":1") && contains(local.out, "\"http_slots\":{\"value\":8") &&
          contains(local.out, "\"prefix_cache\":false") && contains(local.out, "\"rank\":{\"value\":0"),
          "local HTTP route resolves rank and slots: " + local.out + local.error);
    check(contains(local.out, "\"prefix_cache_reason\":\"off (--prefix-cache off)\"") &&
          contains(local.out, "\"prefix_cache_requested\":{\"value\":false,\"origin\":\"cli\"}"),
          "an operator's --prefix-cache off is reported as such: " + local.out);
    // The layer pair keeps each lane's rows on both ranks (CohortOp::resume): --prefix-cache on (the default) is active
    // there with no startup line; the tensor layout and approximate prefill keep nothing and name why.
    const auto pair_cache = invoke({"serve", "--registry-root", r, "--model", model, "--", "--print-effective-config"}, host);
    check(pair_cache.code == 0 && contains(pair_cache.out, "\"world\":2") && contains(pair_cache.out, "\"prefix_cache\":true") &&
          contains(pair_cache.out, "\"prefix_cache_reason\":\"on (layer pair") &&
          contains(pair_cache.out, "\"prefix_cache_requested\":{\"value\":true,\"origin\":\"builtin\"}"),
          "the pair reports prefix_cache on: " + pair_cache.out + pair_cache.error);
    {
        const auto pair_default = e::parse_options(std::vector<std::string>{});
        const auto pair_on = e::parse_options(std::vector<std::string>{"--world", "2", "--prefix-cache", "on"});
        const auto pair_off = e::parse_options(std::vector<std::string>{"--world", "2", "--prefix-cache", "off"});
        const auto pair_tp = e::parse_options(std::vector<std::string>{"--world", "2", "--tp"});
        const auto one = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "exact"});
        const auto status = e::prefix_cache_status(pair_on);
        check(status.active && !status.ignored && contains(status.reason, "on (layer pair"), "the layer pair honours --prefix-cache on");
        check(e::prefix_cache_status(pair_default).active && e::prefix_cache_notice(pair_default).empty() &&
              e::prefix_cache_notice(pair_on).empty(), "an active pair prefix cache gets no startup line");
        check(contains(e::effective_config(pair_default).dump(), "\"lever\":\"prefix_cache\"") &&
              !contains(e::effective_config(pair_default).dump(), "per-request reset"),
              "the pair's serve-only levers name the prefix cache instead of a per-request reset");
        const auto tp = e::prefix_cache_status(pair_tp);
        check(!tp.active && tp.ignored && contains(tp.reason, "off (tensor layout)") &&
              contains(e::prefix_cache_notice(pair_tp), "ernie: prefix_cache off (tensor layout)"),
              "the tensor-parallel pair keeps nothing and names why");
        check(e::prefix_cache_notice(pair_off).empty() && !e::prefix_cache_status(pair_off).ignored &&
              contains(e::effective_config(pair_off).dump(), "\"prefix_cache_reason\":\"off (--prefix-cache off)\"") &&
              contains(e::effective_config(pair_off).dump(), "per-request reset"),
              "--prefix-cache off on the pair is the operator's choice: no line, per-request reset");
        check(e::prefix_cache_status(one).active && e::prefix_cache_notice(one).empty() &&
              contains(e::effective_config(one).dump(), "\"prefix_cache\":true") &&
              contains(e::effective_config(one).dump(), "\"prefix_cache_reason\":\"on\""), "one node keeps reuse on, no line");
        const auto caps = e::prefix_cache_capability(pair_on).dump();
        check(contains(caps, "{\"active\":true,\"reason\":\"on (layer pair"), "capabilities name the active pair cache: " + caps);
        check(contains(e::prefix_cache_capability(pair_tp).dump(), "{\"active\":false,\"reason\":\"off (tensor layout)"),
              "capabilities name the inactive tensor-pair cache");
        check(contains(e::prefix_cache_capability(one).dump(), "{\"active\":true,\"reason\":\"on\"}"), "capabilities name the active one");
    }
    const auto native_kv = invoke({"serve", "--registry-root", r, "--model", model, "--",
                                   "--profile", "fast", "--kv=bf16", "--print-effective-config"}, host);
    check(native_kv.code == 0 && contains(native_kv.out, "\"kv\":{\"precision\":\"bf16\",\"native\":\"bf16\",\"source\":\"explicit\"") &&
          contains(native_kv.out, "\"tier\":\"fast\""), "serve reports the explicit native KV at the resolved tier");
    const auto pending_kv = invoke({"serve", "--registry-root", r, "--model", model, "--",
                                    "--profile", "turbo", "--kv", "int8", "--print-effective-config"}, host);
    check(pending_kv.code == 2 && contains(pending_kv.error, "contract") && contains(pending_kv.error, "\"precision\":\"bf16\""),
          "serve refuses compact contract-only KV with the native receipt");
    const auto fp8 = invoke({"serve", "--registry-root", r, "--model", model, "--",
                             "--profile", "turbo", "--kv", "fp8", "--print-effective-config"}, host);
    check(fp8.code == 2 && contains(fp8.error, "no fp8 KV path") && contains(fp8.error, "\"precision\":\"bf16\""),
          "TURBO refuses FP8 KV until the device can execute it and reports BF16");
    const auto badlocal = invoke({"serve", "--registry-root", r, "--model", model, "--", "--world", "1", "--rank", "1"}, host);
    check(badlocal.code == 2 && contains(badlocal.error, "--world 1 needs rank 0"), "one node refuses a follower rank");

    // ONE RESOLVER: the native rank's parse and the service's family arguments end with the same Settings and bytes.
    for (const auto& args : std::vector<std::vector<std::string>>{
             {}, {"--rank", "1", "--model", "/m", "--port", "5000", "--ctx", "100", "--max-tokens", "8"},
             {"--max-tokens", "8", "--ctx", "100", "--port", "5000", "--model", "/m", "--rank", "1", "--draft", "off"},
             {"--profile", "exact", "--hca-group-sweep", "1", "--compact-head", "1"},
             {"--compact-head", "1", "--hca-group-sweep", "0"},
             {"--draft", "auto"}, {"--profile=fast", "--prefill-window", "1024", "--draft-depth", "2",
                                  "--greedy-id-only", "1"}, {"--profile", "turbo", "--expert-pack", "x.pack"}}) {
        const auto o = e::parse_options(args);
        pr::Settings native;
        auto native_args = args;
        pr::resolve_profile(native_args, native);
        std::vector<std::string> rest;
        for (std::size_t i = 0; i < native_args.size(); ++i)
            if (!pr::take_pair_option(native_args, i, native)) { rest.push_back(native_args[i]); ++i; }  // --max-tokens N: serve-only
        check(native.rank == o.pair.rank && native.model == o.pair.model && native.port == o.pair.port &&
                  native.context == o.pair.context && native.draft == o.pair.draft &&
                  native.draft_given == o.pair.draft_given && native.expert_pack == o.pair.expert_pack &&
                  native.schedule.hca_group_sweep == o.pair.schedule.hca_group_sweep &&
                  native.schedule.compact_head == o.pair.schedule.compact_head &&
                  native.product.json() == o.pair.product.json(), "native rank parser = service parser (Settings)");
        const auto cli = e::effective_config(o).dump() + "\n";
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", model, "--"};
        argv.insert(argv.end(), args.begin(), args.end());
        argv.emplace_back("--print-effective-config");
        const auto served = invoke(argv, host);
        check(served.code == 0 && served.out == cli, "CLI = serve effective config: " + served.out + " vs " + cli);
    }

    // The follower role: the shell runs the loader's follow loop with the parsed options and returns its result.
    e::Options seen;
    unsigned loads = 0;
    sv::ServiceFactories fake;
    e::install_session_service(fake, [&](const e::Options& o, const strix::TokenSamplerOptions&) {
        seen = o;
        ++loads;
        e::SessionAssets assets;
        if (o.pair.rank == 1U) assets.follow = [] { return 7; };
        return assets;
    });
    const auto follower = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "1", "--model", "/rank1", "--port", "5001"}, fake);
    check(follower.code == 7 && loads == 1 && seen.pair.rank == 1U && seen.pair.model == "/rank1" && seen.pair.port == 5001,
          "follower role runs the follow loop: " + std::to_string(follower.code) + follower.error);
    const auto leader = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "0", "--model", "/rank0"}, fake);
    check(leader.code == 2 && contains(leader.error, "incomplete ERNIE serve assets") && seen.pair.rank == 0U,
          "leader without engine refused: " + leader.error);
    check(e::tokenizer_path(seen) == "/rank0/tokenizer.json", "tokenizer defaults to the rank copy");
}

// Host stand-in for pair::PairSlot: the greedy id of a row is a hash of the lane's committed context; windows stage and
// commit like the verify protocol (keep rows, rewind the rest). Counts the windows so the test sees speculation run.
class FakeSlot {
public:
    static std::uint32_t next(std::span<const std::uint32_t> context) {
        std::uint32_t v = 7;
        for (const auto id : context) v = (v * 31U + id) % 11U;  // small vocabulary: lookups find repeats
        return v;
    }
    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return pr::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return pr::kVerifyRows; }
    [[nodiscard]] bool model_ready() const { return false; }
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return 11U; }
    void read_slot_logits(std::uint32_t, std::span<float> out) const {
        if (!scores) throw std::logic_error("read without scores");
        if (fail_after == score_reads) throw std::runtime_error("follower score link closed");
        if (finite_rows) {
            std::ranges::fill(out, -4.0F);
            out[score_id] = 3.0F;
            out[2U] = 2.0F;
            return;
        }
        std::ranges::fill(out, -1.0F);
        out[score_id] = peak;
        ++score_reads;
    }
    void bind_slot(std::uint32_t, std::uint64_t, std::span<const std::uint32_t> traits) {
        check(traits.size() == 1U, "resident request score trait");
        scores = traits.front() != 0U;
        score_bindings.push_back(traits.front());
        score_traits.push_back(traits.front());
    }
    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("prompt in one call");
        context.assign(prompt.begin(), prompt.end());
        ++prefills;
        score_id = finite_rows ? (prompt.front() == 0U ? 1U : 3U) : next(context);
        return score_id;
    }
    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        auto c = context;
        for (std::size_t r = 0; r < ids.size(); ++r) {
            c.push_back(ids[r]);
            top[r] = finite_rows ? score_id : next(c);
        }
        score_id = top.back();
        if (ids.size() > 1U) ++windows;
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        context.insert(context.end(), ids.begin(), ids.begin() + keep);
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        stage_slot_window(0U, ids, top);
        commit_slot_window(0U, ids, 1U);
    }
    void release_slot(std::uint32_t) { context.clear(); }
    void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>& out) { out.clear(); }
    std::vector<std::uint32_t> context;
    std::vector<std::uint32_t> score_bindings;
    bool finite_rows = false;
    std::vector<std::uint32_t> score_traits;
    mutable unsigned score_reads = 0;
    std::optional<unsigned> fail_after;
    float peak = 100.0F;
    bool scores = false;
    std::uint32_t score_id = 0;
    unsigned prefills = 0, windows = 0;
};

std::unique_ptr<sv::FixedKvCohort<FakeSlot>> fake_backend(FakeSlot*& slot, const std::string& mode, std::uint32_t context) {
    auto owned = std::make_unique<FakeSlot>();
    slot = owned.get();
    auto backend = std::make_unique<sv::FixedKvCohort<FakeSlot>>(std::move(owned), context, pr::kVerifyRows, 1U);
    backend->bind_lanes(std::make_unique<pr::PairDraft<FakeSlot>>(*slot, mode));
    return backend;
}

// The command line path: pair::generate's decoder over the same backend shape and the same resolver.
std::vector<std::uint32_t> cli_ids(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string& mode,
                                   std::uint32_t context) {
    FakeSlot* slot = nullptr;
    auto backend = fake_backend(slot, mode, context);
    sv::CohortDecoder decoder(*backend, pr::cohort_config(context, mode));
    sv::CohortRequest run;
    run.prompt = prompt;
    run.max_tokens = max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(prompt.size());
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    decoder.run();
    auto results = decoder.take_finished();
    check(results.size() == 1U && results[0].error.empty(), "cli path finished");
    return results.empty() ? std::vector<std::uint32_t>{} : results[0].ids;
}

std::vector<std::uint32_t> served_ids(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string& mode,
                                      std::uint32_t context, unsigned& windows, std::uint32_t depth) {
    FakeSlot* slot = nullptr;
    e::LeaderAssets assets;
    assets.backend = fake_backend(slot, mode, context);
    assets.config = pr::cohort_config(context, mode, depth);
    assets.greedy_id_only = true;
    e::CohortOwner owner(assets);
    std::vector<std::vector<std::uint32_t>> all;
    // The same resident lane must select scores for a sampled request and return to ID-only for the next greedy one.
    for (int request = 0; request < 3; ++request) {
        sv::GenerationJob job;
        job.prompt = prompt;
        job.max_tokens = max_tokens;
        if (request == 1) job.sampling.temperature = 1.0;
        auto ticket = owner.queue().submit(job);
        check(bool(ticket), "queue admits the request");
        if (!ticket) return {};
        for (unsigned step = 0; step < 10000U; ++step) {
            const auto q = owner.queue().snapshot();
            if (q.running == 0 && q.queued == 0) break;
            owner.session().runtime().step(false);
        }
        bool done = false;
        auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
        check(done && ticket->error().empty(), "served request finished: " + ticket->error());
        all.push_back(std::move(ids));
    }
    check(all.size() == 3U && all[0] == all[1] && all[0] == all[2], "resident lane preserves all ids across score policies");
    check(slot->score_bindings == std::vector<std::uint32_t>{0U, 2U, 0U}, "greedy, sampled, greedy score requests");
    windows = slot->windows;
    return all.empty() ? std::vector<std::uint32_t>{} : all[0];
}

void score_demand() {
    using Ids = std::vector<std::uint32_t>;
    struct Case {
        sv::LogitTransform policy;
        Ids prompt, expected;
        bool sample = false;
    };
    const Case presence{{1.5, 0, 1, {}}, {0, 2}, {1, 2, 1, 1, 1}};
    const Case frequency{{0, 0.6, 1, {}}, {0, 2}, {1, 1, 2, 1, 2, 1}};
    const Case repetition{{0, 0, 2, {}}, {0, 1}, {2, 1, 1, 1}};
    // Avoid GCC 13's maybe-uninitialized diagnostic for the nested vector aggregate.
    const auto biased = [](unsigned id, double value) {
        sv::LogitTransform policy{};
        policy.bias.emplace_back(id, value);
        return policy;
    };
    const Case bias{biased(2U, 1.5), {0, 2}, {2, 2, 2}};
    const Case plain{{}, {0, 2}, {1, 1, 1}};
    const Case scored{{}, {3, 1}, {3, 3}, true};
    // An old scored row has its peak on 3. Biasing 1 by 0.5 selects 1
    // only on the fresh row, and biasing 2 by 1.5 flips its raw winner.
    const Case fresh{biased(1U, 0.5), {0, 2}, {1}};
    const Case sampled_bias{bias.policy, bias.prompt, bias.expected, true};
    const auto run = [&](std::initializer_list<Case> cases, bool ids_only) {
        FakeSlot* slot = nullptr;
        e::LeaderAssets assets;
        assets.backend = fake_backend(slot, "off", 4096U);
        assets.config = pr::cohort_config(4096U, "off", 0U);
        assets.greedy_id_only = ids_only;
        assets.arrival_gather = {};
        slot->finite_rows = true;
        e::CohortOwner owner(assets);
        Ids bindings;
        for (const auto& test : cases) {
            sv::GenerationJob job;
            job.prompt = test.prompt;
            job.max_tokens = static_cast<std::uint32_t>(test.expected.size());
            if (test.sample) {
                job.sampling.temperature = 0.5;
                job.sampling.top_k = 1U;
                job.sampling.seeded = true;
            }
            if (test.policy.active()) {
                auto spec = std::make_shared<sv::ConstraintSpec>();
                spec->transform = test.policy;
                spec->prompt_ids = job.prompt;
                job.constraint = std::move(spec);
            }
            bindings.push_back(test.policy.active() ? 1U : test.sample ? 2U : ids_only ? 0U : 1U);
            auto ticket = owner.queue().submit(job);
            if (!ticket) throw std::runtime_error("score policy request refused");
            for (unsigned step = 0; step < 100U; ++step) {
                const auto q = owner.queue().snapshot();
                if (!q.running && !q.queued) break;
                owner.session().runtime().step(false);
            }
            bool done = false;
            const auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
            check(done && ticket->error().empty() && ids == test.expected, "complete full-row selection oracle");
            const auto verdict = ticket->stats().constraint;
            check(test.policy.active() ? (verdict && verdict->profile_rows == ids.size()) : !verdict,
                  "one committed decision per transformed token");
        }
        check(slot->score_bindings == bindings, "consumer finalized before binding each reused slot");
    };
    for (const auto& cold : {presence, frequency, repetition, bias}) run({cold, plain}, true);
    for (const bool ids_only : {true, false}) {
        run({scored, bias, plain, scored, fresh, sampled_bias, plain}, ids_only);
        run({plain, bias, scored, plain}, ids_only);
    }
}

void session_witness(const std::filesystem::path& root) {
    sv::CohortCliResult result;
    result.suffix_ids = {1U, 2U};
    result.restored = pr::kPoolRows;
    check(!result.suffix_matches_after_restore(pr::kPoolRows), "uncontrolled session is not an identity witness");
    result.control_ids = result.suffix_ids;
    check(result.suffix_matches_after_restore(pr::kPoolRows), "aligned hit with a complete matching control");
    for (const auto rows : {0U, 1U}) {
        result.restored = rows;
        check(!result.suffix_matches_after_restore(pr::kPoolRows), "miss or unaligned reuse cannot certify a hit");
    }
    const auto model = root / "state-model";
    std::filesystem::create_directories(model);
    write(model / "weights", "first");
    auto options = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "exact", "--session-cache-mb", "8",
                                                            "--model", model.string()});
    const auto original = e::local_state_identity(options, {});
    write(model / "weights", "updated");
    const auto replacement = e::local_state_identity(options, {});
    check(original != replacement, "changed checkpoint at the same path invalidates the saved turn");
    options.pair.expert_pack = (root / "experts").string();
    write(options.pair.expert_pack, "a");
    const auto packed = e::local_state_identity(options, {});
    write(options.pair.expert_pack, "bb");
    check(packed != replacement && packed != e::local_state_identity(options, {}) &&
          packed != e::local_state_identity(options, "changed"), "a changed pack invalidates the saved turn");
}

void served_score_demand() {
    FakeSlot* slot = nullptr;
    e::LeaderAssets assets;
    assets.backend = fake_backend(slot, "off", 64U);
    assets.config = pr::cohort_config(64U, "off");
    unsigned aborts = 0;
    assets.abort = [&aborts] { ++aborts; };
    slot->peak = 0.0F;
    e::CohortOwner owner(assets);
    const auto run = [&](sv::LogitTransform transform, double temperature = 0.0) {
        sv::GenerationJob job;
        job.prompt = {1U, 2U};
        job.max_tokens = 3U;
        job.sampling.temperature = temperature;
        job.sampling.seed = 17U;
        if (transform.active()) {
            auto spec = std::make_shared<sv::ConstraintSpec>();
            spec->transform = std::move(transform);
            spec->prompt_ids = job.prompt;
            job.constraint = std::move(spec);
        }
        auto ticket = owner.queue().submit(job);
        if (!ticket) throw std::runtime_error("score policy request refused");
        for (unsigned step = 0; step < 100U; ++step) {
            const auto state = owner.queue().snapshot();
            if (!state.running && !state.queued) break;
            owner.session().runtime().step(false);
        }
        bool done = false;
        auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
        if (slot->fail_after)
            check(done && contains(ticket->error(), "follower score link closed"), "missing scores fail the request");
        else check(done && ticket->error().empty(), "score policy request: " + ticket->error());
        return ids;
    };
    const auto neutral = run({});
    check(neutral == std::vector<std::uint32_t>{6, 5, 6} && slot->score_reads == 0U,
          "neutral greedy uses only the follower's IDs");
    sv::LogitTransform bias;
    bias.bias = {{9U, 100.0}};
    const std::vector<std::uint32_t> forced{9U, 9U, 9U};
    check(run(bias) == forced && slot->score_reads == 3U, "greedy bias reads prompt and decode scores");
    sv::LogitTransform penalty;
    penalty.presence = 2.0;
    check(run(penalty) == std::vector<std::uint32_t>{6, 5, 0} && slot->score_reads == 6U,
          "presence changes the first repeated ID on the third row");
    check(run(bias, 0.5) == forced && slot->score_reads == 9U, "sampled transform keeps its score policy");
    check(run({}) == neutral && slot->score_reads == 9U, "the next request returns to ID-only traffic");
    // A sampled transform is executed by the session on the full row: it binds as a score consumer (trait 1).
    check(slot->score_traits == std::vector<std::uint32_t>{0, 1, 1, 1, 0}, "ERNIE score demand before lane binding");
    check(aborts == 0U, "healthy score and ID traffic leaves the pair open");
    slot->fail_after = slot->score_reads + 1U;
    check(run(bias) == std::vector<std::uint32_t>{9U} && aborts == 1U,
          "a failed follower aborts the pair without publishing the unscored row");
}

void prefill_identity_binding() {
    namespace env = strix::env_arms;
    const auto arms = env::parse("iu4:STRIX_ERNIE_PREFILL_IU4_LAYER=2");
    env::apply(arms, arms.arms.front());

    std::vector<std::string> flags{"--profile", "fast"};
    pr::Settings native;
    pr::resolve_profile(flags, native);
    pr::resolve_prefill_iu4(native);
    const auto fast = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "fast", "--prefix-cache", "on"});
    const auto program = pr::prompt_program(native);
    check(native.prefill_iu4.gate_up_on(2U) && program != 0U && program == pr::prompt_program(fast.pair) &&
          pr::profile_json(native) == pr::profile_json(fast.pair) &&
          contains(e::effective_config(fast).dump(), "\"prefill_program\":\"" + std::to_string(program) + "\""),
          "rank and HTTP resolve and report the same W4A4 masks and program");
    check(contains(e::effective_config(fast).dump(), "\"prefix_cache\":false"),
          "W4A4 disables reuse from exact prefixes");
    check(contains(e::effective_config(fast).dump(), "\"prefix_cache_reason\":\"off (approximate prefill)") &&
          contains(e::prefix_cache_notice(fast), "warning: --prefix-cache on has no effect"),
          "W4A4 names why reuse is off");

    bool refused = false;
    try {
        (void)e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "fast", "--session-cache-mb", "8"});
    } catch (const std::invalid_argument& ex) {
        refused = contains(ex.what(), "requires exact KV rows");
    }
    check(refused, "W4A4 cannot enter named exact-session retention");
    const auto exact = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "exact",
                                                                "--prefix-cache", "on", "--session-cache-mb", "8"});
    check(pr::prompt_program(exact.pair) == 0U && !exact.pair.prefill_iu4.any() &&
          contains(e::effective_config(exact).dump(), "\"prefix_cache\":true"),
          "EXACT keeps the incumbent prompt program and cache eligibility under the same override");
    env::restore(arms);
}

void mixed_round_binding() {
    namespace env = strix::env_arms;
    auto& declines = strix::profile::process_declines();
    const auto arms = env::parse("off:STRIX_SERVE_MIXED_ROUNDS=0+STRIX_SERVE_MIXED_ROW_COST=0+"
        "STRIX_ERNIE_ROUND_PROPOSER=0;on:STRIX_SERVE_MIXED_ROUNDS=1+STRIX_SERVE_MIXED_ROW_COST=1+"
        "STRIX_ERNIE_ROUND_PROPOSER=1;family:STRIX_ERNIE_LANE_SPEC=0+STRIX_SERVE_LANE_SPEC_MAX_LIVE=4");
    env::apply(arms, arms.arms[2]);
    for (std::size_t i = 0; i < 3U; ++i) env::set_env(arms.arms[0].kv[i].first, std::nullopt);
    const std::vector<std::string> args{"--slots", "8", "--draft", "auto"};
    const auto baseline = e::effective_config(e::parse_options(args)).dump();
    env::apply(arms, arms.arms[0]);
    check(e::effective_config(e::parse_options(args)).dump() == baseline,
          "mixed rounds off has byte-identical ERNIE config");
    env::apply(arms, arms.arms[1]);
    for (const auto world : {1U, 2U}) {
        auto launch = args;
        launch.insert(launch.end(), {"--world", std::to_string(world)});
        const auto options = e::parse_options(launch);
        auto config = pr::cohort_config(options.pair.context, "auto", 3U, options.slots, options.lane_speculation);
        declines.clear();
        const bool batch = sv::bind_served_mixed_rounds(config, options.mixed_rounds, options.slots, world == 1U,
            nullptr, world == 1U ? "dspark-serial-proposal-executor" : "dspark-serial-pair-proposal-executor");
        check(options.lane_speculation && config.lane_speculation.batch_verify && !batch &&
                  sv::max_draft_for_live(config, 4U) == 3U && sv::max_draft_for_live(config, 5U) == 0U,
              "mixed verify admits four live lanes and refuses a nonexistent DSpark proposal batch");
        check(config.price_mixed_rows == (world == 2U), "EXACT refuses measured row prices and FAST admits them");
        const auto rows = declines.snapshot();
        check(rows.size() == (world == 1U ? 2U : 1U) && rows.back().lever == "STRIX_ERNIE_ROUND_PROPOSER",
              "unsupported requests publish their decline");
    }
    env::restore(arms);
    declines.clear();
}

// draft_lanes (STRIX_ERNIE_DSPARK_LANES): on by default inside the opt-in lane speculation route with two or more slots
// and the DSpark arm, on both worlds; off with the switch, without lane speculation, with one slot, with lookup or no
// drafting; declined by name where the decoded tile changes the rows of a lane pass.
void draft_lanes_binding() {
    namespace env = strix::env_arms;
    auto& declines = strix::profile::process_declines();
    const auto arms = env::parse("on:STRIX_SERVE_MIXED_ROUNDS=+STRIX_ERNIE_LANE_SPEC=1+STRIX_ERNIE_DSPARK_LANES=1;"
                                 "off:STRIX_SERVE_MIXED_ROUNDS=+STRIX_ERNIE_LANE_SPEC=1+STRIX_ERNIE_DSPARK_LANES=0;"
                                 "family:STRIX_SERVE_MIXED_ROUNDS=+STRIX_ERNIE_LANE_SPEC=0+STRIX_ERNIE_DSPARK_LANES=1");
    const auto parse = [](std::vector<std::string> args) { return e::parse_options(args); };
    const auto lane_declines = [&] {
        const auto rows = declines.snapshot();
        return std::ranges::count_if(rows, [](const auto& row) { return row.lever == "STRIX_ERNIE_DSPARK_LANES"; });
    };
    env::apply(arms, arms.arms[0]);
    declines.clear();
    for (const auto* world : {"1", "2"}) {
        for (const auto* slots : {"2", "4", "8"}) {
            for (const auto* draft : {"auto", "dspark"}) {
                const auto o = parse({"--world", world, "--slots", slots, "--draft", draft});
                const auto config = e::effective_config(o).dump();
                check(o.lane_speculation && o.draft_lanes && contains(config, "\"draft_lanes\":true"),
                      std::string("LANE_SPEC=1 drafts the lanes together at world ") + world + " C" + slots + ": " + config);
            }
        }
    }
    check(!parse({"--slots", "1", "--draft", "auto"}).draft_lanes, "one slot has no lane pass");
    check(!parse({"--slots", "4", "--draft", "lookup"}).draft_lanes, "lookup drafting has no lane pass");
    check(!parse({"--slots", "4", "--draft", "off"}).draft_lanes, "--draft off has no lane pass");
    check(lane_declines() == 0, "the admitted launches publish no draft_lanes decline");
    const auto tiled = parse({"--world", "2", "--slots", "4", "--draft", "auto", "--allow-pending"});
    check(tiled.pair.decoded_tile && tiled.lane_speculation && !tiled.draft_lanes && lane_declines() == 1,
          "the decoded tile declines draft_lanes by name");
    declines.clear();
    check(parse({"--world", "2", "--slots", "4", "--draft", "auto", "--allow-pending", "--decoded-tile", "0"}).draft_lanes,
          "without the decoded tile the benchmark opt-in keeps draft_lanes");
    env::apply(arms, arms.arms[1]);
    const auto off = parse({"--slots", "4", "--draft", "auto"});
    check(off.lane_speculation && !off.draft_lanes && contains(e::effective_config(off).dump(), "\"draft_lanes\":false"),
          "STRIX_ERNIE_DSPARK_LANES=0 keeps one drafter pass per lane");
    env::apply(arms, arms.arms[2]);
    const auto family = parse({"--slots", "4", "--draft", "auto"});
    check(!family.lane_speculation && !family.draft_lanes, "without LANE_SPEC no round drafts its lanes together");
    check(lane_declines() == 0, "off switches publish no draft_lanes decline");
    env::restore(arms);
    declines.clear();
}

// Host stand-in for the resident pair lanes (ResidentSlots): every lane keeps its own committed context and a decode
// round packs one row per live lane (decode_slots), like the packed pair round. Records the widest round it saw.
class LaneFake {
public:
    explicit LaneFake(std::uint32_t lanes) : contexts(lanes) {}
    void allocate_slots(std::uint32_t lanes) { check(lanes == contexts.size(), "lane fake: inconsistent slot plan"); }
    [[nodiscard]] std::uint32_t max_slot_window() const { return pr::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return pr::kVerifyRows; }
    [[nodiscard]] bool model_ready() const { return false; }
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return 11U; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        std::ranges::fill(out, -1.0F);
        out[rows.at(row)] = 100.0F;
    }
    void bind_slot(std::uint32_t, std::uint64_t, std::span<const std::uint32_t>) {}
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("prompt in one call");
        contexts.at(lane).assign(prompt.begin(), prompt.end());
        rows.assign(1U, FakeSlot::next(contexts.at(lane)));
        return rows.front();
    }
    void stage_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        auto c = contexts.at(lane);
        for (std::size_t r = 0; r < ids.size(); ++r) {
            c.push_back(ids[r]);
            top[r] = FakeSlot::next(c);
        }
        rows.assign(1U, top.back());
    }
    void commit_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        contexts.at(lane).insert(contexts.at(lane).end(), ids.begin(), ids.begin() + keep);
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        widest = std::max(widest, lanes.size());
        round_widths.push_back(lanes.size());
        rows.clear();
        for (std::size_t r = 0; r < lanes.size(); ++r) {
            auto& c = contexts.at(lanes[r]);
            c.push_back(ids[r]);
            top[r] = FakeSlot::next(c);
            rows.push_back(top[r]);
        }
    }
    void release_slot(std::uint32_t lane) { contexts.at(lane).clear(); }
    void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>& out) { out.clear(); }
    std::vector<std::vector<std::uint32_t>> contexts;
    std::vector<std::uint32_t> rows;
    std::size_t widest = 0;
    std::vector<std::size_t> round_widths;  // lanes of every decode round, in order
};

// Multi-slot admission and batching through the shared owner: eight concurrent requests on N resident lanes (the
// hip_session pair geometry: rows = kVerifyRows, round rows = max(rows, N)) give, request by request, the ids of the
// single-lane command line path; N >= 2 admits several requests at once and packs their decode rows into one round,
// N = 1 (the --slots 1 fallback) serves them one at a time with the same ids.
void multi_slot_tests() {
    constexpr std::uint32_t kContext = 4096U, kTokens = 24U;
    std::vector<std::vector<std::uint32_t>> prompts;
    for (std::uint32_t r = 0; r < 8U; ++r) {
        std::vector<std::uint32_t> p;
        for (std::uint32_t i = 0; i < 12U + r; ++i) p.push_back((i * 7U + r * 3U + 1U) % 11U);
        prompts.push_back(std::move(p));
    }
    for (const std::string mode : {"off", "lookup", "auto"}) {
        std::vector<std::vector<std::uint32_t>> reference;
        for (const auto& p : prompts) reference.push_back(cli_ids(p, kTokens, mode, kContext));
        for (const std::uint32_t lanes : {1U, 4U, 8U}) {
            auto owned = std::make_unique<LaneFake>(lanes);
            auto* const fake = owned.get();
            const auto rows = pr::kVerifyRows;
            auto backend = std::make_unique<sv::FixedKvCohort<LaneFake>>(std::move(owned), kContext, rows, lanes,
                sv::FixedKvCohort<LaneFake>::PrefillPolicy{}, std::max(rows, lanes));
            backend->bind_lanes(std::make_unique<pr::PairDraft<LaneFake>>(*fake, mode));
            e::LeaderAssets assets;
            assets.backend = std::move(backend);
            assets.config = pr::cohort_config(kContext, mode, pr::kVerifyRows - 1U, lanes, false);
            e::CohortOwner owner(assets);
            sv::ApiConfig api;
            owner.session().configure_api(api);
            check(api.http_slots == lanes, "the shared owner publishes the resident lanes as http_slots (" + mode + ")");
            std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
            for (const auto& p : prompts) {
                sv::GenerationJob job;
                job.prompt = p;
                job.max_tokens = kTokens;
                auto ticket = owner.queue().submit(job);
                check(bool(ticket), "queue admits concurrent request");
                if (ticket) tickets.push_back(std::move(ticket));
            }
            std::uint64_t most_running = 0;
            for (unsigned step = 0; step < 100000U; ++step) {
                const auto q = owner.queue().snapshot();
                most_running = std::max<std::uint64_t>(most_running, q.running);
                if (q.running == 0 && q.queued == 0) break;
                owner.session().runtime().step(false);
            }
            check(tickets.size() == prompts.size(), "all concurrent requests admitted");
            for (std::size_t r = 0; r < tickets.size(); ++r) {
                bool done = false;
                const auto ids = tickets[r]->wait(std::chrono::milliseconds(0), done, false);
                check(done && tickets[r]->error().empty() && ids == reference[r],
                      "lanes " + std::to_string(lanes) + " draft " + mode + ": request " + std::to_string(r) +
                          " keeps the single-lane ids " + tickets[r]->error());
            }
            if (lanes == 1U) check(fake->widest <= 1U, "--slots 1 serves one request at a time (" + mode + ")");
            else check(fake->widest >= 2U && fake->widest <= lanes,
                       "lanes " + std::to_string(lanes) + " pack concurrent decode rows into one round (" + mode +
                           "): widest " + std::to_string(fake->widest) + ", running " + std::to_string(most_running));
        }
    }
}

struct StatusWriter final : sv::HttpResponseWriter {
    int status = 0;
    std::string body;
    void send(int code, std::string_view, std::string_view text,
              const std::vector<std::pair<std::string, std::string>>&) override {
        status = code;
        body = text;
    }
    bool begin_stream(int, std::string_view, const std::vector<std::pair<std::string, std::string>>&) override {
        return false;
    }
    bool write(std::string_view) override { return false; }
    void end_stream() override {}
    bool client_gone() const override { return false; }
};

// C1 / C2 / C4 / C8 on the default served geometry (kCohortSlots resident lanes of the layer pair: rows = kVerifyRows,
// round rows = max(rows, lanes), as hip_session binds it). The capacity the route publishes (http_slots and the status
// route's capacity.slots_total, which the replica router reads) is the resident lane count. C concurrent requests are
// admitted together and every decode round carries one row per live lane: with C clients the rounds reach width C and
// the request set finishes in about one request's worth of rounds (not C of them, as a serialized owner would). Each
// request still returns the ids of the single-lane command line path, with and without lone-lane speculation.
void concurrency_level_tests() {
    constexpr std::uint32_t kContext = 4096U, kTokens = 32U, kLanes = e::kCohortSlots;
    for (const std::string mode : {"off", "auto"}) {
        for (const std::uint32_t clients : {1U, 2U, 4U, 8U}) {
            const auto label = "C" + std::to_string(clients) + " draft " + mode;
            std::vector<std::vector<std::uint32_t>> prompts, reference;
            for (std::uint32_t r = 0; r < clients; ++r) {
                std::vector<std::uint32_t> p;
                for (std::uint32_t i = 0; i < 16U; ++i) p.push_back((i * 5U + r * 7U + 2U) % 11U);
                reference.push_back(cli_ids(p, kTokens, mode, kContext));
                prompts.push_back(std::move(p));
            }
            auto owned = std::make_unique<LaneFake>(kLanes);
            auto* const fake = owned.get();
            const auto rows = pr::kVerifyRows;
            auto backend = std::make_unique<sv::FixedKvCohort<LaneFake>>(std::move(owned), kContext, rows, kLanes,
                sv::FixedKvCohort<LaneFake>::PrefillPolicy{}, std::max(rows, kLanes));
            backend->bind_lanes(std::make_unique<pr::PairDraft<LaneFake>>(*fake, mode));
            e::LeaderAssets assets;
            assets.backend = std::move(backend);
            assets.config = pr::cohort_config(kContext, mode, pr::kVerifyRows - 1U, kLanes, false);
            e::CohortOwner owner(assets);
            sv::ApiConfig api;
            owner.session().configure_api(api);
            check(api.http_slots == kLanes && !api.status_slots, label + ": http_slots is the resident lane count");
            {
                sv::ApiService service(api, std::shared_ptr<const sv::BpeTokenizer>{}, owner.queue(),
                                       assets.backend->max_positions(), false);
                sv::HttpRequest request;
                request.method = "GET";
                request.path = "/api/status";
                StatusWriter out;
                service.handle(request, out);
                const auto state = sv::replica_state_from_status(out.body);
                check(out.status == 200 && state && state->capacity.slots_total == kLanes,
                      label + ": the status route publishes the resident lanes: " + out.body);
            }
            std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
            for (const auto& p : prompts) {
                sv::GenerationJob job;
                job.prompt = p;
                job.max_tokens = kTokens;
                auto ticket = owner.queue().submit(job);
                check(bool(ticket), label + ": queue admits the concurrent request");
                if (ticket) tickets.push_back(std::move(ticket));
            }
            std::uint64_t most_running = 0;
            for (unsigned step = 0; step < 100000U; ++step) {
                const auto q = owner.queue().snapshot();
                most_running = std::max<std::uint64_t>(most_running, q.running);
                if (q.running == 0 && q.queued == 0) break;
                owner.session().runtime().step(false);
            }
            check(tickets.size() == clients && most_running == clients,
                  label + ": every client runs at once, running " + std::to_string(most_running));
            for (std::size_t r = 0; r < tickets.size(); ++r) {
                bool done = false;
                const auto ids = tickets[r]->wait(std::chrono::milliseconds(0), done, false);
                check(done && tickets[r]->error().empty() && ids == reference[r],
                      label + ": request " + std::to_string(r) + " keeps the single-lane ids " + tickets[r]->error());
            }
            const auto& widths = fake->round_widths;
            const auto full = static_cast<std::size_t>(std::ranges::count(widths, std::size_t{clients}));
            std::size_t decoded = 0;
            for (const auto w : widths) decoded += w;
            if (clients >= 2U) {
                // Lone-lane speculation (auto) drafts only while one lane is live: C >= 2 rounds are packed decode. The
                // pair prefills one prompt per step (ernie-pair-single-prompt-executor), so lanes join and leave one
                // round apart: kTokens - 1 + C rounds in all, of which kTokens - 1 - C carry every client.
                check(fake->widest == clients && full + clients + 1U >= kTokens,
                      label + ": all clients advance together in packed rounds: widest " + std::to_string(fake->widest) +
                          ", full-width rounds " + std::to_string(full) + " of " + std::to_string(widths.size()));
                check(widths.size() <= std::size_t{kTokens} + clients,
                      label + ": the set needs about one request's rounds, not one per client: " +
                          std::to_string(widths.size()) + " rounds");
            }
            if (mode == "off") {
                check(decoded + clients == std::size_t{clients} * kTokens,
                      label + ": one decode row per generated token after the prefill's: " + std::to_string(decoded));
                if (clients == 1U) check(fake->widest == 1U, label + ": a lone client decodes one row per round");
            }
        }
    }
}

// The --draft exactness contract: every draft mode returns the ids of --draft off (greedy), on the command line path and
// on the served path, at every draft depth.
void draft_exactness_tests() {
    const std::vector<std::uint32_t> prompt{2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5};
    const auto off = cli_ids(prompt, 40U, "off", 4096U);
    for (const std::string mode : {"auto", "lookup", "dspark"}) {
        check(cli_ids(prompt, 40U, mode, 4096U) == off, "cli --draft " + mode + " = --draft off");
        unsigned windows = 0;
        for (const auto depth : {1U, 3U, pr::kVerifyRows - 1U})
            check(served_ids(prompt, 40U, mode, 4096U, windows, depth) == off,
                  "served --draft " + mode + " depth " + std::to_string(depth) + " = --draft off");
    }
    // The default arm is auto; --no-mtp and --draft off both resolve to target-only decode.
    const auto defaults = e::parse_options(std::vector<std::string>{});
    check(defaults.pair.draft == "auto" && pr::draft_mode(defaults.pair, nullptr) == "auto", "--draft auto is the default");
    check(pr::draft_mode(e::parse_options(std::vector<std::string>{"--no-mtp"}).pair, nullptr) == "off" &&
              pr::draft_mode(e::parse_options(std::vector<std::string>{"--draft", "off"}).pair, nullptr) == "off",
          "--no-mtp and --draft off select target-only decode");
}

// The shell's --profile with the real registry (presets.native_resolution.hip): the word before `--` reaches the ERNIE
// parser once, legacy family options keep their meaning beside it, and a second --profile is refused by name.
void real_registry_profile_tests(const std::filesystem::path& repo) {
    if (!std::filesystem::exists(repo / "models" / "registry.toml")) return;
    sv::ServiceFactories host;
    e::install_session_service(host, {});
    const std::string r = repo.string(), model = "ernie-5.5-flash-preview";
    const auto run = [&](std::vector<std::string> shell, std::vector<std::string> family) {
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", model};
        argv.insert(argv.end(), shell.begin(), shell.end());
        argv.emplace_back("--");
        argv.insert(argv.end(), family.begin(), family.end());
        return invoke(argv, host);
    };
    for (const std::string tier : {"exact", "fast", "turbo"}) {
        // No family arguments: the shell prints the model preset it resolved (no engine inspection).
        const auto preset = run({"--profile", tier, "--print-effective-config"}, {});
        check(preset.code == 0 && contains(preset.out, "\"profile\":\"" + tier + "\""),
              "strix-serve --profile " + tier + " prints its model preset: " + preset.out + preset.error);
        // With family arguments the word reaches the ERNIE resolver (native resolution appends it once).
        const auto shell = run({"--profile", tier, "--print-effective-config"}, {"--rank", "0"});
        check(shell.code == 0 && contains(shell.out, "\"tier\":\"" + tier + "\""),
              "strix-serve --profile " + tier + " reaches the ERNIE resolver: " + shell.out + shell.error);
        const auto family = run({}, {"--profile", tier, "--print-effective-config"});
        check(family.code == 0 && contains(family.out, "\"tier\":\"" + tier + "\""),
              "-- --profile " + tier + " (family spelling) still resolves: " + family.out + family.error);
    }
    const auto legacy = run({"--profile", "fast", "--print-effective-config"},
                            {"--no-mtp", "--ctx", "32768", "--slots", "4", "--greedy-id-only", "0",
                             "--pair-decode-batch", "on", "--max-tokens", "128"});
    check(legacy.code == 0 && contains(legacy.out, "\"tier\":\"fast\"") &&
              contains(legacy.out, "\"http_slots\":{\"value\":4,\"origin\":\"cli\"}") &&
              contains(legacy.out, "\"draft\":{\"value\":\"off\"") && contains(legacy.out, "\"greedy_scores\":\"full scores\""),
          "shell --profile fast keeps the legacy family flags: " + legacy.out + legacy.error);
    const auto fast_default = run({"--profile", "fast", "--print-effective-config"}, {"--rank", "0"});
    check(fast_default.code == 0 && contains(fast_default.out, "\"decoded_tile\":false"),
          "FAST keeps decoded_tile pending (provisional) until its gate v2 receipt: " + fast_default.out);
    const auto tile = run({"--profile", "fast", "--print-effective-config"}, {"--decoded-tile", "1"});
    check(tile.code == 0 && contains(tile.out, "\"decoded_tile\":true"),
          "--profile fast admits an explicit --decoded-tile 1: " + tile.out + tile.error);
    const auto twice = run({"--profile", "fast"}, {"--profile", "fast", "--print-effective-config"});
    check(twice.code == 2 && contains(twice.error, "--profile"), "a second --profile is refused by name: " + twice.error);
    // The serving path (no inspection): shell placement admission, the ERNIE parser and the loader see one tier word.
    e::Options seen;
    sv::ServiceFactories fake;
    e::install_session_service(fake, [&](const e::Options& o, const strix::TokenSamplerOptions&) {
        seen = o;
        e::SessionAssets assets;
        assets.follow = [] { return 7; };
        return assets;
    });
    for (const std::string tier : {"", "exact", "fast", "turbo"}) {
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", model};
        if (!tier.empty()) argv.insert(argv.end(), {"--profile", tier});
        argv.insert(argv.end(), {"--asset", "/rank1", "--", "--rank", "1", "--slots", "4", "--no-mtp"});
        const auto served = invoke(argv, fake);
        const auto want = tier.empty() ? std::string("fast") : tier;
        check(served.code == 7 && seen.pair.rank == 1U && seen.pair.model == "/rank1" && seen.slots == 4U &&
                  pr::draft_mode(seen.pair, nullptr) == "off" &&
                  std::string(strix::profile::name(seen.pair.product.profile)) == (want == "exact" ? "default" : want),
              "strix-serve --profile " + (tier.empty() ? std::string("(default)") : tier) + " serves the ERNIE route: " +
                  std::to_string(served.code) + " " + served.error + " tier " +
                  std::string(strix::profile::name(seen.pair.product.profile)));
    }
}

void parity_tests() {
    const std::vector<std::uint32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4};
    for (const std::string mode : {"off", "lookup", "auto"}) {
        unsigned windows = 0;
        const auto cli = cli_ids(prompt, 48U, mode, 4096U);
        for (const auto depth : {0U, 1U, pr::kVerifyRows - 1U}) {
            const auto served = served_ids(prompt, 48U, mode, 4096U, windows, depth);
            check(cli.size() == 48U && served == cli, "served ids equal the command line ids, draft " + mode);
            if (mode == "off" || depth == 0U) check(windows == 0U, "draft off: no verify windows");
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto root = std::filesystem::temp_directory_path() / "strix-ernie-serve-tests";
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
        shell_tests(root);
        parity_tests();
        score_demand();
        session_witness(root);
        served_score_demand();
        prefill_identity_binding();
        mixed_round_binding();
        draft_lanes_binding();
        multi_slot_tests();
        concurrency_level_tests();
        draft_exactness_tests();
        if (argc > 1) real_registry_profile_tests(argv[1]);
        std::filesystem::remove_all(root, ignored);
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: exception " << ex.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_serve_tests PASS\n";
    return 0;
}
