#include "strix/ds41_fast_profile.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/ds41_engram_tp.hpp"
#include "strix/ds41_checkpoint_revision.hpp"
#include "strix/ds41_decode_xport.hpp"
#include "strix/ds41_rot_lut_routes.hpp"
#include "strix/deepseek41_pair_profile_table.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// CPU-only equivalence of the two-node production defaults with the measured receipt, and of every off switch with
// the previous path (no device, no model: a fake filesystem).
//
// Receipt: the 2026-10-26 qualification run of the two-node production build (same code as this release),
// run by the node test scripts. Each app ran as
//   env LD_LIBRARY_PATH=... $EXTRA_ENV timeout L $BIN/$APP $MODELS --rank R --transport T --connect-timeout 60 ARGS
// with EXTRA_ENV and ARGS below ($RQ/ov, $X, $I/vocab are the lab's pack locations; here every pack is in
// <model dir>/packs). Gains of that build vs the previous production build: TTFT 1K
// 2.098 -> 1.954 s, 8K 11.090 -> 9.757 s; R1 28.873 -> 28.333 ms/token, R6 54.01 -> 52.70 ms, N8 71.84 -> 70.24 ms/step;
// serve C1 43.58 -> 48.00 tok/s; every run exact.
namespace {

namespace pd = strix::deepseek41::pair_defaults;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

const std::string MD = "/lab/models/DeepSeek-V4.1-Flash-1017";
const std::string MODEL = MD + "/DeepSeek-V4.1-Flash-1017-Q2.gguf";
const std::string DRAFT = MD + "/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf";
const std::string PACKS = MD + "/packs";

std::string expand(std::string s) {
    const std::map<std::string, std::string> vars = {
        {"$RQ/ov", PACKS}, {"$X", PACKS}, {"$I/vocab", PACKS + "/vocab"}, {"$DRAFT", DRAFT}, {"$MD", MD}};
    for (const auto& [k, v] : vars)
        for (std::size_t p; (p = s.find(k)) != std::string::npos;) s.replace(p, k.size(), v);
    return s;
}
std::vector<std::string> words(const std::string& s) {
    std::istringstream in(expand(s));
    std::vector<std::string> out;
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

// node test scripts, verbatim
const std::string CU6 = "STRIX_DS41_OVERLAY=$RQ/ov/c-u6.gguf STRIX_DS41_CB4=1";
const std::string TRB = "STRIX_DS41_TRELLIS=$X/ours-K4 STRIX_DS41_TRELLIS_MIX=head=$X/ours-K5 STRIX_DS41_TRELLIS_SITES=all "
                        "STRIX_DS41_TRELLIS_DENSE_FULL=1 STRIX_DS41_TRELLIS_HEADOUT=1";

struct Receipt {
    pd::App app;
    std::string env;   // EXTRA_ENV (harness-only variables left out: STRIX_DS41_PREFIX_DIR = the turn's scratch dir)
    std::string args;  // --rank/--transport/--connect-timeout of the pair launcher + the production part of ARGS
    std::string transport;
};
// The bench-only part of ARGS (prompt, length, timing, check modes) is the workload, not the configuration; it is
// not in `args`. --layers 40 and --connect-timeout 60 are the apps' code defaults (unchanged).
const std::vector<Receipt> receipts = {
    // R1/R6: run ... "$CU6 $TRL" $R6 (R6 = --layers 40 --prompt-ids .. --generate 64 --engram-direct
    //   --no-gather --tp-attention --window-rows 6 --windows 32)
    {pd::App::rank, CU6 + " " + TRB, "--layers 40 --engram-direct --tp-attention", "usb4auto"},
    // N8: (N8 = --layers 40 --tp-attention --engram-direct --prompts .. --n 8 --generate 48
    //   --sync-start --mode batch)
    {pd::App::batch, CU6 + " " + TRB, "--layers 40 --tp-attention --engram-direct", "usb4auto"},
    // TTFT: run ... strix-deepseek41-prefill "$CU6 STRIX_DS41_EXPERT_TP=0 $E" $PR --layers 40 --timing
    {pd::App::prefill, CU6 + " STRIX_DS41_EXPERT_TP=0", "--layers 40", "usb4-auto"},
    // serve: the node serve launcher; --prefill-rows auto replaces the receipt's 2048 (the prefill-rows A/B: larger
    // pieces, same bits)
    {pd::App::serve, CU6 + " " + TRB,
     "--layers 40 --tp-attention --engram-direct --peer-timeout 120 --prefill-path device --slots 8 --context 4096 "
     "--prefill-rows auto --dspark $DRAFT --dspark-vocab auto:$I/vocab",
     "usb4auto"},
};
// Code defaults of the apps the receipt passed explicitly (unchanged by this resolver; serve's Args has tp = true,
// engram_direct = true).
std::map<std::string, std::string> code_defaults(pd::App app) {
    std::map<std::string, std::string> m = {{"--layers", "40"}, {"--connect-timeout", "60"}};
    if (app == pd::App::serve) m.insert({{"--context", "4096"}, {"--tp-attention", ""}, {"--engram-direct", ""}});
    return m;
}
// rank/batch/prefill have no value-less flags among the receipt flags but these
const std::set<std::string> switches = {"--tp-attention", "--engram-direct", "--no-tp-attention", "--engram-mapped", "--no-dspark"};

// flag -> value (last one wins, as the parsers), MODEL under "".
std::map<std::string, std::string> flags(const std::vector<std::string>& argv) {
    std::map<std::string, std::string> m;
    for (std::size_t i = 0; i < argv.size(); ++i) {
        if (argv[i].rfind("--", 0) != 0) m[""] = argv[i];
        else if (switches.count(argv[i])) m[argv[i]] = "";
        else if (i + 1 < argv.size()) m[argv[i]] = argv[i + 1], ++i;
    }
    return m;
}

struct World {
    std::map<std::string, std::string> env;
    std::set<std::string> files = {MODEL, DRAFT, PACKS + "/c-u6.gguf", PACKS + "/vocab/core48k.bin", PACKS + "/vocab/core32k.bin"};
    std::set<std::string> dirs = {MD, PACKS, PACKS + "/ours-K4", PACKS + "/ours-K5", PACKS + "/vocab"};
    pd::Build build{true};
    std::uint64_t memory = 64ULL << 30U, free_disk = 512ULL << 30U;
    std::uint64_t usable = UINT64_MAX;  // MemAvailable - host floor; UINT64_MAX leaves the probe unset
    std::map<std::string, std::string> gguf_revisions;
    std::map<std::string, std::string> trellis_revisions;

    pd::Resolved run(pd::App app, const std::vector<std::string>& args,
                     const strix::session::kv_precision::Request& kv_request = {},
                     std::optional<strix::profile::Name> implicit_profile = {}) const {
        pd::Probe p;
        p.available_memory = [this] { return memory; };
        if (usable != UINT64_MAX) p.usable_memory = [this] { return usable; };
        p.writable_space = [this](const std::string&) { return free_disk; };
        p.file = [this](const std::string& f) { return files.count(f) != 0; };
        p.dir = [this](const std::string& d) { return dirs.count(d) != 0; };
        p.list = [this](const std::string& d) {
            std::vector<std::string> out;
            for (const auto& f : files)
                if (f.rfind(d + "/", 0) == 0 && f.find('/', d.size() + 1) == std::string::npos) out.push_back(f.substr(d.size() + 1));
            return out;
        };
        if (!gguf_revisions.empty())
            p.gguf_source_revision = [this](const std::string& f) {
                const auto it = gguf_revisions.find(f);
                return it == gguf_revisions.end() ? std::string() : it->second;
            };
        if (!trellis_revisions.empty())
            p.trellis_source_revision = [this](const std::string& d) {
                const auto it = trellis_revisions.find(d);
                return it == trellis_revisions.end() ? std::string() : it->second;
            };
        return pd::resolve(app, args, [this](const char* n) -> const char* {
            const auto it = env.find(n);
            return it == env.end() ? nullptr : it->second.c_str();
        }, p, build, kv_request, implicit_profile);
    }
};

std::map<std::string, std::string> env_of(const pd::Resolved& r) { return {r.set_env.begin(), r.set_env.end()}; }
std::map<std::string, std::string> env_of(const std::string& assignments) {
    std::map<std::string, std::string> m;
    for (const auto& w : words(assignments)) m[w.substr(0, w.find('='))] = w.substr(w.find('=') + 1);
    return m;
}
bool has_arg(const pd::Resolved& r, const std::string& a) { return std::find(r.args.begin(), r.args.end(), a) != r.args.end(); }
std::vector<std::string> plain(const Receipt& rc) { return {MODEL, "--rank", "0", "--transport", rc.transport}; }

void check_notices(pd::App app, const pd::Resolved& r, std::vector<std::string> expected, const std::string& reason,
                   const std::string& message) {
    if (app == pd::App::serve) expected.push_back("session cache: off (" + reason + ")");
    check(r.notices == expected, message + "\n" + pd::describe(app, r));
}
void test_equivalence() {
    const World w;
    for (const auto& rc : receipts) {
        const auto name = std::string(pd::app_name(rc.app));
        const auto r = w.run(rc.app, plain(rc));
        check_notices(rc.app, r, {}, "route not yet GPU-qualified: tp2-http-batch-dspark", name + ": plain invocation notices");
        check(r.unset_env.empty(), name + ": nothing unset");
        auto expected_env = env_of(rc.env);
        if (rc.app == pd::App::serve) expected_env["STRIX_DS41_BATCH_ROWS16"] = "1";
        check(env_of(r) == expected_env, name + ": environment == receipt EXTRA_ENV plus serving width\n" + pd::describe(rc.app, r));
        auto want = flags(words(MODEL + " --rank 0 --transport " + rc.transport + " --connect-timeout 60 " + rc.args));
        if (rc.app == pd::App::serve) want["--serve-route"] = "auto";
        auto got = flags(r.args);
        for (const auto& [k, v] : code_defaults(rc.app)) {
            if (want.count(k) && want[k] == v && !got.count(k)) want.erase(k);
        }
        check(got == want, name + ": arguments == receipt argv (modulo unchanged code defaults)\n" + pd::describe(rc.app, r));
        check(r.args.front() == MODEL, name + ": MODEL stays the first argument");
    }
}

void test_serve_route() {
    World w;
    const auto run = [&](std::initializer_list<std::string> extra) {
        auto args = plain(receipts.back());
        args.insert(args.end(), extra);
        return w.run(pd::App::serve, args);
    };
    {
        w.env["STRIX_HYBRID_ROT_LUT_ROUTED"] = "auto";
        const auto indexed = run({"--vision", "checkpoint", "--rot-lut-pack", "mixed.pack", "--profile", "fast"});
        check(env_of(indexed).at("STRIX_HYBRID_ROT_LUT_PACK") == "mixed.pack" &&
              !has_arg(indexed, "--rot-lut-pack") && has_arg(indexed, "--vision"), "vision and routed pack CLI binding");
        w.env.erase("STRIX_HYBRID_ROT_LUT_ROUTED");
    }
    for (const auto* decode : {"0", "1"}) {
        w.env["STRIX_DS41_EXPERT_TP"] = decode;
        for (const auto* prompt : {"0", "1"}) {
            w.env["STRIX_DS41_PREFILL_EXPERT_TP"] = prompt;
            bool refused = false;
            try { (void)run({"--print-effective-config"}); }
            catch (const std::invalid_argument& e) {
                refused = std::string_view(e.what()).find("STRIX_DS41_PREFILL_EXPERT_TP") != std::string_view::npos;
            }
            check(refused == (std::string_view(decode) != prompt), "inspect and execute agree on shared expert partition");
            (void)run({"--prefill-path", "rows"});  // no borrowing on this route
        }
    }
    w.env.clear();
    for (const auto* option : {"--prefix-cache-dir", "--prefix-cache-disk-mb"}) {
        bool refused = false;
        try { (void)run({"--serve-route", "cohort", option, "1"}); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "explicit cohort refuses the native disk owner");
    }
    const auto automatic = run({"--session-cache", "off"});
    check(flags(automatic.args).at("--serve-route") == "auto" &&
          automatic.serve_prefill_group.find("rows 1024, short below 513") != std::string::npos,
          "inspection resolves the default grouped prompt geometry");
    const auto file = run({"--native-experts", "desc.json"});
    check(!has_arg(file, "--serve-route") && has_arg(file, "--layer-span-prefill"),
          "native experts select native device spans");
    check(!has_arg(file, "--prefill-rows"), "native admission owns implicit sizing");
    check(flags(run({"--native-experts", "desc.json", "--prefill-rows", "auto"}).args).at("--prefill-rows") == "auto",
          "explicit late native sizing survives defaults");
    check(!has_arg(run({"--native-experts", "desc.json", "--no-layer-span-prefill"}), "--layer-span-prefill"),
          "native span override");
    check(!has_arg(run({"--hybrid-proposer"}), "--serve-route"), "hybrid uses the native batch verifier");
    check(has_arg(run({"--hybrid-proposer", "--no-hybrid-proposer"}), "--serve-route"), "hybrid last switch wins");
    const auto cohort = run({"--serve-route", "cohort"});
    check(flags(cohort.args).at("--serve-route") == "cohort" &&
          env_of(cohort).at("STRIX_DS41_BATCH_ROWS16") == "1", "explicit cohort disables live routing");
    const auto native = run({"--serve-route", "native"});
    check(!env_of(native).contains("STRIX_DS41_BATCH_ROWS16") &&
          flags(native.args).at("--serve-route") == "native", "explicit native uses the original step admission");
    const auto legacy = run({"--prefill-path", "rows"});
    check(!has_arg(legacy, "--serve-route") && !env_of(legacy).contains("STRIX_DS41_BATCH_ROWS16"),
          "the explicit rows prefill stays on the native route");
    w.env["STRIX_DS41_BATCH_ROWS16"] = "0";
    check(!env_of(run({})).contains("STRIX_DS41_BATCH_ROWS16"), "an explicit width override wins");
}

void test_off_switches() {
    for (const auto& rc : receipts) {
        const auto name = std::string(pd::app_name(rc.app));
        // master switch: the user's arguments untouched, every adopted code default =0
        {
            World w;
            w.env["STRIX_DS41_BASELINE"] = "1";
            const auto r = w.run(rc.app, plain(rc));
            check(r.args == plain(rc), name + ": BASELINE=1 leaves the arguments as given");
            check(r.set_env == pd::baseline_off_items(), name + ": BASELINE=1 sets exactly the adopted items =0");
            check_notices(rc.app, r, {}, "baseline switch", name + ": baseline notices");
            w.env["STRIX_DS41_SERVE_WARM"] = "1";  // an explicit value still wins
            check(env_of(w.run(rc.app, plain(rc))).count("STRIX_DS41_SERVE_WARM") == 0, name + ": BASELINE keeps explicit values");
        }
        {
            World w;
            w.env["STRIX_DS41_OVERLAY"] = "0";
            const auto r = w.run(rc.app, plain(rc));
            const auto e = env_of(r);
            check(!e.count("STRIX_DS41_OVERLAY") && !e.count("STRIX_DS41_CB4"), name + ": OVERLAY=0 no overlay / CB4");
            check(r.unset_env == std::vector<std::string>{"STRIX_DS41_OVERLAY"}, name + ": OVERLAY=0 is removed (not a path)");
            check(e.count("STRIX_DS41_TRELLIS") == (rc.app != pd::App::prefill ? 1U : 0U), name + ": OVERLAY=0 keeps the trellis item");
        }
        {
            World w;
            w.env["STRIX_DS41_TRELLIS"] = "0";
            const auto r = w.run(rc.app, plain(rc));
            for (const auto& [k, v] : r.set_env) check(k.rfind("STRIX_DS41_TRELLIS", 0) != 0, name + ": TRELLIS=0 sets no " + k);
            check(env_of(r).count("STRIX_DS41_OVERLAY") == 1U, name + ": TRELLIS=0 keeps the overlay item");
        }
        {
            World w;
            w.env["STRIX_DS41_PACKS"] = "0";
            const auto e = env_of(w.run(rc.app, plain(rc)));
            check(!e.count("STRIX_DS41_OVERLAY") && !e.count("STRIX_DS41_TRELLIS"), name + ": PACKS=0 no production packs");
        }
        {
            World w;  // an explicit environment value is never changed
            w.env["STRIX_DS41_TRELLIS_SITES"] = "shexp,head";
            w.env["STRIX_DS41_CB4"] = "0";
            const auto e = env_of(w.run(rc.app, plain(rc)));
            check(!e.count("STRIX_DS41_TRELLIS_SITES") && !e.count("STRIX_DS41_CB4"), name + ": explicit values win");
        }
    }
    for (const auto app : {pd::App::rank, pd::App::batch}) {
        const auto name = std::string(pd::app_name(app));
        const World w;
        auto args = std::vector<std::string>{MODEL, "--rank", "0", "--transport", "usb4auto", "--no-tp-attention", "--engram-mapped"};
        const auto r = w.run(app, args);
        check(!has_arg(r, "--tp-attention") && !has_arg(r, "--engram-direct"), name + ": --no-tp-attention / --engram-mapped");
        check(!has_arg(w.run(app, {MODEL, "--transport", "single"}), "--tp-attention"), name + ": one rank: no TP attention");
    }
    {   // The batch tool's --mode spec resolves the same drafter and vocabulary the server resolves (one discovery).
        World w;
        const std::vector<std::string> spec = {MODEL, "--rank", "0", "--transport", "usb4auto", "--mode", "spec"};
        const auto b = w.run(pd::App::batch, spec);
        const auto s = w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto"});
        check(flags(b.args).at("--draft") == DRAFT && flags(s.args).at("--dspark") == DRAFT, "batch spec: the server's drafter");
        check(flags(b.args).at("--vocab") == "auto:" + PACKS + "/vocab" &&
              flags(b.args).at("--vocab") == flags(s.args).at("--dspark-vocab"), "batch spec: the server's vocabulary");
        check(!has_arg(w.run(pd::App::batch, {MODEL, "--rank", "0", "--transport", "usb4auto"}), "--draft"),
              "batch: no drafter outside --mode spec");
        auto own = spec;
        own.insert(own.end(), {"--draft", "/x/mine.gguf", "--vocab", "full"});
        const auto o = w.run(pd::App::batch, own);
        check(std::count(o.args.begin(), o.args.end(), "--draft") == 1 && flags(o.args).at("--draft") == "/x/mine.gguf" &&
              std::count(o.args.begin(), o.args.end(), "--vocab") == 1, "batch spec: explicit --draft / --vocab win, never doubled");
        auto keep_vocab = spec;
        keep_vocab.insert(keep_vocab.end(), {"--vocab", "full"});
        const auto kv = w.run(pd::App::batch, keep_vocab);
        check(flags(kv.args).at("--draft") == DRAFT && flags(kv.args).at("--vocab") == "full", "batch spec: explicit --vocab kept");
        w.env["STRIX_DS41_SPEC_ARBITER"] = "1";
        check(!has_arg(w.run(pd::App::batch, spec), "--draft"), "batch spec: the arbiter's copy windows add no drafter");
        w.env.erase("STRIX_DS41_SPEC_ARBITER");
        w.env["STRIX_MTP"] = "0";
        check(!has_arg(w.run(pd::App::batch, spec), "--draft"), "batch spec: STRIX_MTP=0 adds no drafter");
        w.env.erase("STRIX_MTP");
        w.files.erase(DRAFT);
        const auto none = w.run(pd::App::batch, spec);
        check(!has_arg(none, "--draft") &&
                  std::find_if(none.notices.begin(), none.notices.end(), [](const std::string& n) {
                      return n.find("batch DSpark off (no *") != std::string::npos;
                  }) != none.notices.end(),
              "batch spec: no drafter asset: one notice, no --draft");
    }
    {
        const World w;
        const auto r = w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--no-dspark"});
        check(!has_arg(r, "--dspark") && !has_arg(r, "--dspark-vocab"), "serve: --no-dspark");
        check(!has_arg(w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--no-mtp"}), "--dspark"), "serve: --no-mtp");
        // explicit flags come after the defaults, so the parsers keep the user's value
        const auto s = w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--slots", "4", "--prefill-path", "rows",
                                              "--dspark-vocab", "full", "--peer-timeout", "60", "--prefill-rows", "4096",
                                              "--skeleton-planner-tokens", "96"});
        const auto f = flags(s.args);
        check(f.at("--skeleton-planner-tokens") == "96" && f.at("--slots") == "4" &&
                  f.at("--prefill-path") == "rows" && f.at("--dspark-vocab") == "full" &&
                  f.at("--peer-timeout") == "60" && f.at("--prefill-rows") == "4096",
              "serve: explicit flags win\n" + pd::describe(pd::App::serve, s));
        check(std::count(s.args.begin(), s.args.end(), "--dspark-vocab") == 1, "serve: an explicit --dspark-vocab is not doubled");
    }
}

// Value of `key` in a resolved environment, "<unset>" when absent: a missing key is a reported failure, not a throw.
std::string value_of(const std::map<std::string, std::string>& e, const std::string& key) {
    const auto it = e.find(key);
    return it == e.end() ? std::string("<unset>") : it->second;
}
// The "packs <kind> ..." line of --print-effective-config.
std::string packs_line(const pd::Resolved& r, const std::string& kind) {
    for (const auto& line : r.packs)
        if (line.rfind(kind + " ", 0) == 0) return line;
    return "<none>";
}
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
void check_mixb(const std::map<std::string, std::string>& e, const std::string& what) {
    check(value_of(e, "STRIX_DS41_TRELLIS") == PACKS + "/ours-K4", what + ": TRELLIS = ours-K4");
    check(value_of(e, "STRIX_DS41_TRELLIS_MIX") == "head=" + PACKS + "/ours-K5", what + ": TRELLIS_MIX = head=ours-K5");
    check(value_of(e, "STRIX_DS41_TRELLIS_SITES") == "all", what + ": TRELLIS_SITES = all");
    check(value_of(e, "STRIX_DS41_TRELLIS_DENSE_FULL") == "1", what + ": TRELLIS_DENSE_FULL = 1");
    check(value_of(e, "STRIX_DS41_TRELLIS_HEADOUT") == "1", what + ": TRELLIS_HEADOUT = 1");
}

void test_fallbacks() {
    for (const bool overlay : {false, true}) {
        World w;
        if (!overlay) w.files.erase(PACKS + "/c-u6.gguf");
        const std::string arm = overlay ? "with overlay" : "without overlay";
        for (const auto app : {pd::App::rank, pd::App::batch, pd::App::serve}) {
            const auto r = w.run(app, {MODEL});
            const auto e = env_of(r);
            const auto name = std::string(pd::app_name(app)) + " " + arm;
            check(e.count("STRIX_DS41_OVERLAY") == static_cast<std::size_t>(overlay), name + ": overlay discovery independent");
            check_mixb(e, name + ": mixB discovery");
            check(contains(packs_line(r, "trellis"), "trellis source=discovered k4=" + PACKS + "/ours-K4 k5=" + PACKS + "/ours-K5"),
                  name + ": trellis provenance\n" + pd::describe(app, r));
            check(contains(packs_line(r, "overlay"), overlay ? "overlay source=discovered path=" + PACKS + "/c-u6.gguf"
                                                             : std::string("overlay source=missing reason=c-u6.gguf not found in")),
                  name + ": overlay provenance\n" + pd::describe(app, r));
            check(contains(pd::describe(app, r), "packs " + packs_line(r, "trellis") + "\n"), name + ": printed by describe()");
        }
        w.env["STRIX_DS41_TRELLIS"] = "0";
        const auto off = w.run(pd::App::serve, {MODEL});
        check(!env_of(off).count("STRIX_DS41_TRELLIS_MIX"), arm + ": mixB off without overlay dependency");
        check(packs_line(off, "trellis") == "trellis source=off reason=STRIX_DS41_TRELLIS=0", arm + ": trellis off provenance");
        w.env.clear();
        w.build.trellis_dense_r1 = false;
        const auto no_lib = w.run(pd::App::serve, {MODEL});
        check(!env_of(no_lib).count("STRIX_DS41_TRELLIS"), arm + ": mixB requires dense_r1");
        check(packs_line(no_lib, "trellis") == "trellis source=off reason=build has no dense_r1 trellis library",
              arm + ": no dense_r1 provenance");
        w.build.trellis_dense_r1 = true;
        // Partial packs: either directory alone leaves mix-B off and the overlay as discovered.
        for (const std::string missing : {"ours-K4", "ours-K5"}) {
            World p = w;
            p.dirs.erase(PACKS + "/" + missing);
            const auto r = p.run(pd::App::serve, {MODEL});
            const auto e = env_of(r);
            check(!e.count("STRIX_DS41_TRELLIS") && !e.count("STRIX_DS41_TRELLIS_MIX") && !e.count("STRIX_DS41_TRELLIS_SITES"),
                  arm + ": mixB needs both packs (missing " + missing + ")");
            check(e.count("STRIX_DS41_OVERLAY") == static_cast<std::size_t>(overlay),
                  arm + ": missing " + missing + " leaves overlay independent");
            check(contains(packs_line(r, "trellis"),
                           "trellis source=missing reason=mix-B needs both ours-K4/ and ours-K5/: " + missing + "/;"),
                  arm + ": missing " + missing + " provenance\n" + pd::describe(pd::App::serve, r));
            bool noticed = false;
            for (const auto& n : r.notices)
                noticed = noticed || (contains(n, "optional packs missing (not found:") && contains(n, " " + missing + "/"));
            check(noticed, arm + ": missing " + missing + " notice");
        }
    }
    {
        World w;  // explicit STRIX_DS41_TRELLIS_MIX alone: discovery binds K4 and keeps the user's mix
        w.env["STRIX_DS41_TRELLIS_MIX"] = "head=/elsewhere/K5";
        const auto r = w.run(pd::App::rank, {MODEL});
        const auto e = env_of(r);
        check(value_of(e, "STRIX_DS41_TRELLIS") == PACKS + "/ours-K4", "explicit MIX: K4 discovered");
        check(!e.count("STRIX_DS41_TRELLIS_MIX"), "explicit MIX: not overwritten (the user's value stays in the environment)");
        check(contains(packs_line(r, "trellis"), " mix=explicit "), "explicit MIX: provenance names it\n" + pd::describe(pd::App::rank, r));
    }
    {
        World w;  // explicit STRIX_DS41_TRELLIS: no discovery, provenance explicit
        w.env["STRIX_DS41_TRELLIS"] = "/elsewhere/K4";
        const auto r = w.run(pd::App::batch, {MODEL});
        check(!env_of(r).count("STRIX_DS41_TRELLIS_MIX"), "explicit TRELLIS: no discovered mix");
        check(packs_line(r, "trellis") == "trellis source=explicit path=/elsewhere/K4", "explicit TRELLIS provenance");
    }
    {
        World w;  // prefill app: overlay only, never trellis
        const auto r = w.run(pd::App::prefill, {MODEL});
        const auto e = env_of(r);
        check(value_of(e, "STRIX_DS41_OVERLAY") == PACKS + "/c-u6.gguf" && !e.count("STRIX_DS41_TRELLIS"), "prefill: overlay, no trellis");
        check(packs_line(r, "trellis") == "trellis source=off reason=prefill app (EP prefill keeps the dense path)",
              "prefill: trellis provenance");
    }
    {
        // Unreadable overlay: the process probe reports a path it cannot open as no file (here: a directory in its
        // place). mix-B stays, the overlay is missing.
        World w;
        w.files.erase(PACKS + "/c-u6.gguf");
        w.dirs.insert(PACKS + "/c-u6.gguf");
        const auto r = w.run(pd::App::serve, {MODEL});
        const auto e = env_of(r);
        check(!e.count("STRIX_DS41_OVERLAY") && !e.count("STRIX_DS41_CB4"), "unreadable overlay: not bound");
        check_mixb(e, "unreadable overlay");
        check(contains(packs_line(r, "overlay"), "overlay source=missing"), "unreadable overlay provenance");
    }
    {
        World w;  // STRIX_DS41_PACKS=0, STRIX_DS41_BASELINE=1, explicit / zero overlay: provenance off / baseline / explicit
        w.env["STRIX_DS41_PACKS"] = "0";
        const auto off = w.run(pd::App::serve, {MODEL});
        check(packs_line(off, "overlay") == "overlay source=off reason=STRIX_DS41_PACKS=0" &&
                  packs_line(off, "trellis") == "trellis source=off reason=STRIX_DS41_PACKS=0",
              "STRIX_DS41_PACKS=0 provenance");
        w.env = {{"STRIX_DS41_BASELINE", "1"}};
        const auto base = w.run(pd::App::serve, {MODEL});
        check(contains(packs_line(base, "overlay"), "overlay source=baseline") &&
                  contains(packs_line(base, "trellis"), "trellis source=baseline"),
              "baseline provenance");
        w.env = {{"STRIX_DS41_OVERLAY", "0"}};
        check(packs_line(w.run(pd::App::rank, {MODEL}), "overlay") == "overlay source=off reason=STRIX_DS41_OVERLAY=0",
              "overlay off provenance");
        w.env = {{"STRIX_DS41_OVERLAY", "/elsewhere/c-u6.gguf"}};
        check(packs_line(w.run(pd::App::rank, {MODEL}), "overlay") == "overlay source=explicit path=/elsewhere/c-u6.gguf",
              "overlay explicit provenance");
    }
    {
        World w;  // no packs: the plain Q2 identity, one notice, nothing fails
        w.dirs = {MD};
        w.files = {MODEL};
        for (const auto& rc : receipts) {
            const auto r = w.run(rc.app, plain(rc));
            const auto e = env_of(r);
            check(!e.count("STRIX_DS41_OVERLAY") && !e.count("STRIX_DS41_TRELLIS"), std::string(pd::app_name(rc.app)) + ": no packs, no identity env");
            check(!r.notices.empty() && r.notices.front().find("set STRIX_DS41_PACKS") != std::string::npos,
                  std::string(pd::app_name(rc.app)) + ": no packs: notice");
        }
        const auto s = w.run(pd::App::serve, plain(receipts[3]));
        check(!has_arg(s, "--dspark") && has_arg(s, "--prefill-path"), "serve: no draft: DSpark off, the rest on");
    }
    {
        World w;  // trellis without the dense_r1 library: the overlay alone, one notice
        w.build.trellis_dense_r1 = false;
        const auto r = w.run(pd::App::rank, plain(receipts[0]));
        const auto e = env_of(r);
        check(e.count("STRIX_DS41_OVERLAY") && !e.count("STRIX_DS41_TRELLIS"), "rank: no dense_r1: overlay only");
        check_notices(pd::App::rank, r, {"deepseek41 defaults: trellis packs off (this build has no dense_r1 trellis library: CMake STRIX_DS41_TRELLIS_API=dense_r1)"}, "", "rank: no dense_r1: notice");
    }
    {
        World w;  // STRIX_DS41_PACKS points elsewhere
        const std::string other = "/srv/packs";
        w.env["STRIX_DS41_PACKS"] = other;
        w.files.insert({other + "/c-u6.gguf", other + "/vocab/core48k.bin", other + "/vocab/core32k.bin"});
        w.dirs.insert({other, other + "/ours-K4", other + "/ours-K5", other + "/vocab"});
        const auto r = w.run(pd::App::serve, plain(receipts[3]));
        const auto e = env_of(r);
        check(e.at("STRIX_DS41_OVERLAY") == other + "/c-u6.gguf" && e.at("STRIX_DS41_TRELLIS_MIX") == "head=" + other + "/ours-K5",
              "STRIX_DS41_PACKS is the pack directory");
        check(flags(r.args).at("--dspark-vocab") == "auto:" + other + "/vocab", "STRIX_DS41_PACKS holds the vocabulary");
    }
    {
        World w;
        w.env["STRIX_DS41_BATCH_ROWS16"] = "0";  // the step-row off switch keeps DSpark (windows fit either step size)
        const auto r = w.run(pd::App::serve, plain(receipts[3]));
        check(has_arg(r, "--dspark"), "serve: ROWS16=0: DSpark stays on");
        const auto p = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--prefix-session-snapshots"});
        check(!has_arg(p, "--dspark"), "serve: session snapshots: DSpark off");
        const auto implicit = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--cache-profile", "agent"});
        check(has_arg(implicit, "--dspark"), "serve: implicit agent sessions never suppress auto DSpark");
        for (const auto veto : {"--no-prefix-session-snapshots", "--no-prefix-cache"}) {
            const auto disabled = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", veto, "--prefix-session-snapshots"});
            check(has_arg(disabled, "--dspark"), "serve: explicit session veto preserves auto DSpark");
        }
        const auto zero = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--prefix-cache-mb", "0", "--prefix-session-snapshots"});
        check(has_arg(zero, "--dspark"), "serve: numeric cache zero veto preserves auto DSpark");

        check_notices(pd::App::serve, p, {"deepseek41 defaults: serve DSpark off (--prefix-session-snapshots is not exact with --dspark)"},
                      "route not yet GPU-qualified: tp2-http-target", "serve: snapshot notices");
        const auto disk_c1 = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto",
                                                          "--native-experts", "desc.json", "--slots", "1"});
        check(!has_arg(disk_c1, "--dspark"), "serve: disk-tiered C=1: auto DSpark off");
        check_notices(pd::App::serve, disk_c1,
                      {"deepseek41 defaults: serve DSpark off (--native-experts with --slots 1: drafter memory evicts disk-tiered experts; pass --dspark to force)"},
                      "route not yet GPU-qualified: tp2-http-target", "serve: disk-tiered C=1 notice");
        const auto disk_c1_forced = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto",
                                                                 "--native-experts", "desc.json", "--slots", "1",
                                                                 "--dspark", DRAFT});
        check(flags(disk_c1_forced.args).at("--dspark") == DRAFT, "serve: disk-tiered C=1: explicit --dspark kept");
        const auto disk_c2 = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto",
                                                          "--native-experts", "desc.json", "--slots", "2"});
        check(has_arg(disk_c2, "--dspark"), "serve: disk-tiered C=2: auto DSpark stays on");
        const auto nondisk_c1 = World().run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto",
                                                             "--slots", "1"});
        check(has_arg(nondisk_c1, "--dspark"), "serve: non-disk-tiered C=1: auto DSpark stays on");
    }
    {
        const World w;
        const auto r = w.run(pd::App::rank, {MODEL, "--rank", "1", "--transport", "usb4auto", "--print-effective-config"});
        check(r.print_only && !has_arg(r, "--print-effective-config"), "--print-effective-config is consumed");
        const auto d = pd::describe(pd::App::rank, r);
        check(d.find("app strix-deepseek41-rank\n") == 0 && d.find("env STRIX_DS41_TRELLIS_SITES=all\n") != std::string::npos &&
                  d.find("arg --tp-attention\n") != std::string::npos,
              "describe lists env and args");
    }
}

void test_session_defaults() {
    World w; w.env["HOME"] = "cache-home";
    const std::vector<std::string> args{MODEL, "--transport", "usb4auto", "--no-dspark"};
    auto r = w.run(pd::App::serve, args);
    check(!r.session.enabled && !r.session.disk, "unqualified target serving defaults OFF");
    check(r.session.ram_bytes == w.memory / 10 && r.session.max_parked == 8, "RAM defaults");
    {
        // Shared host floor (4 GiB on a 128 GiB node): no change while MemAvailable/10 <= MemAvailable - floor ...
        World f = w; f.usable = f.memory - (4ULL << 30U);
        check(f.run(pd::App::serve, args).session.ram_bytes == f.memory / 10, "floor leaves a roomy node unchanged");
        // ... and the pool never takes the floor when memory is short (MemAvailable 4.2 GiB -> 0.2 GiB usable).
        f.memory = (42ULL << 30U) / 10U; f.usable = f.memory - (4ULL << 30U);
        check(f.run(pd::App::serve, args).session.ram_bytes == f.usable, "short node: pool clamped to MemAvailable - floor");
        f.usable = 0;
        check(f.run(pd::App::serve, args).session.ram_bytes == 0, "below the floor: no automatic pool");
    }
    check(r.session.disk_bytes == 0 && r.session.directory == "cache-home/.cache/strix-engine/sessions", "disk defaults");
    const std::string session_lines = "session cache off\nsession ram_bytes 6871947673\nsession max_parked 8\n"
        "session disk off\nsession disk_bytes 0\nsession directory cache-home/.cache/strix-engine/sessions\n"
        "session reason route not yet GPU-qualified: tp2-http-target\n"
        "notice session cache: off (route not yet GPU-qualified: tp2-http-target)\n";
    check(pd::describe(pd::App::serve,r).ends_with(session_lines), "exact effective session lines");
    check(r.session.reason == "route not yet GPU-qualified: tp2-http-target", "target GPU admission gate");
    check(std::count(r.notices.begin(), r.notices.end(), "session cache: off (route not yet GPU-qualified: tp2-http-target)") == 1, "one qualification notice");
    auto force_on = args; force_on.insert(force_on.end(), {"--session-cache", "on"});
    check(!w.run(pd::App::serve, force_on).session.enabled, "on does not bypass qualification");
    const auto explicit_gate = w.run(pd::App::rank, {MODEL, "--session-save", "/tmp/gate", "--session-dspark", "--session-validate-only"});
    check(has_arg(explicit_gate, "--session-save") && has_arg(explicit_gate, "--session-dspark") && has_arg(explicit_gate, "--session-validate-only"), "explicit qualification phases preserved");
    auto off = args; off.insert(off.end(), {"--session-cache", "off"});
    check(!w.run(pd::App::serve, off).session.enabled, "CLI off switch");
    w.env["STRIX_SESSION_CACHE"] = "0";
    check(!w.run(pd::App::serve, args).session.enabled, "environment off switch");
    w.env.erase("STRIX_SESSION_CACHE");
    w.env["STRIX_DS41_BASELINE"] = "1";
    auto force = args; force.insert(force.end(), {"--session-cache", "on"});
    check(!w.run(pd::App::serve, force).session.enabled, "baseline forces sessions off");
    w.env.erase("STRIX_DS41_BASELINE");
    off = args; off.insert(off.end(), {"--session-disk", "off"});
    r = w.run(pd::App::serve, off);
    check(!r.session.enabled && !r.session.disk, "disk-only CLI off");
    w.env["STRIX_SESSION_DISK"] = "0";
    check(!w.run(pd::App::serve,args).session.disk, "disk-only env off");
    w.env.erase("STRIX_SESSION_DISK");
    auto zero_disk = args; zero_disk.insert(zero_disk.end(), {"--session-disk-bytes", "0"});
    check(!w.run(pd::App::serve,zero_disk).session.disk, "zero disk quota disables disk");
    const auto rank_off = w.run(pd::App::rank, {MODEL,"--session-save","/tmp/explicit","--session-dspark","--session-cache","off"});
    check(rank_off.args == std::vector<std::string>({MODEL,"--engram-direct"}), "rank off switch removes explicit session commands");
    const auto hash_off = w.run(pd::App::rank, {MODEL,"--session-hash-only","--session-dspark","--session-cache","off"});
    check(hash_off.args == std::vector<std::string>({MODEL,"--engram-direct"}), "rank off consumes value-free hash-only control");
    w.free_disk = 0; r = w.run(pd::App::serve,args);
    check(!r.session.enabled && !r.session.disk, "unqualified route stays off with unwritable disk");
    w.free_disk = 512ULL << 30U;
    w.memory = 1; r = w.run(pd::App::serve,args);
    check(!r.session.enabled && r.notices.size() == 1, "low memory is one-line fallback");
    w.memory = 64ULL << 30U;
    r = w.run(pd::App::serve,plain(receipts[3]));
    check(!r.session.enabled && r.session.reason.find("route not yet GPU-qualified: tp2-http-batch-dspark") != std::string::npos, "production batch DSpark unchanged");
    auto custom = args; custom.insert(custom.end(), {"--session-ram-bytes", "67108864", "--session-max-parked", "3",
        "--session-dir", "cache/sessions", "--session-disk-bytes", "268435456"});
    r = w.run(pd::App::serve,custom);
    check(!r.session.enabled && !r.session.disk && r.session.ram_bytes == 67108864 && r.session.max_parked == 3 &&
        r.session.disk_bytes == 268435456 && r.session.directory == "cache/sessions", "explicit budgets and directory");
    auto reordered = args; reordered.insert(reordered.end(), {"--dspark", DRAFT});
    check(!w.run(pd::App::serve,reordered).session.enabled, "DSpark after no-dspark stays fail closed");
    reordered.insert(reordered.end(), {"--no-dspark"});
    check(!w.run(pd::App::serve,reordered).session.enabled, "last no-dspark still requires target GPU qualification");
    w.env["XDG_CACHE_HOME"] = "/xdg";
    check(w.run(pd::App::serve,args).session.directory == "/xdg/strix-engine/sessions", "XDG directory");
    check(!w.run(pd::App::rank,plain(receipts[0])).session.enabled, "one-shot defaults never select session producer");
}

void test_session_off_settings() {
    for (const auto& rc : receipts) {
        World w;
        w.env["HOME"] = "cache-home";
        const auto args = plain(rc);
        const auto original = w.run(rc.app, args);
        const std::string reason = rc.app == pd::App::serve ? "route not yet GPU-qualified: tp2-http-batch-dspark" : "one-shot commands remain explicit";
        const std::string lines = "session cache off\nsession ram_bytes 6871947673\nsession max_parked 8\n"
            "session disk off\nsession disk_bytes 0\nsession directory cache-home/.cache/strix-engine/sessions\n"
            "session reason " + reason + "\n";
        const std::string notice = rc.app == pd::App::serve ? "notice session cache: off (" + reason + ")\n" : "";
        check(pd::describe(rc.app, original).ends_with(lines + notice), "exact default session inspection lines");
        for (const auto* value : {"0", "1", "false", "true", "on", "off", "other"}) {
            w.env["STRIX_BASELINE"] = value;
            check(pd::describe(rc.app, w.run(rc.app, args)) == pd::describe(rc.app, original), "generic baseline environment leaves resolution unchanged");
        }
        w.env.erase("STRIX_BASELINE");
        auto cli = args;
        cli.push_back("--baseline");
        const auto generic_cli = w.run(rc.app, cli);
        auto expected_args = original.args;
        expected_args.push_back("--baseline");
        check(generic_cli.args == expected_args && generic_cli.set_env == original.set_env && generic_cli.session.reason == original.session.reason,
              "generic baseline argument retains its original parser semantics");

        for (const auto* value : {"0", "1", "false", "true", "on", "off", "other"}) {
            w.env["STRIX_SESSION_CACHE"] = value;
            w.env["STRIX_SESSION_DISK"] = value;
            w.env["STRIX_SESSION_RAM_BYTES"] = "invalid";
            w.env["STRIX_SESSION_MAX_PARKED"] = "-1";
            w.env["STRIX_SESSION_DISK_BYTES"] = "999999999999999999999999999999";
            auto print_args = args;
            print_args.push_back("--print-effective-config");
            const auto off = w.run(rc.app, print_args);
            auto expected = original;
            if (rc.app == pd::App::serve && pd::serve_sessions_requested({}, value)) {
                const auto route = std::find(expected.args.begin(), expected.args.end(), "--serve-route");
                expected.args.erase(route, route + 2);
                std::erase_if(expected.set_env, [](const auto& entry) { return entry.first == "STRIX_DS41_BATCH_ROWS16"; });
            }
            check(off.print_only && off.args == expected.args && off.set_env == expected.set_env && !off.session.enabled,
                  "explicit session requests keep the native producer; other session controls preserve execution");
            w.env["STRIX_DS41_BASELINE"] = "1";
            const auto baseline = w.run(rc.app, print_args);
            const std::string baseline_lines = "session cache off\nsession ram_bytes 6871947673\nsession max_parked 8\n"
                "session disk off\nsession disk_bytes 0\nsession directory cache-home/.cache/strix-engine/sessions\n"
                "session reason baseline switch\n";
            const std::string baseline_notice = rc.app == pd::App::serve ? "notice session cache: off (baseline switch)\n" : "";
            check(baseline.print_only && pd::describe(rc.app, baseline).ends_with(baseline_lines + baseline_notice), "exact baseline session inspection lines");
            check_notices(rc.app, baseline, {}, "baseline switch", "exact baseline session notice");
            w.env.erase("STRIX_DS41_BASELINE");
        }
        w.env["STRIX_DS41_BASELINE"] = "1";
        auto invalid_cli = args;
        invalid_cli.insert(invalid_cli.end(), {"--session-cache", "true", "--session-disk", "false", "--session-cache-mb", "999999999999999999999999",
            "--session-ram-bytes", "invalid", "--session-max-parked", "invalid", "--session-disk-bytes", "invalid"});
        check(!w.run(rc.app, invalid_cli).session.enabled, "baseline ignores malformed session CLI budgets");
    }
}

// Product profile: default changes nothing (same resolution as no --profile, lines only added after "app"),
// fast/quality never refuse, a pending row is listed and never applied, explicit settings win,
// --allow-pending runs a runnable pending row stamped unqualified. Generic resolver on a fake table too.
void test_d1_request_profile() {
    namespace ds = strix::deepseek41;
    namespace pr = strix::profile;
    const World w;
    static constexpr std::string_view device = "gfx1151|AMD Radeon 8060S Graphics|fixture";
    ds::PrefillOptions measured;
    measured.world = 2;
    measured.max_positions = 8192;
    measured.moe_chunk_rows = 4096;
    measured.row_split = false;
    measured.cone = false;
    measured.quality_head_rows = 64;
    auto composition = measured;
    ds::apply_d1_prefill(composition);
    check(composition.fast_attention && composition.fast_attention_flash && composition.fast_dense &&
          composition.fast_moe && composition.fast_moe_f16 && composition.fast_engram && composition.fast_shared &&
          composition.fast_i4 == 0 && composition.decoder_replay_rows == 0U && composition.decoder_replay_override,
          "D1 applies the complete gate arm atomically");
    {
        // The promotion key (CI-04): a known scope spells pack / route / ranks in the promotion execution only; the
        // ordinary execution does not change; an unknown scope spells no promotion key.
        constexpr std::string_view product = "gfx1151|AMD Radeon Graphics|cu40|mem137438953472|clk2900000|hip70253211|drv70253211";
        const auto plain = pd::prefill_executions(measured, 8128, 1U, product);
        auto scoped = measured;
        scoped.promotion = pr::PromotionScope{std::string(product), std::string(64, 'b'), "serve", 2U};
        const auto keyed = pd::prefill_executions(scoped, 8128, 1U, product);
        check(!plain.execution.empty() && plain.promotion.empty(), "no scope: no promotion execution");
        check(keyed.execution == plain.execution, "the scope does not change the ordinary execution");
        check(keyed.promotion.find("pack=" + std::string(64, 'b') + "|route=serve|ranks=2|ds41-1017-q2,") != std::string::npos,
              "known scope: the promotion execution spells pack, route and ranks before the settings");
        check(plain.execution.find("pack=") == std::string::npos && plain.execution.find("route=") == std::string::npos,
              "the ordinary execution carries no scope field");
        scoped.max_positions = 1134;
        const auto serve = pd::prefill_executions(scoped, 1134, 1U, product);
        scoped.promotion.route = "cli";
        const auto cli = pd::prefill_executions(scoped, 1134, 1U, product);
        check(serve.execution == cli.execution && serve.promotion.find("context=1134 lanes=1 chunk=1024 prefill_rows=1134") != std::string::npos &&
              cli.promotion.find("context=prompt lanes=1 chunk=1024 prefill_rows=prompt") != std::string::npos,
              "the CLI declares its prompt-sized allocation and the served route retains its numeric capacity");
        scoped.max_rows = 1134;
        check(pd::prefill_executions(scoped, 1134, 1U, product).promotion.find("context=1134") != std::string::npos,
              "an explicit CLI row limit is fixed even when it equals the prompt");
        check(!pd::promotion_key_wanted(nullptr) && pd::promotion_key_wanted("1"), "STRIX_PROMOTION_KEY=1 asks for the key");
    }
    for (const auto app : {pd::App::prefill, pd::App::serve}) {
        for (const char* tier : {"exact", "fast", "turbo"}) {
            std::vector<std::string> args{MODEL, "--rank", "0", "--transport",
                app == pd::App::prefill ? "usb4-auto" : "usb4auto", "--profile", tier};
            if (app == pd::App::serve)
                args.insert(args.end(), {"--slots", "1", "--context", "36864", "--no-prefix-cache"});
            const auto startup = w.run(app, args);
            const auto resolve = [&](std::uint64_t prompt, const ds::PrefillOptions& o, std::string_view product = {}, bool route = true) {
                return pd::resolve_prefill_profile(*startup.profile, o, prompt, 1U, product.empty() ? device : product, route)
                    .value_or(*startup.profile);
            };
            const auto hit = resolve(8128, measured);
            const bool expect_d1 = std::string_view(tier) != "exact";
            const auto draft = strix::ds41::fast_profile::draft_arms().identity();
            const auto* arms = hit.find("d1_draft_arms");
            check((arms != nullptr) == (expect_d1 && !draft.empty()), "arm receipt only on active D1");
            if (arms) {
                auto plain = hit;
                plain.entries.pop_back();
                check(arms->value == draft && hit.json().find(draft) != std::string::npos &&
                      plain.fingerprint() != hit.fingerprint(), "drafts distinguish rank vote and receipt");
            }
            {
                auto trial = args;
                trial.push_back("--allow-pending");
                const auto bench = w.run(app, trial);
                auto overlay = measured;
                overlay.max_positions = 16384U;
                overlay.hybrid_layers.assign(40U, true);
                for (const auto n : {4095U, 4096U, 8128U, 16384U}) {
                    const auto regular = resolve(n, overlay);
                    check(regular.find("d1_prefill")->value == (expect_d1 && n >= 4096U ? "1" : "0"),
                          "ordinary routed overlay keeps D1 prompt floor and EXACT bypass");
                }
                for (const auto n : {1023U, 1024U, 2047U, 2048U, 2900U, 6000U, 8127U, 8193U, 11900U, 12288U, 12289U}) {
                    const bool active = expect_d1 && n >= 1024U && n <= 12288U;
                    const auto r = pd::resolve_prefill_profile(*bench.profile, overlay, n, 1U, device, true);
                    check(r && !r->json().empty() && r->find("d1_prefill")->value == (active || (expect_d1 && n >= 4096U) ? "1" : "0") &&
                              r->find("decoder_replay")->value == (active ? "512" : "0") &&
                              (!active || r->find("decoder_replay")->status == pr::Status::unqualified),
                          "pending routed FAST and TURBO can benchmark D1 + R512 outside the band");
                    check(resolve(n, overlay).find("decoder_replay")->value == "0",
                          "routed replay outside the band needs explicit opt-in");
                }
                auto solo = measured;
                solo.world = 1U;
                solo.tp_attention = false;
                solo.max_positions = 32768U;
                for (const auto n : {1023U, 1024U, 2048U, 4095U, 4096U, 8127U, 8128U, 8192U, 8193U}) {
                    const auto pair = pd::resolve_prefill_profile(*bench.profile, measured, n, 1U, device, true);
                    if (n <= 8127U) {
                        const bool on = expect_d1 && n >= 1024U;
                        check(pair && pair->find("d1_prefill")->value == (on ? "1" : "0") &&
                              pair->find("decoder_replay")->value == (on ? "512" : "0") &&
                              (!on || pair->find("decoder_replay")->status == pr::Status::unqualified) &&
                              (!on || n >= 4096U || pair->find("d1_prefill")->status == pr::Status::unqualified),
                              "pending pair short D1 and replay");
                    }
                    const auto single = pd::resolve_prefill_profile(*bench.profile, solo, n, 1U, device, true);
                    const bool active = expect_d1 && n >= 1024U && n <= 8192U;
                    check(!pd::resolve_prefill_profile(*startup.profile, solo, n, 1U, device, true) &&
                          single.has_value() == active && (!active ||
                          (single->find("d1_prefill")->value == "1" && single->find("decoder_replay")->value == "512" &&
                           single->find("d1_prefill")->status == pr::Status::unqualified &&
                           single->find("decoder_replay")->status == pr::Status::unqualified)),
                          "single pending only, never inherits pair evidence");
                }
                check(!pd::resolve_prefill_profile(*bench.profile, solo, 2048U, 2U, device, true),
                      "single trial excludes multiple lanes");
            }
            // The R512 timing floor is 8,128 and TURBO nests FAST. D1 runs without replay on either side.
            const auto expect_replay = [&](std::uint64_t prompt) -> std::string_view {
                return expect_d1 && prompt >= 8128U && prompt <= 8192U ? "512" : "0";
            };
            check(hit.find("d1_prefill")->value == (expect_d1 ? "1" : "0"), "D1 matches the measured execution under FAST and TURBO");
            check(hit.find("decoder_replay")->value == expect_replay(8128), "R512 rides on the D1 band in FAST and TURBO");
            // The pair CLI / serve request (row split, exact cone, head1, automatic MoE chunk) binds the same band rows.
            ds::PrefillOptions native;
            native.world = 2;
            native.max_positions = 32768;
            for (std::uint64_t prompt : {4096U, 7994U, 8127U, 8128U, 8192U, 8193U, 32768U}) {
                const auto cli = resolve(prompt, native);
                check(cli.find("d1_prefill")->value == (expect_d1 ? "1" : "0") &&
                          cli.find("decoder_replay")->value == expect_replay(prompt),
                      "CLI and serve requests in the 8K and 32K bands take D1 under FAST and TURBO, R512 only in 8,128..8,192");
            }
            for (std::uint64_t prompt : {4095U, 32769U})
                check(resolve(prompt, native).find("d1_prefill")->value == "0" &&
                          resolve(prompt, native).find("decoder_replay")->value == "0",
                      "outside the measured bands the request keeps the previous route");
            if (expect_d1) {
                const auto identity = hit.fingerprint();
                check(pd::paired_d1(identity, identity) && !pd::paired_d1(identity, 0) &&
                      !pd::paired_d1(0, identity) && !pd::paired_d1(identity, identity ^ 1U),
                      "both ranks must agree to the same complete D1 route");
            }
            if (expect_d1)
                check(hit.find("d1_prefill")->ladder.find("D1 held-out 8K PASS") != std::string::npos,
                      "D1 receipt comes from the shared ladder");
            for (std::uint64_t prompt : {0U, 4095U, 8193U})
                check(resolve(prompt, measured).find("d1_prefill")->value == "0",
                      "D1 declines an unpriced prompt (8,193 exceeds the quality arms' 8,192 positions)");
            for (const auto change : {+[](ds::PrefillOptions& o) { o.fast_moe = true; },
                                     +[](ds::PrefillOptions& o) { o.decoder_replay_rows = 256; },
                                     +[](ds::PrefillOptions& o) { o.chunk_rows = 2048; },
                                     +[](ds::PrefillOptions& o) { o.attention_lanes = 2; },
                                     +[](ds::PrefillOptions& o) { o.world = 1; },
                                     +[](ds::PrefillOptions& o) { o.moe_chunk_rows = 2048; }}) {
                auto other = measured;
                change(other);
                check(resolve(8128, other).find("d1_prefill")->value == "0", "D1 requires measured shape and full composition");
            }
            {
                // trace only downloads after each layer's arithmetic: the quality runner's traced voted arm keeps D1
                auto traced = measured;
                traced.trace = true;
                check(resolve(8128, traced).find("d1_prefill")->value == (expect_d1 ? "1" : "0") &&
                          pd::prefill_profile_decline(*startup.profile, traced, 8128, device, true) ==
                              pd::prefill_profile_decline(*startup.profile, measured, 8128, device, true),
                      "trace is no term of the measured composition");
            }
            // ds_pfprof: the served geometry (slot_prefill_options: positions = --context, rows = the auto capacity,
            // DSpark's 128-row seed) resolves the same 8K cells as the CLI; every decline names its term.
            {
                ds::PrefillOptions served;
                served.world = 2;
                served.max_positions = 65536;
                served.max_rows = 32768;
                served.draft_rows = 128;
                auto short_prompt = served;
                short_prompt.max_positions = 36864;
                short_prompt.max_rows = 16384;
                for (const auto tokens : {1970U, 1971U, 1972U, 1973U, 1974U, 2048U}) {
                    const auto plan = resolve(tokens, short_prompt);
                    check(plan.find("d1_prefill")->value == "0" && pd::resolved_replay_rows(plan) == 0U,
                          "short served prompts keep the incumbent prefill route pending a versioned D1 promotion");
                }
                const auto band = pd::whole_prompt_band(*startup.profile);
                auto bounded = served;
                bounded.max_rows = 4096;
                const bool turbo = startup.profile->is_turbo();
                const bool voted = resolve(11935, bounded).find("d1_prefill")->value == "1";
                bounded.max_rows = 2048;
                check((resolve(11935, bounded).find("d1_prefill")->value == "1") == voted &&
                      pd::served_d1_piece(band, turbo, 0, 2048, 11935, 2048, false, false, false, 0) == turbo &&
                      pd::served_d1_piece(band, turbo, 10240, 11935, 11935, 2048, true, false, false, 0) == turbo &&
                      !pd::served_d1_piece(band, turbo, 0, 1024, 11935, 1024, false, false, false, 0),
                      "TURBO pieces admit 2048 rows and inherit the full prompt vote through the tail");
                bool admitted = false;
                unsigned at = 0;
                for (const auto end : {4096U, 8192U, 11935U}) {
                    admitted = pd::served_d1_piece(band, turbo, at, end, 11935, 4096, admitted, false, false, 0) && voted;
                    check(admitted == turbo, "only TURBO admits all capacity pieces including the 3743-row tail");
                    at = end;
                }
                check(!pd::served_d1_piece(band, turbo, 4096, 8192, 11935, 4096, false, false, false, 0) &&
                      !pd::served_d1_piece(band, turbo, 0, 4096, 11935, 4096, false, true, false, 0) &&
                      !pd::served_d1_piece(band, turbo, 0, 4096, 11935, 4096, false, false, true, 0) &&
                      !pd::served_d1_piece(band, turbo, 0, 4096, 11935, 4096, false, false, false, 1),
                      "native continuations, images, disk and bounded ticks cannot start D1 pieces");
                const auto piece = pd::served_piece_rows(2048U, 2048U, 1971U, band, 0U, false, false, false);
                check(piece == 2048U && pd::served_full_prompt(0U, 1971U, 1971U, false, false),
                      "the 2048-row capacity fallback still serves the short prompt as a whole");
                check(!band.covers(3000U), "short prompts remain outside the wide-piece policy");
                const auto s8 = resolve(8192, served);
                check(s8.find("d1_prefill")->value == (expect_d1 ? "1" : "0") &&
                          s8.find("decoder_replay")->value == expect_replay(8192),
                      "ds_pfprof: the served 8K geometry takes the CLI's D1 + R512 cells under FAST and TURBO");
                check(pd::prefill_profile_decline(*startup.profile, served, 8192, device, true).empty(),
                      "ds_pfprof: the served geometry is inside the measured composition");
                {
                    // P1-1: Expert-TP2 is admitted for D1 FAST/TURBO prefill alongside decode Expert-TP2.
                    auto served_tp = served;
                    served_tp.expert_tp = true;
                    check(pd::prefill_profile_decline(*startup.profile, served_tp, 8192, device, true).empty() &&
                              resolve(8192, served_tp).find("d1_prefill")->value == (expect_d1 ? "1" : "0"),
                          "P1-1: Expert-TP2 keeps D1 FAST/TURBO prefill without declining on expert-tp");
                }
                const auto named = [&](void (*change)(ds::PrefillOptions&), std::uint64_t prompt, std::string_view want) {
                    auto other = served;
                    change(other);
                    return pd::prefill_profile_decline(*startup.profile, other, prompt, device, true) == want &&
                           !pd::resolve_prefill_profile(*startup.profile, other, prompt, 1U, device, true);
                };
                check(named(+[](ds::PrefillOptions& o) { o.chunk_rows = 2048; }, 8192, "chunk_rows != 1024") &&
                          named(+[](ds::PrefillOptions& o) { o.max_positions = 4096; }, 8192, "prompt above max_positions") &&
                          named(+[](ds::PrefillOptions& o) { o.decoder_replay_rows = 256; }, 8192, "explicit decoder replay"),
                      "ds_pfprof: a declined served geometry names its first failing term");
                check(pd::prefill_profile_decline(*startup.profile, served, 8192, device, false) == "outside the measured execution route",
                      "ds_pfprof: an unmeasured route is named");
                ds::PrefillResult result;
                check(!result.reusable_d1(), "native states cannot seed a D1 continuation");
                result.d1_admitted = true;
                check(result.reusable_d1(), "ordinary D1 can seed a D1 continuation");
                result.decoder_replay_rows = 512U;
                check(!result.reusable_d1(), "a bounded decoder replay cannot seed ordinary D1");
                result.decoder_replay_rows = 0U;
                result.w4a4_mask = 2U;
                check(!result.reusable_d1(), "mixed expert arithmetic cannot seed ordinary D1");
                const ds::PrefillPrefix prefix{256U, 4096U};
                check(prefix.aligned(8192U, 8192U, 8U, std::array{4352U, 7936U}) &&
                      prefix.aligned(8192U, 8192U, 8U, {}) &&
                      !prefix.aligned(8192U, 8192U, 8U, std::array{4096U}) &&
                      !prefix.aligned(8192U, 8192U, 8U, std::array{4352U, 4352U}) &&
                      !prefix.aligned(8192U, 8192U, 8U, std::array{4360U}) &&
                      !prefix.aligned(8192U, 8192U, 8U, std::array{8192U}) &&
                      !prefix.aligned(8192U, 4096U, 8U, {}) &&
                      !ds::PrefillPrefix{256U, 4104U}.aligned(8192U, 8192U, 8U, {}) &&
                      !ds::PrefillPrefix{12U, 0U}.aligned(8192U, 8192U, 8U, {}) &&
                      !ds::PrefillPrefix{}.aligned(8192U, 8192U, 8U, {}),
                      "D1 prefix: ordered whole blocks inside a single capacity-bounded window-aligned suffix");
                check(pd::served_full_prompt(4096, 8192, 8192, false, true, true) &&
                      !pd::served_full_prompt(4096, 6144, 8192, false, true, true) &&
                      !pd::served_full_prompt(4096, 8192, 8192, true, false, true) &&
                      !pd::served_full_prompt(8192, 8192, 8192, false, true, true),
                      "D1 prefix: complete suffix only, never a partial unit, an image or an empty run");
                check(pd::served_route_decline(0, 8192, 8192, band, false, false, false) == nullptr,
                      "ds_pfprof: a fresh whole served prompt reaches the admission");
                if (expect_d1) {
                    const auto is = [](const char* got, std::string_view want) { return got != nullptr && want == got; };
                    check(is(pd::served_route_decline(0, 4096, 8192, band, false, false, false), "served route: prompt cut into pieces (capacity or cache capture)") &&
                              is(pd::served_route_decline(256, 8192, 8192, band, false, false, false), "served route: resumed from the prefix cache") &&
                              is(pd::served_route_decline(0, 8192, 8192, band, false, false, true), "served route: phase-B unit task") &&
                              is(pd::served_route_decline(0, 8192, 8192, band, false, true, false), "served route: disk tier"),
                          "ds_pfprof: a served request in the band that skips the admission names why");
                }
                check(pd::served_route_decline(0, 4096, 40000, band, false, false, false) == nullptr,
                      "ds_pfprof: outside the band nothing is declined");
            }
            check(resolve(8128, measured, "gfx1151|other product|fixture").find("d1_prefill")->value == "0" &&
                  resolve(8128, measured, device, false).find("d1_prefill")->value == "0",
                  "D1 declines an unmatched device or transport");
            auto off = w;
            off.env["STRIX_DS41_FAST_PREFILL"] = "0";
            const auto explicit_off = off.run(app, args);
            const auto off_d1 = pd::resolve_prefill_profile(*explicit_off.profile, measured, 8128, 1U, device, true).value_or(*explicit_off.profile);
            check(off_d1.find("d1_prefill")->value == "0" && off_d1.find("moe_relaxed")->value == "0",
                  "bundle OFF cannot leak standalone relaxed MoE");
            // Bands not sealed yet (promotion captures, --allow-pending): D1 FAST below its first row and TURBO R256 over FAST R512.
            if (expect_d1) {
                static constexpr std::string_view product = "gfx1151|AMD Radeon 8060S Graphics|cu40|mem131072|clk2900000|hip60342|drv1";
                auto scoped = measured;
                scoped.promotion = pr::PromotionScope{std::string(device), std::string(64, 'a'), "cli", 2U};
                auto pending_args = args;
                pending_args.push_back("--allow-pending");
                const auto pending = w.run(app, pending_args);
                const auto ends = [](const std::string& key, const std::string& tail) {
                    return key.size() >= tail.size() && key.compare(key.size() - tail.size(), tail.size(), tail) == 0;
                };
                const auto pending_key = [&](std::uint64_t prompt, const char* lever) {
                    const auto r = pd::resolve_prefill_profile(*pending.profile, scoped, prompt, 1U, product, true);
                    const auto* entry = r ? r->find(lever) : nullptr;
                    return entry == nullptr ? std::string{} : entry->promotion_reference;
                };
                if (std::string_view(tier) == "fast")
                    check(ends(pending_key(2000, "d1_prefill"), ";candidate=d1_prefill=1{ds41-prefill-d1-v1};tier=fast"),
                          "FAST D1 below 4,096 reports its promotion key");
                else
                    check(ends(pending_key(5000, "decoder_replay"), ";candidate=decoder_replay=256{ds41-replay-r256-v1};tier=turbo"),
                          "TURBO R256 reports its promotion key");
            }
        }
    }
}

void test_profile() {
    namespace pr = strix::profile;
    for (const auto app : {pd::App::rank, pd::App::batch, pd::App::prefill, pd::App::serve}) {
        const World w;
        const std::vector<std::string> plain_args{MODEL, "--rank", "0", "--transport", app == pd::App::prefill ? "usb4-auto" : "usb4auto"};
        const auto base = w.run(app, plain_args);
        for (const auto& spelled : {std::vector<std::string>{"--profile", "default"}, std::vector<std::string>{"--profile=default"}}) {
            auto args = plain_args;
            args.insert(args.end(), spelled.begin(), spelled.end());
            const auto d = w.run(app, args);
            check(d.args == base.args && d.set_env == base.set_env && d.unset_env == base.unset_env && d.notices == base.notices,
                  std::string(pd::app_name(app)) + ": --profile default == today's resolution");
            check(pd::describe(app, d) == pd::describe(app, base), "describe: --profile default == no --profile");
        }
        const auto d = pd::describe(app, base);
        const auto head = std::string("app ") + pd::app_name(app) + "\nprofile default\nprofile qualification qualified\n";
        check(d.rfind(head, 0) == 0, "describe: profile lines right after the app line");
        check(base.profile && base.profile->json().find("\"pending\":[]") != std::string::npos, "default: nothing pending");
        // The added explicit-only rows must not invalidate existing OFF pair identities.
        auto legacy = *base.profile;
        legacy.entries.resize(2);
        check(base.profile->fingerprint() == legacy.fingerprint(), "default: legacy OFF fingerprint");
        auto off_world = w;
        off_world.env["STRIX_DS41_FAST_ATTN"] = "0";
        off_world.env["STRIX_DS41_FAST_MOE"] = "0";
        off_world.env["STRIX_DS41_FAST_DENSE"] = "0";
        off_world.env["STRIX_DS41_FAST_PREFILL"] = "0";
        const auto explicit_off = off_world.run(app, plain_args);
        check(explicit_off.profile->fingerprint() == legacy.fingerprint(), "explicit OFF: legacy fingerprint");


        auto fast_args = plain_args;
        fast_args.insert(fast_args.end(), {"--profile", "fast"});
        const auto f = w.run(app, fast_args);
        auto prompt_tile = w;
        prompt_tile.env["STRIX_DS41_PROMPT_Q8_F16"] = "1";
        const auto q8_tile = prompt_tile.run(app, fast_args);
        check(q8_tile.profile->find("prompt_q8_f16")->value == "1" &&
              q8_tile.profile->fingerprint() != f.profile->fingerprint(), "explicit Q8 tile changes the pair identity");
        try {
            (void)prompt_tile.run(app, plain_args);
            check(false, "EXACT refuses the Q8 FP16 projection");
        } catch (const std::invalid_argument&) {}
        prompt_tile.env["STRIX_DS41_PROMPT_Q8_F16"] = "0";
        check(prompt_tile.run(app, fast_args).profile->fingerprint() == f.profile->fingerprint(),
              "explicit Q8 tile off keeps the incumbent pair identity");
        check(f.kv.tier == f.profile->profile && f.kv.tier_word() == std::string_view("fast") &&
                  f.kv.word() == "fp8" && !f.kv.changes_output(),
              "native FP8 KV receipt follows the resolved FAST tier");
        namespace kvp = strix::session::kv_precision;
        kvp::Request other_kv;
        kvp::set(other_kv, "bf16");
        try {
            (void)w.run(app, {MODEL, "--profile", "exact"}, other_kv);
            check(false, "EXACT refuses changing DeepSeek's native FP8 KV");
        } catch (const kvp::RequestError& error) {
            const std::string_view message(error.what());
            check(message.find("--kv bf16 refused") != std::string_view::npos &&
                      message.ends_with(kvp::receipt_line(base.kv)),
                  "non-native KV error carries DeepSeek's effective EXACT receipt");
        }
        auto turbo_args = plain_args;
        turbo_args.insert(turbo_args.end(), {"--profile", "turbo", "--allow-pending"});
        const auto turbo = w.run(app, turbo_args);
        const auto* i4 = turbo.profile->find("moe_iu4");
        check(i4 && i4->status == pr::Status::builtin && i4->value == "0",
              "IU4 is not a TURBO row (measured slower than FAST), even with --allow-pending");
        const auto* replay = turbo.profile->find("decoder_replay");
        check(replay && replay->value == "0" && replay->status == pr::Status::pending,
              "TURBO startup leaves R512 to the request's band receipt (test_d1_request_profile)");
        const auto* fast_replay = f.profile->find("decoder_replay");
        check(fast_replay && fast_replay->value == "0" && fast_replay->status == pr::Status::pending,
              "FAST startup leaves R512 to the request's band receipt (held-out gate v2 PASS)");
        auto i4_world = w;
        i4_world.env["STRIX_DS41_FAST_I4"] = "1";
        for (const auto* profile : {"fast", "turbo"}) {
            auto args = plain_args;
            args.insert(args.end(), {"--profile", profile});
            const auto explicit_i4 = i4_world.run(app, args);
            check(explicit_i4.profile->find("moe_iu4")->value == "1", "explicit IU4 runs as set");
            check(explicit_i4.profile->find("moe_relaxed")->value == "0", "explicit IU4 replaces the profile's relaxed MoE");
        }
        check(f.args == base.args && f.set_env == base.set_env,
              "unmeasured FAST startup exports the previous prefill route");
        const auto value_of = [](const std::vector<std::pair<std::string, std::string>>& set, const char* key) {
            for (const auto& [k, v] : set) if (k == key) return v;
            return std::string();
        };
        const char* marker = pr::environment({}, pr::kPresetEnv);
        const auto previous = marker ? std::optional<std::string>(marker) : std::nullopt;
        for (const char* name : {"exact", "fast", "turbo"}) {
            auto args = plain_args;
            args.insert(args.end(), {"--profile", name});
            const auto native = w.run(app, args);
            check(pr::export_environment(pr::kPresetEnv, "1"), "enable model preset marker");
            const auto preset = w.run(app, args);
            check(pr::export_environment(pr::kPresetEnv, previous ? previous->c_str() : ""), "restore model preset marker");
            check(preset.set_env == native.set_env && preset.profile->fingerprint() == native.profile->fingerprint(),
                  std::string(name) + " preset has native exports and identity");
            for (const char* row : {"fast_prefill", "engram_f16wmma", "shared_f16", "moe_f16wmma", "moe_relaxed",
                                    "decoder_replay", "moe_iu4"})
                check(preset.profile->find(row)->value == "0",
                      std::string(name) + " preset: startup cannot select " + row);
            const auto* d1 = preset.profile->find("d1_prefill");
            check(d1 && d1->value == "0" && (std::string_view(name) == "exact" || d1->status == pr::Status::pending),
                  std::string(name) + " preset: D1 waits for the actual request");
        }
        World sw = w;
        sw.env["STRIX_DS41_FAST_PREFILL"] = "1";
        const auto switch_run = sw.run(app, plain_args);
        check(value_of(switch_run.set_env, "STRIX_DS41_FAST_ATTN") == "2" &&
              value_of(switch_run.set_env, "STRIX_DS41_FAST_MOE") == "1" &&
              value_of(switch_run.set_env, "STRIX_DS41_FAST_DENSE") == "1" &&
              value_of(switch_run.set_env, "STRIX_DS41_FAST_DENSE_MIN_ROWS") == "128" &&
              value_of(switch_run.set_env, "STRIX_DS41_FAST_SHARED").empty(),
              "explicit legacy bundle keeps its historical three members");
        World sw0 = w;
        sw0.env["STRIX_DS41_FAST_PREFILL"] = "0";
        const auto f0 = sw0.run(app, fast_args);
        check(value_of(f0.set_env, "STRIX_DS41_FAST_ATTN").empty() && value_of(f0.set_env, "STRIX_DS41_FAST_DENSE").empty() &&
                  value_of(f0.set_env, "STRIX_DS41_FAST_PREFILL") == "0" &&
                  f0.profile->find("moe_relaxed")->value == "0" && f0.profile->find("d1_prefill")->value == "0",
              "fast: an explicit switch 0 wins over the profile");
        World ap = w;
        ap.env["STRIX_DS41_PROFILE_ALLOW_PENDING"] = "1";
        check(ap.run(app, fast_args).profile->find("d1_prefill")->value == "0", "--allow-pending does not force an unscoped D1 set");

        auto q_args = plain_args;
        q_args.insert(q_args.end(), {"--profile", "quality"});
        const auto q = w.run(app, q_args);
        check(q.args == base.args && q.set_env == base.set_env && q.notices.size() == base.notices.size() + 1U &&
                  q.profile->json().find("no quality rows") != std::string::npos, "quality: default plus one notice");

        World e = w;
        e.env["STRIX_DS41_FAST_ATTN"] = "0";
        const auto x = e.run(app, fast_args);
        check(x.profile->find("attention_f16wmma")->status == pr::Status::off, "explicit env wins over the profile");
    }
    {
        const World w;
        // Not a profile name: left untouched for the app's parser (e.g. the value of another option).
        const auto other = w.run(pd::App::rank, {MODEL, "--rank", "0", "--out", "--profile", "--profile=x"});
        check(has_arg(other, "--profile") && has_arg(other, "--profile=x") && other.profile->profile == pr::Name::standard,
              "a --profile token without a profile name stays in args");
        bool threw = false;
        try { (void)w.run(pd::App::rank, {MODEL, "--profile", "fast", "--profile", "default"}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "duplicate --profile is an argument error");
    }
    {
        // The serve entry's implicit preset (Effective): no word resolves as '--profile turbo'; an explicit word and
        // the baseline switch keep their tier.
        const World w;
        const std::vector<std::string> plain{MODEL, "--rank", "0", "--transport", "usb4auto"};
        auto turbo_args = plain;
        turbo_args.insert(turbo_args.end(), {"--profile", "turbo"});
        const auto implicit = w.run(pd::App::serve, plain, {}, pd::kImplicitServeProfile);
        const auto turbo = w.run(pd::App::serve, turbo_args);
        check(implicit.profile->profile == pr::Name::turbo && implicit.profile->fingerprint() == turbo.profile->fingerprint() &&
                  implicit.args == turbo.args && implicit.set_env == turbo.set_env,
              "serve: no --profile resolves the TURBO preset");
        check(w.run(pd::App::serve, plain).profile->profile == pr::Name::standard, "resolve: no implicit preset, no tier change");
        for (const char* word : {"exact", "default"}) {
            auto args = plain;
            args.insert(args.end(), {"--profile", word});
            check(w.run(pd::App::serve, args, {}, pd::kImplicitServeProfile).profile->profile == pr::Name::standard,
                  "serve: an explicit exact column wins over the implicit preset");
        }
        auto base_world = w;
        base_world.env["STRIX_DS41_BASELINE"] = "1";
        check(base_world.run(pd::App::serve, plain, {}, pd::kImplicitServeProfile).profile->profile == pr::Name::standard,
              "serve: the baseline switch keeps the exact tier");
        auto baseline_args = plain;
        baseline_args.push_back("--baseline");
        base_world.env["STRIX_DS41_BASELINE"] = "0";
        const auto cli_base = base_world.run(pd::App::serve, baseline_args, {}, pd::kImplicitServeProfile);
        check(cli_base.profile->profile == pr::Name::standard && !has_arg(cli_base, "--baseline") &&
                  env_of(cli_base).at("STRIX_DS41_BASELINE") == "1",
              "serve: CLI baseline overrides an inherited OFF and is consumed before app parsing");
        // --vision: the default piece is explicit (the app refuses --prefill-rows auto beside --vision).
        const auto rows_of = [](const pd::Resolved& r) {
            std::string out;
            for (std::size_t i = 0; i + 1U < r.args.size(); ++i)
                if (r.args[i] == "--prefill-rows") out = r.args[i + 1U];
            return out;
        };
        auto vision_args = plain;
        vision_args.insert(vision_args.end(), {"--vision", "vision.bin"});
        check(rows_of(w.run(pd::App::serve, plain)) == "auto", "serve: --prefill-rows auto by default");
        check(rows_of(w.run(pd::App::serve, vision_args)) == "512",
              "serve: --vision takes an explicit default piece");
        vision_args.insert(vision_args.end(), {"--prefill-rows", "auto"});
        check(rows_of(w.run(pd::App::serve, vision_args)) == "auto",
              "serve: an explicit --prefill-rows stays the user's beside --vision");
        vision_args.back() = "1024";
        const auto explicit_rows = w.run(pd::App::serve, vision_args);
        check(rows_of(explicit_rows) == "1024", "serve: an explicit numeric vision piece wins over defaults");
        const auto implicit_rows = w.run(pd::App::serve, {MODEL, "--vision", "vision.bin"});
        check(std::any_of(implicit_rows.notices.begin(), implicit_rows.notices.end(), [](const auto& n) {
                  return n.find("--vision: --prefill-rows 512 instead of auto") != std::string::npos;
              }), "serve: the implicit vision fallback is explained");
    }
    {
        static constexpr std::array<pr::Lever, 3> table{{
            {"env_ready", "X_READY", "", {"", "1", ""}, "0", pr::Kind::bit_changing, {true, true, true}, {true, true, true}, "", "0", "r1", false, {}, false, {}, {{{"0", "v1"}, {"1", "v1"}}}},
            {"env_pending", "X_PENDING", "", {"", "1", ""}, "0", pr::Kind::bit_changing, {true, false, true}, {true, true, true}, "big", "0", "p", false, {}, false, {}, {{{"0", "v1"}, {"1", "v1"}}}},
            {"cli_ready", "", "--rows", {"", "8192", ""}, "4096", pr::Kind::bit_changing, {true, true, true}, {true, true, true}, "", "", "r2", false, {}, false, {}, {{{"4096", "v1"}, {"8192", "v1"}, {"2048", "v1"}}}},
        }};
        constexpr pr::Regime measured{pr::Phase::prefill, 4096, 1, "fixture", "fixture-exec"};
        // Each row names the reference it was measured over (every lever, explicit settings included): env_ready is
        // timed with the explicit --rows 2048, with the explicit --rows 8192 (the profile's own cell, which an explicit
        // setting also holds in the arm below) and without, cli_ready over the FAST env_ready, without and with the
        // --allow-pending benchmark cell env_pending (which runs before it); env_ready also over the --allow-pending
        // execution it extends (env_pending and the untimed cli_ready cell run there as benchmark cells).
        constexpr std::array timing{
            pr::LadderRow{"env_ready", "1", pr::Name::fast, pr::Phase::prefill, "fixture", 4096, 4096, 1, 1, 1.10, 0.02,
                          "fixture/env-rows2048", false, {}, {}, "ladder-arm/v4;fixture-exec;env_ready=0{v1},env_pending=0{v1},cli_ready=2048{v1};candidate=env_ready=1{v1};tier=fast"},
            pr::LadderRow{"env_ready", "1", pr::Name::fast, pr::Phase::prefill, "fixture", 4096, 4096, 1, 1, 1.10, 0.02,
                          "fixture/env-rows8192", false, {}, {}, "ladder-arm/v4;fixture-exec;env_ready=0{v1},env_pending=0{v1},cli_ready=8192{v1};candidate=env_ready=1{v1};tier=fast"},
            pr::LadderRow{"env_ready", "1", pr::Name::fast, pr::Phase::prefill, "fixture", 4096, 4096, 1, 1, 1.10, 0.02,
                          "fixture/env", false, {}, {}, "ladder-arm/v4;fixture-exec;env_ready=0{v1},env_pending=0{v1},cli_ready=4096{v1};candidate=env_ready=1{v1};tier=fast"},
            pr::LadderRow{"cli_ready", "8192", pr::Name::fast, pr::Phase::prefill, "fixture", 4096, 4096, 1, 1, 1.10, 0.02,
                          "fixture/cli", false, {}, {}, "ladder-arm/v4;fixture-exec;env_ready=1{v1},env_pending=0{v1},cli_ready=4096{v1};candidate=cli_ready=8192{v1};tier=fast"},
            pr::LadderRow{"cli_ready", "8192", pr::Name::fast, pr::Phase::prefill, "fixture", 4096, 4096, 1, 1, 1.10, 0.02,
                          "fixture/cli-with-pending", false, {}, {}, "ladder-arm/v4;fixture-exec;env_ready=1{v1},env_pending=1{v1},cli_ready=4096{v1};candidate=cli_ready=8192{v1};tier=fast"},
            pr::LadderRow{"env_ready", "1", pr::Name::fast, pr::Phase::prefill, "fixture", 4096, 4096, 1, 1, 1.10, 0.02,
                          "fixture/env-with-pending", false, {}, {}, "ladder-arm/v4;fixture-exec;env_ready=0{v1},env_pending=1{v1},cli_ready=8192{v1};candidate=env_ready=1{v1};tier=fast"}};
        const pr::Engine engine{"test-pair", "X_ALLOW", table, false, {}, {}, {}, timing};
        std::map<std::string, std::string> env;
        const auto lookup = [&](const char* n) -> const char* { const auto it = env.find(n); return it == env.end() ? nullptr : it->second.c_str(); };
        std::vector<std::string> args{"m.gguf", "--profile", "fast", "--rows", "2048", "--other"};
        pr::Inputs in;
        in.env = lookup;
        pr::take_options(engine, args, in);
        check((args == std::vector<std::string>{"m.gguf", "--rows", "2048", "--other"}), "take_options keeps app options, drops --profile");
        auto r = pr::resolve(engine, in);
        check(r.find("env_ready")->status == pr::Status::pending, "ready env row declines with no known timing regime");
        in.regime = measured;
        r = pr::resolve(engine, in);
        check(r.find("env_ready")->status == pr::Status::set && r.find("env_ready")->value == "1", "ready env row applied");
        check(r.find("env_pending")->status == pr::Status::pending && r.find("env_pending")->target == "big", "pending row listed");
        check(r.find("cli_ready")->status == pr::Status::explicit_cli && pr::profile_args(r).empty(), "CLI wins; no profile arg added");
        pr::Pairs exported;
        pr::apply(r, [&](const char* k, const char* v) { exported.emplace_back(k, v); return true; });
        check((exported == pr::Pairs{{"X_READY", "1"}}), "apply exports only qualified env rows");
        in.cli.clear();
        env["X_ALLOW"] = "1";
        r = pr::resolve(engine, in);
        check(r.find("env_pending")->status == pr::Status::unqualified && r.qualification() == "unqualified: env_pending",
              "allow-pending runs a runnable pending row, stamped unqualified");
        check((pr::profile_args(r) == std::vector<std::string>{"--rows", "8192"}), "CLI-only ready row becomes an argument");
        std::vector<std::string> legacy{"--profile", "--x"};
        pr::Inputs li;
        pr::take_options(engine, legacy, li);
        check(legacy.size() == 2U && !li.profile, "a bare --profile is left for the app");
        check(pr::json_string(std::string("a\"b\\") + '\n' + '\x01') == "\"a\\\"b\\\\\\n\\u0001\"", "json escaping");
        // Rank agreement: a fake control channel hands each side the other's 32 bytes.
        const auto pair_check = [&](const pr::Resolution& a, const pr::Resolution& b) {
            std::array<std::byte, 32> from_a{}, from_b{};
            bool a_ok = true, b_ok = true;
            try { pr::check_peer(b, [&](std::span<const std::byte> out, std::span<std::byte>) { std::copy(out.begin(), out.end(), from_b.begin()); }); }
            catch (const std::runtime_error&) {}
            try { pr::check_peer(a, [&](std::span<const std::byte> out, std::span<std::byte> peer) {
                std::copy(out.begin(), out.end(), from_a.begin()); std::copy(from_b.begin(), from_b.end(), peer.begin()); }); }
            catch (const std::runtime_error&) { a_ok = false; }
            try { pr::check_peer(b, [&](std::span<const std::byte>, std::span<std::byte> peer) { std::copy(from_a.begin(), from_a.end(), peer.begin()); }); }
            catch (const std::runtime_error&) { b_ok = false; }
            return a_ok && b_ok;
        };
        env.erase("X_ALLOW");
        pr::Inputs fast_in, default_in, allow_in, explicit_in;
        fast_in.env = default_in.env = allow_in.env = explicit_in.env = lookup;
        fast_in.profile = allow_in.profile = explicit_in.profile = pr::Name::fast;
        fast_in.regime = allow_in.regime = explicit_in.regime = measured;
        allow_in.allow_pending = true;
        explicit_in.cli = {{"cli_ready", "8192"}};
        const auto rf = pr::resolve(engine, fast_in), rd0 = pr::resolve(engine, default_in), ra = pr::resolve(engine, allow_in),
                   rx = pr::resolve(engine, explicit_in);
        check(pair_check(rf, rf) && pair_check(rd0, rd0), "same profile on both ranks: agree");
        // The explicit value runs in every tier, so env_ready is decided by the row measured with --rows 8192.
        check(pair_check(rf, rx), "an explicit value equal to the profile's is the same run (its own matching receipt)");
        check(!pair_check(rf, rd0) && !pair_check(rf, ra), "fast vs default, or --allow-pending on one rank only: refused");
        bool threw = false;
        std::vector<std::string> typo{"m", "--profile", "fastt"};
        pr::Inputs ti;
        try { pr::take_options(engine, typo, ti); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "--profile fastt is an argument error");
        std::vector<std::string> session{"m", "--profile", "a:p.u32:4"};
        pr::take_options(engine, session, ti);
        check(session.size() == 3U, "--profile NAME:PROMPT:STEPS stays for the app");
    }
}

void test_common_adapter() {
    namespace pr = strix::profile;
    for (const auto& rc : receipts) {
        const auto args = plain(rc);
        check(pd::default_items().size() == pd::baseline_off_items().size(), "shared defaults table covers baseline exports");
        for (const auto& row : pd::default_items()) {
            World w;
            const auto plain_result = w.run(rc.app, args);
            for (const auto& e : plain_result.set_env) check(e.first != row.env, "plain defaults leave code builtin untouched");
            w.env[row.env] = row.off;
            auto result = w.run(rc.app, args);
            check(env_of(result).count(row.env) == 0, "individual OFF remains explicit: " + std::string(row.name));
            w.env["STRIX_DS41_BASELINE"] = "1";
            result = w.run(rc.app, args);
            auto expected = pd::baseline_off_items();
            expected.erase(std::remove_if(expected.begin(), expected.end(), [&](const auto& e) { return e.first == row.env; }), expected.end());
            check(result.set_env == expected, "baseline preserves individual OFF and every other row: " + std::string(row.name));
            for (const char* value : {"", "1"}) {
                w.env[row.env] = value;
                const bool automatic_transport = row.env == strix::ds41::decode_xport_lever.env && *value == '\0';
                check(w.run(rc.app, args).set_env == (automatic_transport ? pd::baseline_off_items() : expected),
                      "baseline overrides automatic transport and preserves other explicit empty/ON: " + std::string(row.name));
            }
        }
        const auto result = World{}.run(rc.app, args);
        const auto unknown = pd::host_receipt(rc.app, result);
        check(unknown.engine == "deepseek41-pair" && unknown.implementation == pd::app_name(rc.app), "known pair host provenance");
        check(unknown.identity.arithmetic_contract.empty() && unknown.identity.model_sha256.empty() && unknown.identity.pack_hash.empty() &&
              unknown.identity.table_hash.empty() && unknown.identity.state_format.empty() && unknown.identity.prefill_lineage.empty() &&
              unknown.identity.reduction_plan.empty() && unknown.build.empty() && unknown.kernel.empty() && unknown.device.empty() && unknown.topology.empty(),
              "pair unknown execution/asset/numerical fields remain empty");
        check(unknown.digests == pr::Pairs{{"profile_fingerprint", pr::hex_identity(result.profile->fingerprint())}}, "pair host profile digest");
        for (const char* contract : {"ds41-exact-v1", "ds41-expert-tp2-i1152-v1", "ds41-moe-relaxed-v1"}) {
            pr::NumericalIdentity identity;
            identity.arithmetic_contract = contract;
            identity.prefill_lineage = "caller-admitted-lineage";
            const auto receipt = pd::host_receipt(rc.app, result, identity);
            check(receipt.identity.id() == identity.id() && receipt.identity.arithmetic_contract == contract, "preserve actual admitted pair identity");
            check(receipt.witness() == "strix-engine-witness " + receipt.json() + "\n", "canonical pair host witness");
        }
    }
    // A pair lever with both override routes: CLI > environment > profile > builtin.
    static constexpr pr::Lever lever{"override", "TEST_OVERRIDE", "--override", {"", "1", ""}, "builtin",
        pr::Kind::exact, {true, true, true}, {true, true, true}, "", "0", "host-test", false, {}, false, {}, {{{"builtin", "v1"}, {"1", "v1"}, {"0", "v1"}}}};
    const pr::Engine engine{"pair-test", "", std::span(&lever, 1)};
    std::map<std::string, std::string> values;
    pr::Inputs inputs;
    inputs.env = [&](const char* key) -> const char* { const auto i = values.find(key); return i == values.end() ? nullptr : i->second.c_str(); };
    check(pr::resolve(engine, inputs).find("override")->value == "builtin", "builtin precedence");
    inputs.profile = pr::Name::fast;
    check(pr::resolve(engine, inputs).find("override")->value == "1", "profile beats builtin");
    values["TEST_OVERRIDE"] = "env";
    check(pr::resolve(engine, inputs).find("override")->value == "env", "env beats profile");
    inputs.cli = {{"override", "first"}, {"override", "last"}};
    check(pr::resolve(engine, inputs).find("override")->value == "last", "last CLI beats env");
    inputs.cli.clear(); values["TEST_OVERRIDE"] = "";
    check(pr::resolve(engine, inputs).find("override")->status == pr::Status::explicit_env, "pair keeps explicit empty profile env");
    // Every qualification combination, including provisional ahead of ready.
    for (const bool ready : {false, true}) for (const bool runnable : {false, true})
    for (const bool allow : {false, true}) for (const bool provisional : {false, true}) {
        auto row = lever;
        row.ready[1] = ready; row.runnable[1] = runnable; row.provisional[1] = provisional;
        const pr::Engine test_engine{"pair-admission", "", std::span(&row, 1)};
        pr::Inputs test_inputs; test_inputs.profile = pr::Name::fast; test_inputs.allow_pending = allow;
        test_inputs.env = [](const char*) -> const char* { return nullptr; };
        const auto resolution = pr::resolve(test_engine, test_inputs);
        const auto expected = !ready && !((provisional || allow) && runnable) ? pr::Status::pending :
            provisional ? pr::Status::provisional : ready ? pr::Status::set : pr::Status::unqualified;
        check(resolution.find("override")->status == expected, "pair admission ready/runnable/allow/provisional");
        check(resolution.find("override")->value == (expected == pr::Status::pending ? "builtin" : "1"), "pair refused column retains builtin");
    }
}

// ONE RESOLVER: STRIX_DS41_DECODE_XPORT resolves to the same transport for the CLI apps and the server, through the
// same rule the engine applies (strix/ds41_decode_xport.hpp), and a bad value is refused at startup.
void test_decode_xport() {
    namespace ds = strix::ds41;
    const std::pair<const char*, const char*> cases[] = {
        {nullptr, "channel (default)"}, {"", "channel (default)"}, {"communicator", "communicator (explicit)"}, {"channel", "channel (explicit)"},
        {"0", "communicator (explicit)"}, {"1", "channel (explicit)"}};
    for (const auto& [value, expected] : cases) {
        World w;
        if (value) w.env[std::string(ds::decode_xport_lever.env)] = value;
        const auto engine = ds::decode_xport_choice(value);
        for (const auto app : {pd::App::rank, pd::App::batch, pd::App::serve}) {
            const auto r = w.run(app, plain(receipts[0]));
            check(r.decode_xport == expected, std::string("decode xport ") + pd::app_name(app) + " " + (value ? value : "unset") + ": " +
                                                  r.decode_xport);
            check(r.decode_xport.rfind(ds::decode_xport_name(engine.on), 0) == 0,
                  std::string("decode xport: engine and ") + pd::app_name(app) + " disagree");
            check(pd::describe(app, r).find("decode_xport " + std::string(expected)) != std::string::npos,
                  std::string("decode xport: effective config of ") + pd::app_name(app));
        }
    }
    World bad;
    bad.env[std::string(ds::decode_xport_lever.env)] = "fast";
    bool refused = false;
    try {
        (void)bad.run(pd::App::serve, plain(receipts[0]));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "decode xport: an unknown value is refused");
    check(ds::decode_xport_lever.exactness == strix::lever::Exactness::bitwise && ds::decode_xport_lever.default_on,
          "decode xport: bitwise lever, channel by default");
    World base;
    base.env["STRIX_DS41_BASELINE"] = "1";
    const auto b = base.run(pd::App::serve, plain(receipts[0]));
    check(env_of(b)["STRIX_DS41_DECODE_XPORT"] == "0" && b.decode_xport == "communicator (baseline)", "decode xport: STRIX_DS41_BASELINE=1 sets the communicator");
    for (const char* value : {"", "0", "1", "communicator", "channel"}) {
        for (const auto app : {pd::App::rank, pd::App::batch, pd::App::serve}) {
            World inherited;
            inherited.env["STRIX_DS41_BASELINE"] = "1";
            inherited.env["STRIX_DS41_DECODE_XPORT"] = value;
            const auto resolved = inherited.run(app, plain(receipts[0]));
            for (const auto& [key, exported] : resolved.set_env) inherited.env[key] = exported;
            const auto actual = ds::decode_xport_choice(inherited.env.at("STRIX_DS41_DECODE_XPORT").c_str());
            const bool expected_channel = std::string_view(value) == "1" || std::string_view(value) == "channel";
            check(actual.on == expected_channel, "baseline applied exports preserve explicit values and override empty");
            check(resolved.decode_xport.starts_with(ds::decode_xport_name(actual.on)),
                  "baseline inspection agrees with engine after applying exports");
        }
    }
    for (const bool selected : {false, true}) {
        for (const bool actual : {false, true}) {
            for (const bool logits : {false, true}) {
                bool rejected = false;
                try { ds::check_decode_xport_step(selected, actual, logits); }
                catch (const std::runtime_error&) { rejected = true; }
                check(rejected == (selected && !actual && logits), "logit qualification refuses Channel fallback");
            }
        }
    }
}

}  // namespace

void test_pending_weights_inspection() {
    for (const auto app : {pd::App::rank, pd::App::serve}) {
        try {
            const auto r = World{}.run(app, {MODEL, "--rank", "0", "--transport", "usb4auto", "--profile", "turbo",
                                           "--turbo-weights", "onfly", "--print-effective-config"});
            const auto text = pd::describe(app, r);
            check(r.print_only && r.profile && !r.profile->weights.honoured(), "pending weights inspect without admission");
            check(text.find("onfly") != std::string::npos && text.find("pending") != std::string::npos,
                  "inspection displays requested weights and pending reason");
            bool refused = false, exported = false;
            try { strix::profile::apply(*r.profile, [&](const char*, const char*) { exported = true; return true; }); }
            catch (const std::invalid_argument&) { refused = true; }
            check(refused && !exported, "execution refuses pending weights before exporting");
        } catch (const std::exception& e) {
            check(false, std::string("pending weight inspection threw: ") + e.what());
        }
    }
}

// prompt_q8_f16 layer admission (deepseek41::prompt_q8_f16_at): the approximate-layer window, the pinned exact
// decoder layers and the FP16 backend bound it exactly as they bound the FP16 dense form; off admits no layer.
void test_prompt_q8_layer_window() {
    using strix::deepseek41::PrefillOptions;
    using strix::deepseek41::prompt_q8_f16_at;
    PrefillOptions o;
    for (std::uint32_t layer : {0U, 20U, 39U})
        check(!prompt_q8_f16_at(o, layer), "prompt Q8 FP16 off: every layer keeps the exact route");
    o.prompt_q8_f16 = true;
    for (std::uint32_t layer : {0U, 20U, 39U})
        check(prompt_q8_f16_at(o, layer), "prompt Q8 FP16 on, default window: every layer admitted");
    o.approx_layer_first = 4U;
    o.approx_layer_end = 12U;
    check(!prompt_q8_f16_at(o, 3U), "window [4, 12): layer 3 below the window keeps the exact route");
    check(prompt_q8_f16_at(o, 4U), "window [4, 12): first layer admitted");
    check(prompt_q8_f16_at(o, 11U), "window [4, 12): last layer admitted");
    check(!prompt_q8_f16_at(o, 12U), "window [4, 12): end layer keeps the exact route");
    check(!prompt_q8_f16_at(o, 39U), "window [4, 12): layer above keeps the exact route");
    check(!prompt_q8_f16_at(o, 8U, 8U) && prompt_q8_f16_at(o, 7U, 8U),
          "bounded replay pin from layer 8: pinned layers keep the exact route");
    check(!prompt_q8_f16_at(o, 4U, 0U), "pin from layer 0: no layer admitted");
    o.approx_layer_first = 5U;
    o.approx_layer_end = 5U;
    check(!prompt_q8_f16_at(o, 5U), "empty window: no layer admitted");
    o.approx_layer_first = 0U;
    o.approx_layer_end = PrefillOptions{}.approx_layer_end;
    o.fp16_dense = true;
    check(!prompt_q8_f16_at(o, 0U), "FP16 backend on: the prompt projection declines");
    // Sweep: admission is exactly the window membership (fp16_at in src/hip_deepseek41_prefill.hip reads the same fields).
    PrefillOptions w;
    w.prompt_q8_f16 = true;
    w.approx_layer_first = 2U;
    w.approx_layer_end = 6U;
    for (std::uint32_t layer = 0U; layer < 10U; ++layer)
        check(prompt_q8_f16_at(w, layer) == (layer >= w.approx_layer_first && layer < w.approx_layer_end),
              "prompt Q8 FP16 admission equals the approximate-layer window, layer " + std::to_string(layer));
}

// The shared family multipliers this engine does not bind (strix/family_unbound_levers.hpp): one resolver for the
// rank, the batch, the prefill and the server, so a set switch is refused by name or recorded for all of them.
void test_unbound_levers() {
    for (const auto& rc : receipts) {
        const auto name = std::string(pd::app_name(rc.app));
        World plain_world;
        const auto plain_run = plain_world.run(rc.app, plain(rc));
        check(plain_run.declines.empty() && pd::describe(rc.app, plain_run).find("strix-decline/v1") == std::string::npos,
              name + ": unset multipliers leave the resolution unchanged");
        World drafts;
        drafts.env["STRIX_BLOCK_DRAFT_BURST"] = "1";
        drafts.env["STRIX_PAGED_TRIGRAM_LOOKUP"] = "1";
        const auto declined = drafts.run(rc.app, plain(rc));
        check(declined.declines.size() == 2U && declined.args == plain_run.args && declined.set_env == plain_run.set_env,
              name + ": the draft switches are declined and change nothing else");
        const std::string text = pd::describe(rc.app, declined);
        check(text.find("decline strix-decline/v1 lever=STRIX_BLOCK_DRAFT_BURST requested=1 effective=0 origin=backend "
                        "regime=\"family=deepseek41 route=device forward\"") != std::string::npos &&
                  text.find("decline strix-decline/v1 lever=STRIX_PAGED_TRIGRAM_LOOKUP requested=1 effective=0 origin=backend "
                            "regime=\"family=deepseek41 route=device forward\"") != std::string::npos,
              name + ": the effective config states the declines");
        const auto refusal = [&](const char* key, const char* value) -> std::string {
            World w;
            w.env[key] = value;
            try {
                (void)w.run(rc.app, plain(rc));
            } catch (const std::invalid_argument& e) {
                return e.what();
            }
            return {};
        };
        for (const char* mode : {"exact_bf16", "fast_f16v", "fast_hybrid_int8", "turbo_int8"})
            check(refusal("STRIX_PAGED_KV_MODE", mode).find(std::string("STRIX_PAGED_KV_MODE=") + mode) != std::string::npos,
                  name + ": paged KV " + mode + " is refused by name");
        const std::string pack = refusal("STRIX_ROT_LUT_PACK", "/packs/x.pack");
        check(pack.find("STRIX_ROT_LUT_PACK=/packs/x.pack refused: deepseek41 binds no rot-lut family pack") != std::string::npos &&
                  pack.find("STRIX_HYBRID_ROT_LUT_PACK") != std::string::npos,
              name + ": a rot-lut family pack is refused and the overlay switch is named");
        check(refusal("STRIX_PAGED_KV_MODE", "off").empty(), name + ": paged KV off passes");
    }
}

void test_engram_chunks() {
    namespace ds = strix::ds41;
    ds::set_engram_tp(-1);
    for (unsigned rows = 1; rows <= 8; ++rows)
        check(ds::engram_tp(rows) && ds::engram_chunk_rows(rows) == rows,
              "Engram TP default covers 1..8 rows in a single chunk");
    check(!ds::engram_tp(9), "Engram TP default stays capped at 8 rows");
    ds::set_engram_tp(1);
    for (unsigned rows = 9; rows <= 16; ++rows) {
        const auto first = ds::engram_chunk_rows(rows);
        check(ds::engram_tp(rows) && first == 8 && ds::engram_chunk_rows(rows - first) == rows - 8,
              "Engram TP splits every wide step into eight rows and its tail");
    }
    check(!ds::engram_tp(0) && ds::engram_tp(8) && !ds::engram_tp(17), "Engram TP boundaries");
    ds::set_engram_tp(2);
    check(ds::engram_tp(1) && !ds::engram_tp(9), "Engram r1 excludes wide steps");
    ds::set_engram_tp(0);
    check(!ds::engram_tp(1) && !ds::engram_tp(16), "Engram TP off");
    ds::set_engram_tp(-1);
}

void test_dense_decline() {
    World w;
    const auto run = [&](const char* tier) { return w.run(pd::App::serve, {MODEL, "--profile", tier}); };
    const auto declined = [](const pd::Resolved& r) { return contains(r.profile->declined_levers_json(), "dense_format"); };
    w.files.erase(PACKS + "/c-u6.gguf");
    check(!declined(run("fast")), "complete trellis pair prevents Q8 decline");
    w.dirs.erase(PACKS + "/ours-K5");
    for (const auto* tier : {"fast", "turbo"}) {
        const auto r = run(tier);
        check(declined(r) && contains(r.profile->json(), "Q8_0") &&
                  contains(pd::describe(pd::App::serve, r), "lever=dense_format requested=U6/trellis effective=Q8_0 origin=load"),
              "incomplete packs report Q8 in profile JSON and effective config");
    }
    check(!declined(run("exact")), "exact does not request packed dense");
    w.env["STRIX_DS41_DENSE_U6"] = "1";
    check(!declined(run("fast")), "onfly U6 prevents Q8 decline");
    check(declined(w.run(pd::App::serve, {MODEL, "--profile", "fast", "--dense-u6-onfly=off"})),
          "explicit onfly off restores Q8 reporting");
    w.env.clear();
    check(!declined(w.run(pd::App::serve, {MODEL, "--profile", "fast", "--dense-u6-onfly"})),
          "serve onfly opt-in prevents Q8 decline");
    w.files.insert(PACKS + "/c-u6.gguf");
    check(!declined(run("turbo")), "overlay prevents Q8 decline");
}

void test_checkpoint_1214_guard() {
    const std::string model1214 = MD + "/DeepSeek-V4.1-Flash-1214-Q2.gguf";
    const std::string draft1214 = MD + "/DeepSeek-V4.1-Flash-1214-DSpark-MXFP4.gguf";
    {
        // P0-1 + P0-3: 1214 sharing a directory with unversioned 1017 packs and 1017 DSpark must decline all three.
        World w;
        w.files.insert(model1214);
        const auto r = w.run(pd::App::serve, {model1214, "--rank", "0", "--transport", "usb4auto"});
        const auto e = env_of(r);
        const auto fast = w.run(pd::App::serve, {model1214, "--profile", "fast"});
        check(contains(fast.profile->declined_levers_json(), "checkpoint revision mismatch"), "stale packs report dense decline");
        check(!e.count("STRIX_DS41_OVERLAY") && !e.count("STRIX_DS41_CB4"), "1214 declines unversioned 1017 c-u6.gguf");
        check(!e.count("STRIX_DS41_TRELLIS") && !e.count("STRIX_DS41_TRELLIS_MIX"), "1214 declines unversioned 1017 ours-K4/K5");
        check(contains(packs_line(r, "overlay"), "overlay source=declined"), "1214 overlay provenance declined");
        check(contains(packs_line(r, "trellis"), "trellis source=declined"), "1214 trellis provenance declined");
        check(!has_arg(r, "--dspark"), "1214 does not auto-load 1017-DSpark-MXFP4.gguf");
    }
    {
        // P0-1 + P0-3: when 1214-stamped packs and 1214-DSpark exist alongside 1017-DSpark, 1214 selects its own.
        World w;
        w.files.insert({model1214, draft1214});
        const std::string rev1214(strix::deepseek41::pinned_source_revision_1214);
        w.gguf_revisions[model1214] = rev1214;
        w.gguf_revisions[PACKS + "/c-u6.gguf"] = rev1214;
        w.gguf_revisions[draft1214] = rev1214;
        w.gguf_revisions[DRAFT] = std::string(strix::deepseek41::pinned_source_revision);
        w.trellis_revisions[PACKS + "/ours-K4"] = rev1214;
        w.trellis_revisions[PACKS + "/ours-K5"] = rev1214;
        const auto r = w.run(pd::App::serve, {model1214, "--rank", "0", "--transport", "usb4auto"});
        const auto e = env_of(r);
        check(value_of(e, "STRIX_DS41_OVERLAY") == PACKS + "/c-u6.gguf", "1214 accepts 1214-stamped c-u6.gguf");
        check_mixb(e, "1214 accepts 1214-stamped ours-K4/K5");
        check(flags(r.args).at("--dspark") == draft1214, "1214 selects 1214-DSpark-MXFP4.gguf over 1017-DSpark");
    }
    {
        // B1 1214 dense 4.5 bpw overlay discovery: coexists with unversioned 1017 c-u6.gguf in packs/,
        // explicit only on every tier.
        const std::string rev1214(strix::deepseek41::pinned_source_revision_1214);
        const std::string lm4 = PACKS + "/c-lm4-1214.gguf";
        World w;
        w.files.insert({model1214, lm4});
        w.gguf_revisions[model1214] = rev1214;
        w.gguf_revisions[lm4] = rev1214;
        {
            World bundled = w;
            const auto u6 = PACKS + "/c-u6-1214.gguf";
            for (const auto& pack : {u6, PACKS + "/c-nl4-1214.gguf", PACKS + "/c-cb4-1214.gguf"}) {
                bundled.files.insert(pack);
                bundled.gguf_revisions[pack] = rev1214;
            }
            const auto defaults = bundled.run(pd::App::serve, {model1214, "--rank", "0", "--transport", "usb4auto"});
            check(value_of(env_of(defaults), "STRIX_DS41_OVERLAY") == u6,
                  "default profile keeps U6 with all three unqualified packs present");
        }
        for (const char* prof : {"fast", "turbo"}) {
            const auto r = w.run(pd::App::serve, {model1214, "--profile", prof, "--rank", "0", "--transport", "usb4auto"});
            const auto e = env_of(r);
            check(!e.count("STRIX_DS41_OVERLAY"), "unqualified overlay requires explicit selection");
            World explicit_pack = w;
            explicit_pack.env["STRIX_DS41_OVERLAY"] = lm4;
            const auto chosen = explicit_pack.run(pd::App::serve, {model1214, "--profile", prof, "--rank", "0", "--transport", "usb4auto"});
            check(contains(packs_line(chosen, "overlay"), "source=explicit path=" + lm4) &&
                  contains(pd::describe(pd::App::serve, chosen), std::string("tier=") + prof + " unqualified"),
                  "explicit overlay reports pending gate and tier");
        }
        {
            const auto exact = w.run(pd::App::serve, {model1214, "--profile", "exact", "--rank", "0", "--transport", "usb4auto"});
            const auto ee = env_of(exact);
            check(!ee.count("STRIX_DS41_OVERLAY") && !ee.count("STRIX_DS41_CB4"),
                  "1214 EXACT does not auto-admit 4.5 bpw c-lm4-1214.gguf");
        }
        {
            World wb = w;
            wb.env["STRIX_DS41_BASELINE"] = "1";
            const auto base = wb.run(pd::App::serve, {model1214, "--profile", "fast", "--rank", "0", "--transport", "usb4auto"});
            const auto eb = env_of(base);
            check(!eb.count("STRIX_DS41_OVERLAY") && !eb.count("STRIX_DS41_CB4"),
                  "1214 baseline does not auto-admit 4.5 bpw c-lm4-1214.gguf");
        }
        {
            World wbad = w;
            wbad.gguf_revisions[lm4] = std::string(strix::deepseek41::pinned_source_revision);
            const auto bad = wbad.run(pd::App::serve, {model1214, "--profile", "fast", "--rank", "0", "--transport", "usb4auto"});
            const auto ebad = env_of(bad);
            check(!ebad.count("STRIX_DS41_OVERLAY") && !ebad.count("STRIX_DS41_CB4"),
                  "1214 fast declines c-lm4-1214.gguf stamped with 1017 revision");
            check(contains(packs_line(bad, "overlay"), "overlay source=declined"), "1214 bad-revision lm4 reports declined");
        }
    }
    {
        // P0-4: --hetero-listen defaults --prefill-path rows so TAIL does not load FRONT layers,
        // and prefill_profile_decline rejects first_layer != 0.
        World w;
        const auto r = w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto",
                                              "--hetero-listen", "127.0.0.1:7841", "--hetero-token-file", "/tmp/tok"});
        check(flags(r.args).at("--prefill-path") == "rows", "hetero-listen defaults --prefill-path rows");
        strix::deepseek41::PrefillOptions o;
        o.world = 2U;
        o.first_layer = 22U;
        o.layers = 40U;
        const auto fast = w.run(pd::App::serve, {MODEL, "--profile", "fast"});
        check(pd::prefill_profile_decline(*fast.profile, o, 8192U, "gfx1151|AMD Radeon 8060S Graphics|fixture", true) == "layers",
              "prefill_profile_decline rejects partial first_layer");
    }
}

// use_profile (the prefill quality runner's voted arm): records the tier as the process profile without Effective.
// Last: it replaces this process's profile.
void test_use_profile() {
    namespace pr = strix::profile;
    const char* before = std::getenv("STRIX_DS41_BASELINE");
    const auto& fast = pd::use_profile(pr::Name::fast);
    check(fast.profile == pr::Name::fast && &pd::profile_resolution() == &fast && pd::profile_json() == fast.json(),
          "use_profile records the FAST tier as the process profile");
    check(pd::whole_prompt_band(pd::profile_resolution()).max == 32768U, "the recorded FAST tier binds the D1 band to 32,768");
    check(std::getenv("STRIX_DS41_BASELINE") == before, "use_profile changes no environment");
}

static void test_rot_lut_routes() {
    std::uint32_t ids[]{2, 1, 1, 0}, counts[]{3, 2}, experts[]{0, 1, 2}, begins[]{0, 1, 3, 4};
    std::uint32_t rows[]{1, 0, 1, 0}, slots[]{3, 1, 2, 0}, scratch[5]{};
    strix::ds41::BuildRoutesView built{};
    built.ids = ids;
    built.rows = 2;
    built.top_k = 2;
    built.end = 3;
    built.counts = counts;
    built.experts = experts;
    built.begins = begins;
    built.rows_out = rows;
    built.slots = slots;
    const strix::core::rot_lut325::CompactPairsLaunch original{
        ids, 4, 2, 0, 3, 0, scratch, scratch, scratch, scratch, scratch, nullptr};
    auto plan = original;
    check(bind_rot_lut_routes(plan, built) && plan.count == counts && plan.experts == experts &&
          plan.begins == begins && plan.rows == rows && plan.slots == slots, "borrow complete batch CSR");
    for (unsigned group = 0; group < *plan.count; ++group)
        for (auto i = plan.begins[group]; i < plan.begins[group + 1]; ++i)
            check(ids[plan.slots[i]] == plan.experts[group] && plan.slots[i] / 2 == plan.rows[i], "scatter to original slot");
    plan = original;
    plan.tile_rows = 32;
    check(!bind_rot_lut_routes(plan, built), "32-row walk keeps compact launch");
    plan.tile_rows = 64;
    check(!bind_rot_lut_routes(plan, built), "BM64 requires its cold list");
    unsigned cold[4]{};
    plan.short_groups = cold;
    check(bind_rot_lut_routes(plan, built) && plan.count == scratch && plan.experts == scratch &&
          plan.begins == scratch && plan.short_groups == cold && plan.rows == rows && plan.slots == slots,
          "BM64 borrows payload with independent descriptors and cold list");
    plan = original;
    plan.first = built.first = 1;
    check(!bind_rot_lut_routes(plan, built), "global expert ids cannot index a local bank");
    built.base = built.first;
    for (const unsigned n : {16U, 24U, 32U, 63U}) {
        built.rows = n;
        plan.assignments = n * built.top_k;
        check(bind_rot_lut_routes(plan, built), "untiled verify can borrow rank-local expert IDs");
    }
    plan = original;
    built.rows = 2;
    built.base = built.first = 0;
    built.slots = nullptr;
    check(!bind_rot_lut_routes(plan, built) && plan.count == scratch && plan.slots == scratch, "incomplete CSR leaves fallback intact");
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--print-effective-config") {
        pd::Effective effective(pd::App::serve, argc, argv, {});
        return 1;  // Inspection must exit successfully before returning here.
    }
    test_rot_lut_routes();
    test_pending_weights_inspection();
    test_unbound_levers();
    test_engram_chunks();
    test_dense_decline();
    test_decode_xport();
    test_equivalence();
    test_serve_route();
    test_off_switches();
    test_fallbacks();
    test_session_defaults();
    test_session_off_settings();
    test_profile();
    test_d1_request_profile();
    test_common_adapter();
    test_prompt_q8_layer_window();
    test_checkpoint_1214_guard();
    test_use_profile();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("deepseek41 pair defaults: receipt equivalence (rank, batch, prefill, serve), off switches, fallbacks, profiles PASS\n");
    return 0;
}
