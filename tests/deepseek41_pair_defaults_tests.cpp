#include "strix/deepseek41_prefill.hpp"
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/ds41_decode_xport.hpp"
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
    {pd::App::batch, CU6 + " " + TRB, "--layers 40 --tp-attention --engram-direct --draft $DRAFT", "usb4auto"},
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

    pd::Resolved run(pd::App app, const std::vector<std::string>& args,
                     const strix::session::kv_precision::Request& kv_request = {}) const {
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
        return pd::resolve(app, args, [this](const char* n) -> const char* {
            const auto it = env.find(n);
            return it == env.end() ? nullptr : it->second.c_str();
        }, p, build, kv_request);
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
        check(env_of(r) == env_of(rc.env), name + ": environment == receipt EXTRA_ENV\n" + pd::describe(rc.app, r));
        auto want = flags(words(MODEL + " --rank 0 --transport " + rc.transport + " --connect-timeout 60 " + rc.args));
        auto got = flags(r.args);
        for (const auto& [k, v] : code_defaults(rc.app)) {
            if (want.count(k) && want[k] == v && !got.count(k)) want.erase(k);
        }
        check(got == want, name + ": arguments == receipt argv (modulo unchanged code defaults)\n" + pd::describe(rc.app, r));
        check(r.args.front() == MODEL, name + ": MODEL stays the first argument");
    }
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
    {
        const World w;
        const auto r = w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--no-dspark"});
        check(!has_arg(r, "--dspark") && !has_arg(r, "--dspark-vocab"), "serve: --no-dspark");
        check(!has_arg(w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--no-mtp"}), "--dspark"), "serve: --no-mtp");
        // explicit flags come after the defaults, so the parsers keep the user's value
        const auto s = w.run(pd::App::serve, {MODEL, "--rank", "0", "--transport", "usb4auto", "--slots", "4", "--prefill-path", "rows",
                                              "--dspark-vocab", "full", "--peer-timeout", "60", "--prefill-rows", "4096"});
        const auto f = flags(s.args);
        check(f.at("--slots") == "4" && f.at("--prefill-path") == "rows" && f.at("--dspark-vocab") == "full" &&
                  f.at("--peer-timeout") == "60" && f.at("--prefill-rows") == "4096",
              "serve: explicit flags win\n" + pd::describe(pd::App::serve, s));
        check(std::count(s.args.begin(), s.args.end(), "--dspark-vocab") == 1, "serve: an explicit --dspark-vocab is not doubled");
    }
}

void test_fallbacks() {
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
        check(!has_arg(w.run(pd::App::batch, {MODEL, "--mode", "batch"}), "--draft"), "explicit plain batch remains plain");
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
            check(off.print_only && off.args == original.args && off.set_env == original.set_env && !off.session.enabled,
                  "off-path settings preserve execution and inspection");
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
            const std::vector<std::string> args{MODEL, "--rank", "0", "--transport",
                app == pd::App::prefill ? "usb4-auto" : "usb4auto", "--profile", tier};
            const auto startup = w.run(app, args);
            const auto resolve = [&](std::uint64_t prompt, const ds::PrefillOptions& o, std::string_view product = {}, bool route = true) {
                return pd::resolve_prefill_profile(*startup.profile, o, prompt, 1U, product.empty() ? device : product, route)
                    .value_or(*startup.profile);
            };
            const auto hit = resolve(8128, measured);
            const bool expect_d1 = std::string_view(tier) != "exact";
            // Held-out gate v2: R=512 passes FAST in 4,096..8,192; TURBO nests the FAST cell. 8,193..32,768
            // keeps D1 without replay until its gate completes.
            const auto expect_replay = [&](std::uint64_t prompt) -> std::string_view {
                return expect_d1 && prompt >= 4096U && prompt <= 8192U ? "512" : "0";
            };
            check(hit.find("d1_prefill")->value == (expect_d1 ? "1" : "0"), "D1 matches the measured execution under FAST and TURBO");
            check(hit.find("decoder_replay")->value == expect_replay(8128), "R512 rides on the D1 band in FAST and TURBO");
            // The pair CLI / serve request (row split, exact cone, head1, automatic MoE chunk) binds the same band rows.
            ds::PrefillOptions native;
            native.world = 2;
            native.max_positions = 32768;
            for (std::uint64_t prompt : {4096U, 8192U, 8193U, 32768U}) {
                const auto cli = resolve(prompt, native);
                check(cli.find("d1_prefill")->value == (expect_d1 ? "1" : "0") &&
                          cli.find("decoder_replay")->value == expect_replay(prompt),
                      "CLI and serve requests in the 8K and 32K bands take D1 under FAST and TURBO, R512 only <= 8,192");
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

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--print-effective-config") {
        pd::Effective effective(pd::App::serve, argc, argv, {});
        return 1;  // Inspection must exit successfully before returning here.
    }
    test_pending_weights_inspection();
    test_decode_xport();
    test_equivalence();
    test_off_switches();
    test_fallbacks();
    test_session_defaults();
    test_session_off_settings();
    test_profile();
    test_d1_request_profile();
    test_common_adapter();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("deepseek41 pair defaults: receipt equivalence (rank, batch, prefill, serve), off switches, fallbacks, profiles PASS\n");
    return 0;
}
