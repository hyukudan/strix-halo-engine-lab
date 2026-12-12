// strix-inkling2-mini-pair: Inkling 2 Mini prefill on two ranks, decode on one (disaggregated placement).
// The model is looped (layers 6..17 run three passes, 48 visits), so the cut key is the VISIT ordinal
// (core::LoopedLayers::run(a, first, last)), not the physical layer: stage 0 runs visits [0, K), stage 1 [K, 48).
// Every visit's state (KV rows + convolution histories) stays with its stage during the prefill; the seam carries the
// transient rows the walk holds at K (mini_seam_layout: residual, core entry, residual blocks, previous-pass messages).
// The weights are replicated (the whole model fits on one node), so after the prefill stage 0 relays its visits' state
// once to stage 1 (the head, which already has the first token) and stage 1 decodes alone at one-node cost.
// Execution is the shared pair route (strix/pair/first_token.hpp prefill_relay: pair hello, two-stage flow shop over
// pair::Pipe with the one-node chunk tail rule, relay_state); the cut comes from the shared balance planner over the
// per-visit costs; transport and topology are the shared ones.
// Modes: --placement pair (default with --rank), --placement single (one rank: the same decoder and windows, the
// reference), --self-cut K1[,K2..] (one device: the uncut run, then for each K the prompt as [0,K) -> seam through host
// with the rest of the activation arena poisoned -> [K,48), and every stage-0 visit state exported, NaN-poisoned and
// imported; ids and decode logits must be equal).
// Home: specific = app glue (Inkling binding); the seam layout and visit range hooks live in src/inkling2; windows,
// pipeline, hello, relay, planner, transport and topology are shared.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2/inkling2_mini_resident_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

#include "inkling2/inkling2_mini_schedule.hpp"
#include "strix/device/topology.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/cooperative_head_hip.hpp"
#include "strix/pair/executable_identity.hpp"
#include "dist/cooperative_slots_hip.hpp"
#include "core/bf16_lm_head_greedy_hip.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/balance.hpp"
#include "strix/pair/chain_topology.hpp"
#include "strix/hip_check.hpp"
#include "strix/pair/first_token.hpp"
#include "strix/serve/serial_generation_cli.hpp"
#include "xport/hip_pipe_staging.hpp"

namespace {
using namespace strix::inkling2;
namespace layers = strix::pair::layers;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

long sysfs_sclk_mhz() {
    for (int c = 0; c < 4; ++c) {
        std::ifstream f("/sys/class/drm/card" + std::to_string(c) + "/device/pp_dpm_sclk");
        std::string line, best;
        while (std::getline(f, line)) if (line.find('*') != std::string::npos) best = line;
        if (!best.empty()) return std::atol(best.c_str() + best.find(' ') + 1);
    }
    return 0;
}
struct ClockSampler {   // average sclk over a phase (receipt: GPU clock beside every timing)
    std::atomic<bool> run{true};
    std::atomic<long> sum{0}, n{0};
    std::thread t{[this] { while (run) { sum += sysfs_sclk_mhz(); ++n; std::this_thread::sleep_for(std::chrono::milliseconds(100)); } }};
    long stop() { run = false; t.join(); return n ? sum / n : 0L; }
};

unsigned parse_u32(const std::string& s) {
    std::size_t used = 0;
    const auto v = std::stoul(s, &used);
    if (used != s.size() || v > 0xffffffffUL) throw std::invalid_argument("not an unsigned 32-bit number: " + s);
    return static_cast<unsigned>(v);
}
std::vector<unsigned> parse_list(const std::string& s) {
    std::vector<unsigned> r;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        const auto b = t.find_first_not_of(" \t\r\n");
        if (b != std::string::npos) r.push_back(parse_u32(t.substr(b, t.find_last_not_of(" \t\r\n") + 1U - b)));
    }
    return r;
}
std::vector<unsigned> read_ids(std::string arg) {
    if (!arg.empty() && arg[0] == '@') {
        std::ifstream f(arg.substr(1));
        if (!f) throw std::invalid_argument("cannot read " + arg.substr(1));
        arg.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    return parse_list(arg);
}
std::uint64_t fnv_bytes(const void* p, std::size_t n, std::uint64_t h = 14695981039346656037ULL) {
    for (std::size_t i = 0; i < n; ++i) { h ^= static_cast<const unsigned char*>(p)[i]; h *= 1099511628211ULL; }
    return h;
}
// Checkpoint identity for the pair hello: names and sizes of the checkpoint's files (both ranks must load the same
// files; a content hash of tens of GB per run is not affordable here). Four FNV lanes formatted as 64 hex digits.
std::string checkpoint_identity(const std::string& dir) {
    std::map<std::string, std::uintmax_t> files;
    if (std::filesystem::is_regular_file(dir)) files[std::filesystem::path(dir).filename().string()] = std::filesystem::file_size(dir);
    else
        for (const auto& e : std::filesystem::directory_iterator(dir))
            if (e.is_regular_file()) files[e.path().filename().string()] = e.file_size();
    std::array<std::uint64_t, 4> lane{1, 2, 3, 4};
    for (auto& h : lane) {
        h = fnv_bytes(&h, sizeof(h));
        for (const auto& [name, size] : files) { h = fnv_bytes(name.data(), name.size(), h); h = fnv_bytes(&size, sizeof(size), h); }
    }
    char hex[65];
    std::snprintf(hex, sizeof(hex), "%016llx%016llx%016llx%016llx", static_cast<unsigned long long>(lane[0]),
                  static_cast<unsigned long long>(lane[1]), static_cast<unsigned long long>(lane[2]),
                  static_cast<unsigned long long>(lane[3]));
    return hex;
}

struct Args {
    std::string checkpoint, ids, placement = "auto", transport = "usb4auto", peer, self_cut;
    unsigned gen = 32, width = kMiniCliPrefillRows, tail = 0, positions = 0, repeat = 1, port = 29670, cut = 0;
    bool tail_set = false, pipe_profile = false;
    bool coop_head = false, coop_slots = false;
    strix::dist::coop::WireMode wire = strix::dist::coop::WireMode::exact_slots;
    int legacy_rank = -1;
};

// The prefill windows of the one-node decoder (the same chunks as MiniResidentDecoder::prefill).
std::vector<layers::Window> prompt_windows(MiniResidentDecoder& d, std::size_t prompt, unsigned width) {
    return layers::windows(prompt, width, d.prefill_tail_for(prompt));
}

struct Run { std::vector<unsigned> ids; std::uint64_t logits_fnv = 0; double prefill_ms = 0, decode_ms = 0; long mhz = 0; };

// Decode `gen` tokens on the whole model from `first` (prefill done); ids + FNV of every decode step's logits.
void decode_alone(MiniResidentDecoder& d, unsigned first, unsigned gen, Run& r) {
    d.set_visit_range(0U, kLogicalVisits);
    std::vector<float> logits(kOutputVocabulary);
    r.ids.assign(1U, first);
    ClockSampler clk;
    const auto t = Clock::now();
    for (unsigned s = 1; s < gen; ++s) {
        r.ids.push_back(d.decode(r.ids.back(), logits));
        r.logits_fnv = fnv_bytes(logits.data(), logits.size() * sizeof(float), r.logits_fnv);
    }
    r.decode_ms = ms_since(t);
    r.mhz = clk.stop();
}

// One-rank prefill through the visit-range hooks with cuts {0, k, 48} (k = 0: uncut). Between the stages the seam images
// go through host memory while the whole activation arena is poisoned, and stage 0's visit states are exported
// and imported over a NaN-poisoned visit (whole ring), so a missing seam image or state region shows as a bit difference.
Run run_cut(MiniResidentDecoder& d, const std::vector<unsigned>& prompt, unsigned width, unsigned gen, unsigned k) {
    Run r;
    d.rewind();
    const auto ws = prompt_windows(d, prompt.size(), width);
    const auto stream = d.stream();
    unsigned token = 0;
    const auto t0 = Clock::now();
    for (std::size_t w = 0; w < ws.size(); ++w) {
        const std::span<const unsigned> ids(prompt.data() + ws[w].start, ws[w].rows);
        const bool last = w + 1U == ws.size();
        if (k == 0U) { d.set_visit_range(0U, kLogicalVisits); token = d.prefill_window(ids, last); continue; }
        d.set_visit_range(0U, k);
        (void)d.prefill_window(ids, false);
        d.reopen_window(ws[w].rows);   // stage 1 appends the same positions (one frontier advance per window)
        const auto seam = mini_seam_layout(k);
        const std::size_t image = std::size_t(ws[w].rows) * kHiddenWidth;
        std::vector<float> host(seam.count * image);
        for (unsigned j = 0; j < seam.count; ++j)
            strix::hip_check(hipMemcpyAsync(host.data() + j * image, d.seam_arena() + seam.images[j] * image,
                                             image * sizeof(float), hipMemcpyDeviceToHost, stream), "seam save");
        strix::hip_check(hipMemsetAsync(d.seam_arena(), 0xff, image * kMiniResidentImages * sizeof(float), stream), "poison");
        for (unsigned j = 0; j < seam.count; ++j)
            strix::hip_check(hipMemcpyAsync(d.seam_arena() + seam.images[j] * image, host.data() + j * image,
                                             image * sizeof(float), hipMemcpyHostToDevice, stream), "seam load");
        d.synchronize();
        d.set_visit_range(k, kLogicalVisits);
        token = d.prefill_window(ids, last);
    }
    d.synchronize();
    r.prefill_ms = ms_since(t0);
    for (unsigned v = 0; v < k; ++v) {   // relay round trip of stage 0's state (export, clear, import)
        std::vector<std::byte> img(d.visit_state_bytes(v));
        d.export_visit_state(v, img);
        d.poison_visit_state(v);   // whole ring / cache and histories NaN: only the exported rows come back
        d.import_visit_state(v, img);
    }
    decode_alone(d, token, gen, r);
    return r;
}

void print_run(const char* what, const Run& r, std::size_t prompt) {
    std::printf("%s: prefill %zu tokens %.1f ms = %.1f tok/s; decode %.2f ms/token (sclk %ld MHz); logits fnv %016llx; ids",
                what, prompt, r.prefill_ms, double(prompt) * 1000.0 / r.prefill_ms,
                r.ids.size() > 1U ? r.decode_ms / double(r.ids.size() - 1U) : 0.0, r.mhz,
                static_cast<unsigned long long>(r.logits_fnv));
    for (const auto t : r.ids) std::printf(" %u", t);
    std::printf("\n");
}

std::unique_ptr<MiniResidentDecoder> load(const Args& a) {
    const auto t = Clock::now();
    auto d = std::make_unique<MiniResidentDecoder>(a.checkpoint, a.positions, a.width, false,
                                                   !(a.coop_head || a.coop_slots) && MiniForwardBackend::default_step_graphs,
                                                   strix::weight::RoleStorage{},
                                                   0U, false, 1U, a.tail);
    std::printf("load time %.1f s; chunk %u tail capacity %u (levers: decoder defaults)\n", ms_since(t) / 1000.0, a.width,
                d->prefill_tail_rows());
    return d;
}

// Cut from the shared balance planner over the per-visit costs: every visit runs the same shapes (attention + routed
// MoE over the same rows); the head (final norm + LM head row) is the last stage's tail.
unsigned planned_cut() {
    const std::vector<double> visit(kLogicalVisits, 1.0);
    const std::array<std::span<const double>, 2> costs{visit, visit};
    const auto split = strix::pair::balance_chain(std::span<const std::span<const double>>(costs), 0.0,
                                                  [](std::uint32_t) { return true; });
    return split.cuts.at(0);
}

std::unique_ptr<strix::dist::Transport> open_link(const strix::device::Topology& t, bool i_am_lower, const Args& a) {
    strix::dist::OpenTransportOptions o;
    o.usb.rank = i_am_lower ? 0U : 1U;
    std::string spec = a.transport;
    const auto port = std::to_string(strix::pair::chain::line_port(a.port, 0U));
    if (spec == "tcp") {
        std::string host = t.nodes.at(0).host;
        if (host.empty()) host = a.peer;
        if (!i_am_lower && host.empty()) throw std::invalid_argument("tcp link needs the host of rank 0 (topology host or --peer)");
        spec = i_am_lower ? "tcp-listen:" + port : "tcp-connect:" + host + ":" + port;
        o.usb.timeout = std::chrono::milliseconds(120000);
    } else if (spec != "usb4auto") {
        throw std::invalid_argument("--transport must be usb4auto or tcp");
    }
    return strix::dist::open_transport(spec, o).host;
}

std::string gpu_arch() {
    hipDeviceProp_t p{};
    int dev = 0;
    strix::hip_check(hipGetDevice(&dev), "device");
    strix::hip_check(hipGetDeviceProperties(&p, dev), "properties");
    std::string arch = p.gcnArchName;
    return arch.substr(0, arch.find(':'));
}
// No prefill seam or state relay on the stateless routes. The two arms
// are independent experiments against the uncut greedy pair reference.
int cooperative_run(MiniResidentDecoder& d, const strix::device::Topology& topo, const Args& a,
                    const std::vector<unsigned>& prompt) {
    namespace coop = strix::dist::coop;
    const auto rank = topo.local_rank;
    const auto& weights = d.step_program_weights();
    const auto stream = d.stream();
    strix::pair::PairHello hello;
    hello.protocol = 0x49434831U;
    hello.rank = rank;
    hello.executable_sha256 = strix::pair::executable_identity().bytes;
    hello.model_sha256 = strix::pack_content_identity(a.checkpoint).bytes;
    strix::pair::set_gpu_arch(hello, gpu_arch());
    hello.context = a.positions;
    hello.max_rows = a.coop_slots ? coop::max_rows : 1U;
    hello.contract = {kHiddenWidth, kOutputVocabulary, kExperts, kExpertsPerToken, a.gen, a.width,
                      a.coop_head ? 1U : 2U, fnv_bytes(prompt.data(), prompt.size() * sizeof(unsigned)),
                      static_cast<unsigned>(a.wire)};
    auto opened = coop::open_cooperative_channel(&topo, rank, a.transport);
    auto& link = opened.host;
    strix::dist::PairAbortOnUnwind guard(link.get(), rank);
    if (link) (void)strix::pair::exchange_hello(hello, [&](auto out, auto in) { link->exchange(out, in); });
    std::unique_ptr<coop::HipHead> head;
    using Slots = coop::CooperativeSlots<MiniMoeConfig>;
    std::unique_ptr<Slots> slots;
    if (a.coop_head) {
        if (weights.compact_head_bound()) throw std::invalid_argument("cooperative head requires BF16 weights");
        const auto matrix = MiniResidentModel::unembed(weights);
        if (matrix.size() != std::size_t{kVocabulary} * kHiddenWidth)
            throw std::invalid_argument("unexpected unembedding geometry");
        head = std::make_unique<coop::HipHead>(opened, rank, kOutputVocabulary, 1U, sizeof(float) * kHiddenWidth,
            coop::HipHead::Project{},
            [matrix](coop::Slice slice, const void* input, unsigned rows, strix::ExecutionBufferAddress work, void* queue) {
                strix::core::enqueue_bf16_softcap_greedy(static_cast<const float*>(input),
                    matrix.data() + std::size_t{slice.first} * kHiddenWidth, kHiddenWidth, slice.count,
                    rows, kLogitSoftcap, work, static_cast<hipStream_t>(queue));
            });
        if (rank == 1U) { head->serve(stream); return 0; }
    } else if (link) {
        const auto policy = Slots::calibrate(opened, topo, stream);
        slots = std::make_unique<Slots>(opened, rank, [&](unsigned layer) { return weights.experts(layer); },
            policy, a.wire, coop::SlotBalance{},
            [&](unsigned layer) { return d.step_program_backend().cooperative_pretile(layer); });
        std::fprintf(stderr, "cooperative EP2 prediction %s wire=%s admits_r1=%u\n", policy.link.describe().c_str(),
                     a.wire == coop::WireMode::exact_slots ? "exact_slots" : "fast_bf16_reduce",
                     slots->admits_rows(1) ? 1U : 0U);
        if (rank == 1U) { slots->serve(stream); return 0; }
    }
    auto run = run_cut(d, prompt, a.width, 1U, 0U);
    struct UnbindSlots {
        MiniResidentDecoder& decoder;
        bool active;
        ~UnbindSlots() {
            if (!active) return;
            try { decoder.synchronize(); } catch (...) {}
            decoder.step_program_backend().set_cooperative_slots(nullptr);
        }
    } unbind_slots{d, bool(slots)};
    if (slots) d.step_program_backend().set_cooperative_slots(slots.get());
    unsigned paired = 0;
    const auto start = Clock::now();
    for (unsigned i = 1; i < a.gen; ++i) {
        if (head) {
            const auto hidden = d.decode_hidden(run.ids.back());
            std::array<coop::Candidate, 1> pick{};
            if (head->select(hidden.data(), stream, pick) == coop::Route::split) ++paired;
            run.ids.push_back(pick.front().id);
        } else {
            run.ids.push_back(d.decode(run.ids.back()));
            if (slots) slots->check();
        }
    }
    d.synchronize();
    run.decode_ms = ms_since(start);
    if (head) head->stop();
    if (slots) {
        unbind_slots.active = false;
        d.step_program_backend().set_cooperative_slots(nullptr);
        slots->stop();
    }
    std::printf("inkling-coop-v1 owner=0 prefill_ms=%.3f decode_ms=%.3f split_heads=%u split_visits=%llu ids",
                run.prefill_ms, run.decode_ms, paired, static_cast<unsigned long long>(slots ? slots->split_visits() : 0U));
    for (auto id : run.ids) std::printf(" %u", id);
    std::puts("");
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    auto topo_cli = strix::device::take_topology_command_line(argc, argv);
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + s);
            return argv[++i];
        };
        if (s == "--checkpoint") a.checkpoint = next();
        else if (s == "--prompt-ids") a.ids = next();
        else if (s == "--generate") a.gen = std::max(1U, parse_u32(next()));
        else if (s == "--prefill-chunk") a.width = parse_u32(next());
        else if (s == "--tail") { a.tail = parse_u32(next()); a.tail_set = true; }
        else if (s == "--positions") a.positions = parse_u32(next());
        else if (s == "--repeat") a.repeat = std::max(1U, parse_u32(next()));
        else if (s == "--placement") a.placement = next();
        else if (s == "--cut") a.cut = parse_u32(next());
        else if (s == "--transport") a.transport = next();
        else if (s == "--peer") a.peer = next();
        else if (s == "--port") a.port = parse_u32(next());
        else if (s == "--rank") a.legacy_rank = int(parse_u32(next()));
        else if (s == "--coop-head") a.coop_head = true;
        else if (s == "--coop-ep2-slots") a.coop_slots = true;
        else if (s == "--coop-wire") {
            const auto value = next();
            if (value == "exact_slots") a.wire = strix::dist::coop::WireMode::exact_slots;
            else if (value == "fast_bf16_reduce") a.wire = strix::dist::coop::WireMode::fast_bf16_reduce;
            else throw std::invalid_argument("--coop-wire expects exact_slots or fast_bf16_reduce");
        }
        else if (s == "--self-cut") a.self_cut = next();
        else if (s == "--pipe-profile") a.pipe_profile = true;   // per-window seam transfer ms (stderr)
        else throw std::invalid_argument("unknown flag " + s);
    }
    if (a.checkpoint.empty() || a.ids.empty() || a.width == 0U)
        throw std::invalid_argument("usage: --checkpoint DIR --prompt-ids @FILE [--generate 32] [--prefill-chunk N] [--tail N] "
                                    "[--positions N] [--repeat 2] [--placement auto|pair|single] [--cut K] "
                                    "[--topology FILE --node ID | --rank R] [--transport usb4auto|usb4gpu|tcp] [--peer HOST] [--coop-head|--coop-ep2-slots [--coop-wire exact_slots|fast_bf16_reduce]] | --self-cut K1[,K2..]");
    if (!a.coop_slots && a.wire != strix::dist::coop::WireMode::exact_slots)
        throw std::invalid_argument("reduced wire needs --coop-ep2-slots");
    if ((a.coop_head || a.coop_slots) && (a.coop_head == a.coop_slots || !a.self_cut.empty() ||
        (a.transport != "usb4auto" && a.transport != "usb4gpu") || a.repeat != 1U || a.cut || a.pipe_profile || a.placement == "single"))
        throw std::invalid_argument("choose --coop-head or --coop-ep2-slots, usb4auto or usb4gpu, one fresh pair run");
    const auto prompt = read_ids(a.ids);
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    // The one-node command line's sizing (serial_generation_cli.cpp run): the chunk clamped to the prompt, the tail = the
    // prompt's own remainder when it is at most chunk / divisor. A fixed chunk / divisor tail made the device chunk
    // capacity (chunk + tail) exceed a short context (9116 + 16 positions at chunk 8192: VisitCachePlan refused it).
    const auto prompt_rows = static_cast<std::uint32_t>(prompt.size());
    const auto size_prefill = [&] {
        a.width = std::min(a.width, prompt_rows);
        if (!a.tail_set)
            a.tail = strix::serve::prefill_tail_rows(prompt_rows, a.width,
                mini_prefill_schedule_from_env(true, strix::profile::Name::standard).tail_divisor);
    };
    if (!a.positions) a.positions = static_cast<unsigned>(prompt.size()) + a.gen;
    if (a.positions < prompt.size() + a.gen) throw std::invalid_argument("--positions below prompt + generated tokens");
    const unsigned cut = a.cut ? a.cut : planned_cut();
    if (cut == 0U || cut >= kLogicalVisits) throw std::invalid_argument("--cut must be 1..47");

    if (!a.self_cut.empty()) {   // one device: identity of the visit-range hooks, the seam and the state export/import
        size_prefill();
        auto d = load(a);
        const auto ref = run_cut(*d, prompt, a.width, a.gen, 0U);
        print_run("self-cut uncut", ref, prompt.size());
        int bad = 0;
        for (const auto k : parse_list(a.self_cut)) {
            if (k == 0U || k >= kLogicalVisits) throw std::invalid_argument("--self-cut K must be 1..47");
            const auto r = run_cut(*d, prompt, a.width, a.gen, k);
            const bool same = r.ids == ref.ids && r.logits_fnv == ref.logits_fnv;
            bad += !same;
            std::printf("self-cut k=%u (seam %u images, %zu B/row): ids %s, decode logits %s; prefill %.1f ms\n", k,
                        mini_seam_layout(k).count, mini_seam_layout(k).row_bytes(), r.ids == ref.ids ? "IDENTICAL" : "DIFFER",
                        r.logits_fnv == ref.logits_fnv ? "IDENTICAL" : "DIFFER", r.prefill_ms);
        }
        std::printf("self-cut verdict: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 4 : 0;
    }

    const auto topo = strix::device::start_topology(topo_cli, a.legacy_rank, a.transport);
    std::printf("%s\n", strix::device::topology_line(topo).c_str());
    const bool pair = a.placement != "single" && topo.size() >= 2U;
    if (a.placement == "pair" && !pair) throw std::invalid_argument("--placement pair needs a two-rank topology");
    if ((a.coop_head || a.coop_slots) && topo.size() != 2U)
        throw std::invalid_argument("cooperative decode requires two ranks");
    size_prefill();
    auto d = load(a);
    if (a.coop_head || a.coop_slots) return cooperative_run(*d, topo, a, prompt);
    if (!pair) {   // the one-rank reference: the same decoder, the same windows
        Run r;
        for (unsigned pass = 0; pass < a.repeat; ++pass) {
            r = run_cut(*d, prompt, a.width, pass + 1U == a.repeat ? a.gen : 1U, 0U);
            std::printf("prefill %u/%u (%s) single: %zu tokens %.1f ms = %.1f tok/s\n", pass + 1U, a.repeat,
                        pass == 0U ? "cold" : pass + 1U == a.repeat ? "warm" : "mid", prompt.size(), r.prefill_ms,
                        double(prompt.size()) * 1000.0 / r.prefill_ms);
        }
        print_run("single", r, prompt.size());
        return 0;
    }

    const auto rank = topo.local_rank;
    if (rank > 1U) { std::printf("rank %u runs no visits (two-stage plan)\n", rank); return 0; }
    layers::Placement place{{0U, cut, kLogicalVisits}, rank};
    place.check();
    constexpr std::uint32_t decoder_stage = 1U;   // the head: holds visits [cut, 48) and the first token
    const auto seam = mini_seam_layout(cut);
    const std::size_t row_bytes = seam.row_bytes();
    std::printf("stage %u: visits [%u, %u); seam %u images = %zu B/row; decode on stage %u after the state relay\n", rank,
                place.first(), place.last(), seam.count, row_bytes, decoder_stage);
    auto link = open_link(topo, rank == 0U, a);
    const auto stream = d->stream();
    const auto assets = checkpoint_identity(a.checkpoint);
    const auto arch = gpu_arch();
    const bool live_relay = strix::envcfg::flag("STRIX_INKLING_PAIR_LIVE_RELAY", true);
    const std::string numerics = "inkling2-mini|hip|decoder-defaults|chunk " + std::to_string(a.width) + "|tail " +
                                 std::to_string(d->prefill_tail_rows()) + "|live-relay " + std::to_string(live_relay);
    layers::FirstTokenSpec spec;
    spec.protocol = 1U;
    spec.cut = cut;
    spec.layers = kLogicalVisits;
    spec.context = a.positions;
    spec.prefill_rows = a.width;
    spec.vocab = kOutputVocabulary;
    spec.row_bytes = row_bytes;
    spec.gpu_arch = arch;
    unsigned token = 0;
    layers::FirstTokenOps ops;
    ops.forward = [&](std::span<const std::uint32_t> ids, const layers::Window&, std::uint32_t first, std::uint32_t last,
                      bool head) {
        d->set_visit_range(first, last);
        token = d->prefill_window(std::span<const unsigned>(ids.data(), ids.size()), head);
    };
    ops.seam = [&](strix::pair::PipeFrame& f, bool save, std::size_t bytes) {
        const std::size_t image = bytes / seam.count;   // rows x kHiddenWidth floats, packed image after image
        for (unsigned j = 0; j < seam.count; ++j)
            f.staging->copy(save, j * image, d->seam_arena() + seam.images[j] * (image / sizeof(float)), image);
    };
    ops.fence = [&] { d->synchronize(); };
    ops.top = [&] { d->synchronize(); return token; };
    layers::RelayOps relay;
    relay.save = [&](std::uint32_t v) {
        std::vector<std::byte> img(d->visit_state_bytes(v, live_relay));
        d->export_visit_state(v, img, live_relay);
        return img;
    };
    relay.load = [&](std::uint32_t v, std::span<const std::byte> img) { d->import_visit_state(v, img, live_relay); };
    relay.layer_bytes = [&](std::uint32_t v) { return d->visit_state_bytes(v, live_relay); };
    if (strix::envcfg::flag("STRIX_INKLING_PAIR_HW_CRC", true))
        relay.checksum = [](std::span<const std::byte> img) { return strix::dist::crc32c(img); };
    const std::size_t capacity = std::size_t(a.width + d->prefill_tail_rows()) * row_bytes;
    strix::pair::PipeOptions pipe_options;
    pipe_options.profile = a.pipe_profile;
    pipe_options.profile_label = "inkling-pair-seam";
    Run decoded;
    for (unsigned pass = 0; pass < a.repeat; ++pass) {
        d->rewind();
        // --pipe-profile: the pipe's own blocking spans per window (d2h wait, CRC, wire, ack, header, h2d) to stderr.
        strix::dist::PipelineTimeline seam_timeline("inkling-pair-seam", rank,
            {"d2h-wait", "crc", "wire", "ack-wait", "header-wait", "h2d-wait"}, a.pipe_profile);
        pipe_options.timeline = a.pipe_profile ? &seam_timeline : nullptr;
        pipe_options.timing = {0U, 1U, 2U, 3U, 4U, 5U};
        ClockSampler clk;
        const auto t0 = Clock::now();
        const auto r = layers::prefill_relay(place, rank, decoder_stage, std::span<const std::uint32_t>(prompt.data(), prompt.size()),
            spec, d->prefill_tail_for(prompt.size()), assets, numerics, *link, ops, relay, pipe_options,
            [&] { return strix::pair::make_hip_pipe_staging(capacity, [stream] { return static_cast<hipStream_t>(stream); }); });
        const double wall = ms_since(t0);
        const long mhz = clk.stop();
        const double prefill = wall - r.relay.ms;
        if (a.pipe_profile) seam_timeline.report(wall);
        std::printf("prefill %u/%u (%s) stage %u: %zu tokens %.1f ms = %.1f tok/s (seam wait %.1f ms, seal %.1f ms); relay %.1f MB "
                    "%llu messages %.1f ms; sclk avg %ld MHz\n", pass + 1U, a.repeat,
                    pass == 0U ? "cold" : pass + 1U == a.repeat ? "warm" : "mid", rank, prompt.size(), prefill,
                    double(prompt.size()) * 1000.0 / prefill, r.prefill.wait_ms, r.prefill.seal_ms, double(r.relay.bytes) / 1e6,
                    static_cast<unsigned long long>(r.relay.messages), r.relay.ms, mhz);
        std::printf("timeline stage %u (wait/enqueue/sync ms):", rank);
        for (std::size_t w = 0; w < r.prefill.window_ms.size(); ++w)
            std::printf(" %.0f/%.0f/%.0f", r.prefill.wait_window_ms[w], r.prefill.enqueue_window_ms[w], r.prefill.sync_window_ms[w]);
        std::printf("\n");
        if (rank == decoder_stage && pass + 1U == a.repeat) {
            decoded.prefill_ms = prefill;
            decode_alone(*d, r.token, a.gen, decoded);
        }
    }
    if (rank == decoder_stage) print_run("pair", decoded, prompt.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
