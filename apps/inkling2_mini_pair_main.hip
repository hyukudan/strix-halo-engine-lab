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
#include "inkling2/inkling2_mini_drafters.hpp"
#include "inkling2/inkling2_mini_draft_model.hpp"
#include "strix/spec/draft/fixed_depth.hpp"
#include "strix/spec/verify/engine_target.hpp"
#include "strix/spec/verify/greedy_continuation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "inkling2/inkling2_mini_schedule.hpp"
#include "../tools/bench/pair_clock.hpp"
#include "strix/cli/generation_args.hpp"
#include "strix/cli/token_input.hpp"
#include "strix/device/topology.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/cooperative_head_hip.hpp"
#include "strix/pair/executable_identity.hpp"
#include "dist/lockstep_slots_hip.hpp"
#include "strix/dist/lockstep_head_hip.hpp"
#include "strix/dist/lockstep_options.hpp"
#include "strix/dist/lockstep_hybrid_hip.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "core/bf16_lm_head_greedy_hip.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/balance.hpp"
#include "strix/pair/chain_topology.hpp"
#include "strix/hip_check.hpp"
#include "strix/pair/first_token.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/window_ring.hpp"
#include "strix/serve/serial_generation_cli.hpp"
#include "xport/hip_pipe_staging.hpp"

namespace {
using namespace strix::inkling2;
namespace layers = strix::pair::layers;
using strix::bench::Clock;
using strix::bench::ClockSampler;
using strix::bench::ms_since;

unsigned parse_u32(const std::string& s) {
    std::size_t used = 0;
    const auto v = std::stoul(s, &used);
    if (used != s.size() || v > 0xffffffffUL) throw std::invalid_argument("not an unsigned 32-bit number: " + s);
    return static_cast<unsigned>(v);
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

struct Args : strix::cli::PairArgs {
    Args() : PairArgs(29670U) {}
    std::string checkpoint;
    unsigned gen = 32, width = kMiniCliPrefillRows, tail = 0, positions = 0, cut = 0;
    bool tail_set = false, width_set = false, pipe_profile = false;
    bool coop_head = false, coop_slots = false;
    bool packed = false, lockstep = false, lockstep_head = false;
    std::string lockstep_wire;
    bool attention_tp = false, attention_tp_set = false, split_kv = false;
    strix::dist::lockstep::ColumnPolicy attention{};
    unsigned pulse_us = 0;
    bool rounded_slots = false, no_rounded_slots = false, row_cuts = false, balance_tiles = false;
    strix::spec::DraftTrunk trunk = strix::spec::DraftTrunk::replicated;
    bool pair_graph = false, no_pair_graph = false, parallel_draft = false, no_parallel_draft = false, ordered_draft = false;
    strix::dist::lockstep::WireMode mode = strix::dist::lockstep::WireMode::exact_slots;
    std::string dflash;
    strix::dflash_rot_lut::PackRequest rot_lut;
    strix::dist::coop::WireMode wire = strix::dist::coop::WireMode::exact_slots;
    bool coop_wire_set = false;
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

std::string gpu_arch();
constexpr auto draft_tier = strix::profile::Name::fast;

std::unique_ptr<MiniResidentDecoder> load(const Args& a) {
    const auto t = Clock::now();
    const bool draft = !a.dflash.empty();
    const auto limit = draft ? std::min(a.positions, mini_verify_limit(a.packed)) : 0U;
    const bool graphs = (!a.lockstep || a.pair_graph) && !a.coop_slots && !a.coop_head &&
        (a.packed ? MiniForwardBackend::resolve_step_graphs(a.pair_graph) : MiniForwardBackend::default_step_graphs);
    if (a.pair_graph && !graphs) throw std::invalid_argument("the resident graph policy declined --pair-graph");
    auto d = std::make_unique<MiniResidentDecoder>(a.checkpoint, a.positions, a.width, a.packed, graphs,
        strix::weight::RoleStorage{}, limit, draft, 1U, a.tail, false, false, false, MiniLowBitRows{}, 0U,
        limit == kMiniWideVerifyRows);
    if (a.packed) {
        // Packed R1 and grouped BF16 have different accumulation orders.
        // Resolve the same resident target before binding either arm.
        const auto arch = gpu_arch();
        MiniWeightOptions options;
        options.tier.profile = draft_tier;
        bool wide = false;
        const auto tier = mini_bind_hip_startup_device(options, arch, wide, false, std::cerr);
        const auto caps = strix::lowprec::expert_batch_decode_capability(
            strix::lowprec::capabilities(strix::lowprec::device_for_gfx(arch)));
        const auto* setting = strix::envcfg::text(strix::serve::kHipWideGroupedSwitch.data());
        const auto decision = strix::serve::resolve_hip_grouped_switch(wide, setting,
            {.backend = "hip", .grouped_device = caps.min_rows != 0U, .packed_route = true});
        if (mini_hip_register_grouped_moe(tier))
            throw std::invalid_argument("the pair runner requires the grouped BF16 target, not the register arm");
        if (decision.grouped && caps.min_rows) d->set_wide_expert_batch_decode(caps);
        if (a.pair_graph) {
            const bool fold = d->set_prepared_round_fold(mini_prepared_round_fold(tier));
            std::cerr << "lockstep prepared_round_fold=" << unsigned(fold) << '\n';
        }
        std::cerr << strix::serve::require_hip_moe_arm(d->hip_moe_receipt(), setting,
            strix::serve::explicit_switch(strix::envcfg::text(strix::serve::kHipPretileSwitch.data()))) << '\n';
        if (draft) {
            d->bind_dense_profile(draft_tier);
            d->bind_history_repair(draft_tier);
            d->set_verify_rows(mini_speculation_verify_rows(mini_verify_rows(tier), true));
            d->set_window_programs(a.pair_graph);
        }
    }
    if (a.lockstep && !draft) d->set_window_programs(false);
    if (a.pair_graph && draft && !d->window_programs())
        throw std::invalid_argument("the resident window policy declined --pair-graph");
    std::printf("load time %.1f s; chunk %u tail capacity %u packed_decode=%u step_graphs=%u screened=%u\n",
                ms_since(t) / 1000.0, a.width, d->prefill_tail_rows(), unsigned(a.packed), unsigned(graphs),
                unsigned(d->head().screened));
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
namespace ls = strix::dist::lockstep;
namespace rounds = strix::spec::pair_round;
using SplitSlots = ls::LockstepSlots<MiniMoeConfig>;

// Hash the live KV and convolution regions after timing, including the
// committed frontier of a partially accepted verify window.
std::uint64_t state_digest(MiniResidentDecoder& d) {
    const auto position = d.committed();
    auto digest = fnv_bytes(&position, sizeof(position));
    std::vector<std::byte> bytes;
    for (unsigned visit = 0; visit < kLogicalVisits; ++visit) {
        bytes.resize(d.visit_state_bytes(visit));
        d.export_visit_state(visit, bytes);
        digest = fnv_bytes(bytes.data(), bytes.size(), digest);
    }
    return digest;
}

// Context-parallel window_ring prefill on a lockstep pair: window k runs on rank k % 2 through every logical visit,
// exchanging per-visit KV row spans + full convolution histories via strix/pair/window_ring.hpp. Both ranks finish with
// full KV/convolution state and the same committed frontier, ready for lockstep decode with no relayout.
// When DFlash2 is enabled on either rank, each rank also sends its own windows' draft_tap_plane slices to a drafting peer.
unsigned ring_prefill(MiniResidentDecoder& d, strix::dist::Transport& t, unsigned rank,
                      const std::vector<unsigned>& prompt, const std::vector<layers::Window>& ws,
                      const std::string& pack, bool draft_here, bool peer_drafts) {
    namespace ring = strix::pair::ring;
    const std::size_t last = ws.size() - 1U;
    const std::uint64_t identity = fnv_bytes(pack.data(), pack.size(),
        fnv_bytes(prompt.data(), prompt.size() * sizeof(unsigned),
                  fnv_bytes(&last, sizeof(last))));
    struct RestoreVisits {
        MiniResidentDecoder& decoder;
        ~RestoreVisits() {
            try { decoder.set_visit_range(0U, kLogicalVisits); } catch (...) {}
        }
    } restore{d};
    unsigned token = 0;
    ring::Ops ops;
    ops.run = [&](std::size_t k, const layers::Window& w, std::uint32_t v) {
        if (v == 0U && d.committed() < w.start)
            d.advance_window(static_cast<unsigned>(w.start - d.committed()));
        d.set_visit_range(v, v + 1U);
        const bool pick = k == last && v + 1U == kLogicalVisits;
        const std::span<const unsigned> ids(prompt.data() + w.start, w.rows);
        const unsigned picked = d.prefill_window(ids, pick);
        if (pick) token = picked;
        if (v + 1U < kLogicalVisits) d.reopen_window(w.rows);
    };
    ops.bytes = [&](const layers::Window& w, std::uint32_t v) {
        return static_cast<std::size_t>(d.visit_state_row_bytes(v, w.start, w.start + w.rows));
    };
    ops.save = [&](const layers::Window& w, std::uint32_t v, std::span<std::byte> out) {
        d.export_visit_rows(v, w.start, w.start + w.rows, out);
    };
    ops.load = [&](const layers::Window& w, std::uint32_t v, std::span<const std::byte> in) {
        d.import_visit_rows(v, w.start, w.start + w.rows, in);
    };
    ring::Stats rs;
    {
        strix::pair::LinkMux mux([&t](std::span<const std::byte> b) { t.send(b); },
                                 [&t](std::span<std::byte> b) { t.receive(b); },
                                 [&t](const std::string& why) { t.abort(why); }, 1U, std::size_t{16} << 20U);
        const ring::Link lk{[&mux](std::span<const std::byte> b) { mux.send(0U, b); },
                            [&mux](std::span<std::byte> b) { mux.receive(0U, b); },
                            [&mux](const std::string& why) { mux.abort(why); }};
        rs = ring::prefill(ws, kLogicalVisits, rank, identity, lk, ops);
        mux.close();
    }
    if (d.committed() < prompt.size())
        d.advance_window(static_cast<unsigned>(prompt.size() - d.committed()));
    // Exchange missing DFlash2 tap windows when either rank drafts (rank 0 sends first to avoid crossing sends).
    const auto tap_plane = d.draft_tap_plane();
    if (!tap_plane.empty() && (draft_here || peer_drafts)) {
        auto* const tap_base = const_cast<std::uint16_t*>(tap_plane.data());
        const auto stream = d.stream();
        std::vector<std::uint16_t> buf;
        const auto send_own = [&] {
            for (std::size_t k = rank; k < ws.size(); k += 2U) {
                const auto off = MiniDSparkTapPlan::elements(ws[k].start);
                const auto cnt = MiniDSparkTapPlan::elements(ws[k].rows);
                buf.resize(cnt);
                strix::hip_check(hipMemcpyAsync(buf.data(), tap_base + off, cnt * sizeof(std::uint16_t),
                                                hipMemcpyDeviceToHost, stream), "ring tap save");
                strix::hip_check(hipStreamSynchronize(stream), "ring tap save sync");
                t.send(std::as_bytes(std::span(buf)));
            }
        };
        const auto recv_peer = [&] {
            for (std::size_t k = 1U - rank; k < ws.size(); k += 2U) {
                const auto off = MiniDSparkTapPlan::elements(ws[k].start);
                const auto cnt = MiniDSparkTapPlan::elements(ws[k].rows);
                buf.resize(cnt);
                t.receive(std::as_writable_bytes(std::span(buf)));
                strix::hip_check(hipMemcpyAsync(tap_base + off, buf.data(), cnt * sizeof(std::uint16_t),
                                                hipMemcpyHostToDevice, stream), "ring tap load");
                strix::hip_check(hipStreamSynchronize(stream), "ring tap load sync");
            }
        };
        if (rank == 0U) {
            if (peer_drafts) send_own();
            if (draft_here) recv_peer();
        } else {
            if (draft_here) recv_peer();
            if (peer_drafts) send_own();
        }
    }
    if (ring::owner(last) == rank) t.send(std::as_bytes(std::span(&token, 1U)));
    else t.receive(std::as_writable_bytes(std::span(&token, 1U)));
    std::fprintf(stderr, "inkling-window-ring rank=%u windows=%zu (here=%zu) run_ms=%.1f wait_ms=%.1f "
                 "load_ms=%.1f save_ms=%.1f send_wait_ms=%.1f sent=%.1fMB recv=%.1fMB\n",
                 rank, ws.size(), rs.windows_here, rs.run_ms, rs.wait_ms, rs.load_ms, rs.save_ms,
                 rs.send_wait_ms, double(rs.sent) / 1e6, double(rs.received) / 1e6);
    return token;
}

int lockstep_run(MiniResidentDecoder& d, const strix::device::Topology& topo, const Args& a,
                 const std::vector<unsigned>& prompt) {
    namespace coop = strix::dist::coop;
    const unsigned rank = a.lockstep ? topo.local_rank : 0U;
    const bool speculative = !a.dflash.empty();
    const bool window_ring_pf = a.lockstep && strix::envcfg::flag("STRIX_INKLING_PF_WINDOW_RING", false);
    std::unique_ptr<MiniResidentDFlash> draft;
    if (speculative && (!rank || a.parallel_draft)) {
        if (const auto why = mini_dflash_asset_problem(a.dflash); !why.empty())
            throw std::invalid_argument("invalid --dflash checkpoint: " + why);
        mini_bind_draft(d, a.rot_lut, a.dflash, draft_tier, std::cerr);
        draft = std::make_unique<MiniResidentDFlash>(MiniDFlashTarget{d}, a.dflash, draft_tier);
        if (a.ordered_draft) draft->bind_ordered_draft_head();
    }

    // Parallel ranks enter draft collectives before verification. Only the leader-only
    // path (--no-parallel-draft) can let a local arbiter choose the round shape.
    const auto forced_depth = speculative ? strix::spec::draft::forced_fixed_depth() : 0U;
    const auto max_block = draft
        ? std::min({d.max_verify_rows(), draft->max_drafts() + 1U, rounds::kMaxRows}) : 0U;
    const auto fixed_model_depth = a.parallel_draft && !forced_depth ? max_block - 1U : forced_depth;

    std::unique_ptr<ls::LockstepLink> link;
    std::unique_ptr<SplitSlots> slots;
    std::unique_ptr<ls::LockstepHead> head;
    std::unique_ptr<ls::LockstepGraph> graph;
    std::unique_ptr<ls::HybridJoin> columns;
    std::unique_ptr<ls::LockstepDraft> parallel;
    const auto steps = [&] { return link ? link->traffic().heads : 0U; };
    if (a.lockstep) {
        const auto& weights = d.step_program_weights();
        if (!d.hip_moe_receipt().grouped || weights.compact_head_bound())
            throw std::invalid_argument("lockstep requires grouped BF16 experts and BF16 unembedding");
        auto opened = coop::open_cooperative_channel(&topo, rank, a.transport, false, a.pair_graph);
        if (!opened.host) throw std::runtime_error("lockstep requires a connected peer");
        std::cerr << opened.receipt << '\n';
        const auto column_bytes = a.attention_tp ? ls::aligned_bytes(
            sizeof(float) * coop::max_rows * (kQueryWidth + (a.split_kv ? kKvWidth : 0U))) : 0U;
        link = std::make_unique<ls::LockstepLink>(std::move(opened), rank,
            std::max(SplitSlots::capacity(a.trunk == strix::spec::DraftTrunk::replicated
                ? a.mode : ls::WireMode::exact_slots, a.rounded_slots), column_bytes), d.stream());
        strix::pair::PairHello hello;
        hello.protocol = 0x494c5332U;
        hello.route = unsigned(a.pair_graph) | (unsigned(a.parallel_draft) << 1U) |
                      (unsigned(a.rot_lut.off) << 2U) | (unsigned(a.rot_lut.named()) << 3U) |
                      (unsigned(a.ordered_draft) << 4U) | (unsigned(a.attention_tp) << 5U) |
                      (unsigned(a.split_kv) << 6U) | (unsigned(a.trunk) << 7U) | (unsigned(a.rounded_slots) << 9U) |
                      (unsigned(a.row_cuts) << 10U) | (unsigned(a.attention.output) << 11U) |
                      (unsigned(a.attention.rounded) << 12U) | (unsigned(a.balance_tiles) << 13U) |
                      (unsigned(a.attention.heads) << 14U) | (unsigned(a.attention.partial) << 15U) |
                      (unsigned(window_ring_pf) << 16U);
        hello.profile = static_cast<unsigned>(draft_tier);
        hello.slots = d.max_verify_rows();
        hello.rank = rank;
        hello.executable_sha256 = strix::pair::executable_identity().bytes;
        hello.model_sha256 = strix::pack_content_identity(a.checkpoint).bytes;
        strix::pair::set_gpu_arch(hello, gpu_arch());
        hello.context = a.positions;
        hello.max_rows = coop::max_rows;
        hello.contract = {kHiddenWidth, kOutputVocabulary, kLogicalVisits, a.gen, a.width, d.prefill_tail_rows(),
                          a.repeat, fnv_bytes(prompt.data(), prompt.size() * sizeof(unsigned)),
                          static_cast<unsigned>(a.mode), unsigned(speculative)};
        (void)strix::pair::exchange_hello(hello, [&](auto out, auto in) { link->exchange_host(out, in); });
        if (speculative) {
            // The leader-only follower has no resident drafter, so compare policy on both ranks.
            const bool shortlist = a.parallel_draft ? draft->shortlist_head_bound()
                : strix::profile::drafter::shortlist_head(draft_tier, true,
                    strix::profile::drafter::with_shortlist_default({}, draft_tier, mini_shortlist_policy().default_on));
            const std::array<unsigned, 4> policy{fixed_model_depth, strix::spec::draft::fixed_depth(),
                                                 strix::spec::draft::fixed_depth_priced(), shortlist};
            link->agree(std::as_bytes(std::span(policy)), "draft depth and shortlist");
        }
        link->configure_pulse(a.pulse_us);
        if (a.attention_tp) columns = std::make_unique<ls::HybridJoin>(*link, column_bytes, a.attention);
        if (a.pair_graph) graph = std::make_unique<ls::LockstepGraph>(*link, true);
        if (a.parallel_draft) {
            const auto assets = strix::pack_content_identity(a.dflash).bytes;
            link->agree(std::as_bytes(std::span(assets)), "draft checkpoint");
            if (a.rot_lut.named()) {
                const auto pack = strix::pack_content_identity(a.rot_lut.path).bytes;
                link->agree(std::as_bytes(std::span(pack)), "draft projection pack");
            }
            parallel = std::make_unique<ls::LockstepDraft>(*link, bool(graph), a.trunk);
            draft->bind_parallel_drafter(*parallel);
        }
        slots = std::make_unique<SplitSlots>(*link, a.mode, kLogicalVisits,
            [&](unsigned l) { return weights.experts(l); },
            [&](unsigned l) { return d.step_program_backend().cooperative_pretile(l); }, a.rounded_slots,
            a.row_cuts, a.balance_tiles);
        const auto matrix = MiniResidentModel::unembed(weights);
        if (matrix.size() != std::size_t{kVocabulary} * kHiddenWidth)
            throw std::invalid_argument("unexpected unembedding geometry");
        head = std::make_unique<ls::LockstepHead>(*link, kOutputVocabulary, sizeof(float) * kHiddenWidth,
            [matrix](coop::Slice slice, const void* input, unsigned rows, strix::ExecutionBufferAddress work,
                     hipStream_t stream) {
                strix::core::enqueue_bf16_softcap_greedy(static_cast<const float*>(input),
                    matrix.data() + std::size_t{slice.first} * kHiddenWidth, kHiddenWidth, slice.count,
                    rows, kLogitSoftcap, work, stream);
            });
        const bool screened = d.head().screened &&
            head->bind_bf16_screen(matrix.data(), kHiddenWidth, kLogitSoftcap, d.stream());
        std::cerr << "lockstep split head screened=" << screened << '\n';
    }
    strix::dist::PairAbortOnUnwind guard(link ? &link->transport() : nullptr, rank);
    struct Reset {
        MiniResidentDecoder& decoder;
        bool active;
        ~Reset() {
            if (!active) return;
            try { decoder.synchronize(); } catch (...) {}
            decoder.set_eager_head({});
            decoder.step_program_backend().set_cooperative_slots(nullptr);
            decoder.step_program_backend().set_attention_columns(nullptr, false);
            decoder.step_program_backend().programs().unbind_pair_graph();
        }
    } reset{d, bool(link)};
    if (graph) d.step_program_backend().programs().bind_pair_graph(
        *graph, kLogicalVisits * (columns ? 1U + a.attention.joins() : 1U) + 1U);
    std::uint64_t initial = 0;
    if (link) {
        d.step_program_backend().set_cooperative_slots(slots.get());
        if (columns) d.step_program_backend().set_attention_columns(columns.get(), a.split_kv);
        d.set_eager_head([&](const float* hidden, unsigned rows, strix::HipGreedyRowsReply* picks, hipStream_t stream) {
            const auto next = speculative || steps() - initial + 2U >= a.gen ? 0U :
                ls::wire_bytes(a.mode, 1, kHiddenWidth, kExpertsPerToken);
            head->enqueue(hidden, rows, steps() + 1U, next, picks, stream);
        });
    }
    const auto position = [&] { return std::uint64_t{d.committed()}; };
    const auto swap = rounds::compact_verify_exchange([&](auto out, auto in) { link->exchange_host(out, in); });
    const auto ring_ws = window_ring_pf ? prompt_windows(d, prompt.size(), a.width) : std::vector<layers::Window>{};
    const bool use_window_ring = window_ring_pf && link && ring_ws.size() >= 2U;
    if (window_ring_pf && link && !use_window_ring)
        std::fprintf(stderr, "inkling-window-ring: skipped (windows=%zu < 2)\n", ring_ws.size());
    bool peer_drafts = false;
    if (use_window_ring) {
        const std::uint32_t my_draft = draft ? 1U : 0U;
        std::uint32_t other_draft = 0U;
        link->exchange_host(std::as_bytes(std::span(&my_draft, 1U)),
                            std::as_writable_bytes(std::span(&other_draft, 1U)));
        peer_drafts = other_draft != 0U;
    }
    const auto pack_id = use_window_ring ? checkpoint_identity(a.checkpoint) : std::string{};
    for (unsigned pass = 0; pass < a.repeat; ++pass) {
        d.rewind();
        if (draft) {
            draft->restart_sequence();
            draft->observe_prompt_tokens(0U, prompt);
        }
        const auto begin = Clock::now();
        if (use_window_ring) link->quiesce(d.stream());
        const unsigned first = use_window_ring
            ? ring_prefill(d, link->transport(), rank, prompt, ring_ws, pack_id, bool(draft), peer_drafts)
            : d.prefill(prompt);
        d.synchronize();
        const auto prefill_ms = ms_since(begin);
        std::vector<unsigned> ids{first};
        const auto before = slots ? slots->split_visits() : 0U;
        initial = steps();
        const auto initial_trunk = link ? link->traffic().trunk : 0U;
        const auto initial_pulses = link ? link->pulses() : 0U;
        const auto initial_joins = link ? link->traffic().joins : 0U;
        const auto initial_drafts = link ? link->traffic().drafts : 0U;
        const auto initial_graphs = graph ? graph->launches() : 0U;
        const auto initial_draft_graphs = parallel ? parallel->launches() : 0U;
        if (link) {
            link->agree(std::as_bytes(std::span(&first, 1)), "prefill pick");
        }
        std::uint64_t passes = 0, accepted = 0;
        ClockSampler clk;
        const auto start = Clock::now();
        if (!speculative) {
            for (unsigned i = 1; i < a.gen; ++i) {
                ids.push_back(d.decode(ids.back()));
                if (link) link->check();
                ++passes;
            }
        } else {
            strix::spec::EngineVerifyTarget<MiniResidentDecoder> target(d);
            if (rank && !parallel) {
                const auto stats = rounds::pair_follow(target, swap, position, nullptr, nullptr, &ids);
                passes = stats.passes;
                accepted = stats.committed - passes;
            } else {
                draft->start(first, static_cast<unsigned>(prompt.size()));
                strix::spec::BlockConfig config;
                config.copy = config.hybrid = false;
                config.max_block = max_block;
                config.chain_max_k = config.max_block - 1U;
                config.fixed_model_depth = fixed_model_depth;
                strix::spec::BlockDrafter block(std::move(config), draft.get());
                const strix::SerialTokenContinuationRequest request{
                    first, prompt.size(), kOutputVocabulary, a.positions, a.gen, kMiniEosToken, false};
                rounds::PairVerifyLeader leader(target, swap, position);
                strix::spec::VerifyTarget& verifier = link && !parallel ? static_cast<strix::spec::VerifyTarget&>(leader) : target;
                ids = strix::spec::execute_block_token_continuation(request, prompt, block, verifier,
                    std::min(d.max_verify_rows(), rounds::kMaxRows)).generated_tokens;
                if (link && !parallel) leader.finish();
                const auto& stats = block.stats();
                passes = stats.passes;
                accepted = std::accumulate(stats.source_accepted.begin(), stats.source_accepted.end(), std::uint64_t{});
            }
        }
        d.synchronize();
        if (link) link->quiesce(d.stream());
        const auto decode_ms = ms_since(start);
        const long mhz = clk.stop();
        const auto joins = link ? link->traffic().joins - initial_joins : 0U;
        if (joins != (columns ? kLogicalVisits * passes * a.attention.joins() : 0U) || (columns && columns->failures()))
            throw std::runtime_error("incomplete or non-finite attention joins");
        const auto split = slots ? slots->split_visits() - before : 0U;
        const auto traps = (head ? head->divergence_traps() : 0U) + (parallel ? parallel->divergence_traps() : 0U);
        const auto drafts = link ? link->traffic().drafts - initial_drafts : 0U;
        if (ids.size() != a.gen || passes + accepted != ids.size() - 1U ||
            (link && (split != kLogicalVisits * passes || steps() - initial != passes || traps)))
            throw std::runtime_error("incomplete lockstep continuation");
        const auto digest = state_digest(d);
        if (link) {
            const std::array<std::uint64_t, 4> result{passes, accepted, digest,
                fnv_bytes(ids.data(), ids.size() * sizeof(unsigned))};
            link->agree(std::as_bytes(std::span(result)), "committed state or tokens");
        }
        std::printf("inkling-lockstep-v1 rank=%u prefill_ms=%.3f decode_ms=%.3f tok_per_s=%.3f rounds=%llu "
                    "accepted=%llu split_visits=%llu split_heads=%llu prepost_misses=%llu divergence_traps=%u "
                    "attention_joins=%llu draft_heads=%llu target_graphs=%llu target_captures=%u draft_graphs=%llu draft_captures=%u "
                    "attention_output=%u attention_rounded=%u attention_heads=%u attention_sum=%u rounded_slots=%u row_cuts=%u balance_tiles=%u wire_identity=%s draft_joins=%llu pulse_us=%u pulses=%llu state_fnv=%016llx wire=%s pass=%u sclk_mhz=%ld ids", rank, prefill_ms, decode_ms,
                    decode_ms > 0 ? 1000. * double(ids.size() - 1U) / decode_ms : 0.,
                    static_cast<unsigned long long>(passes), static_cast<unsigned long long>(accepted),
                    static_cast<unsigned long long>(split), static_cast<unsigned long long>(steps() - initial),
                    static_cast<unsigned long long>(link ? link->prepost_misses() : 0U), traps,
                    static_cast<unsigned long long>(joins), static_cast<unsigned long long>(drafts),
                    static_cast<unsigned long long>(graph ? graph->launches() - initial_graphs : 0U),
                    graph ? graph->captures() : 0U,
                    static_cast<unsigned long long>(parallel ? parallel->launches() - initial_draft_graphs : 0U),
                    parallel ? parallel->captures() : 0U, unsigned(a.attention.output), unsigned(a.attention.rounded),
                    unsigned(a.attention.heads), unsigned(a.attention.partial),
                    unsigned(a.rounded_slots), unsigned(a.row_cuts), unsigned(a.balance_tiles),
                    link ? ls::wire_identity(a.mode, a.row_cuts) : "single",
                    static_cast<unsigned long long>(link ? link->traffic().trunk - initial_trunk : 0U), a.pulse_us,
                    static_cast<unsigned long long>(link ? link->pulses() - initial_pulses : 0U),
                    static_cast<unsigned long long>(digest), link ? a.lockstep_wire.c_str() : "single", pass + 1U, mhz);
        for (auto id : ids) std::printf(" %u", id);
        std::puts("");
        std::fflush(stdout);
    }
    return 0;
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
                     coop::wire_mode_name(a.wire),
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
        const auto next = strix::cli::value_after<std::string>(argc, argv, i, strix::cli::MissingValue::missing);
        if (a.read_pair(s, next, parse_u32)) continue;
        if (s == "--checkpoint") a.checkpoint = next();
        else if (s == "--generate") a.gen = std::max(1U, parse_u32(next()));
        else if (s == "--prefill-chunk") { a.width = parse_u32(next()); a.width_set = true; }
        else if (s == "--tail") { a.tail = parse_u32(next()); a.tail_set = true; }
        else if (s == "--positions") a.positions = parse_u32(next());
        else if (s == "--cut") a.cut = parse_u32(next());
        else if (s == "--lockstep-ep2") a.lockstep = true;
        else if (s == "--lockstep-head") a.lockstep_head = true;
        else if (s == "--lockstep-rounded-slots") a.rounded_slots = true;
        else if (s == "--no-lockstep-rounded-slots") a.no_rounded_slots = true;
        else if (s == "--lockstep-draft-tp") a.trunk = ls::draft_trunk(next());
        else if (s == "--lockstep-pulse-us") a.pulse_us = parse_u32(next());
        else if (s == "--lockstep-balance") a.balance_tiles = true;
        else if (s == "--lockstep-row-cuts") a.row_cuts = true;
        else if (s == "--pair-graph") a.pair_graph = true;
        else if (s == "--no-pair-graph") a.no_pair_graph = true;
        else if (s == "--attention-output") a.attention.output = true;
        else if (s == "--attention-rounded") a.attention.rounded = true;
        else if (s == "--attention-tp") {
            const auto value = next();
            a.attention_tp_set = true;
            if (value == "off") {
                a.attention_tp = false;
                a.split_kv = false;
                a.attention.heads = false;
                a.attention.partial = false;
            } else {
                if (value != "q" && value != "qkv" && value != "heads" && value != "sum")
                    throw std::invalid_argument("--attention-tp expects off, q, qkv, heads or sum");
                a.attention_tp = true;
                a.split_kv = value == "qkv";
                a.attention.heads = value == "heads" || value == "sum";
                a.attention.partial = value == "sum";
            }
        }
        else if (s == "--ordered-draft") a.ordered_draft = true;
        else if (s == "--parallel-draft") a.parallel_draft = true;
        else if (s == "--no-parallel-draft") a.no_parallel_draft = true;
        else if (s == "--lockstep-wire") a.lockstep_wire = next();
        else if (s == "--coop-head") a.coop_head = true;
        else if (s == "--packed-decode") a.packed = true;
        else if (s == "--dflash") {
            if (!a.dflash.empty()) throw std::invalid_argument("duplicate --dflash");
            a.dflash = next();
            if (a.dflash.empty() || a.dflash.starts_with("--")) throw std::invalid_argument("--dflash requires DIR");
        }
        else if (s == strix::dflash_rot_lut::kPackOption)
            strix::dflash_rot_lut::take_pack_option(a.rot_lut, next());
        else if (s == "--coop-ep2-slots") a.coop_slots = true;
        else if (s == "--coop-wire") {
            a.wire = strix::dist::coop::resolve_wire_mode(next(), draft_tier == strix::profile::Name::turbo);
            a.coop_wire_set = true;
        }
        else if (s == "--pipe-profile") a.pipe_profile = true;   // per-window seam transfer ms (stderr)
        else throw std::invalid_argument("unknown flag " + s);
    }
    if (a.checkpoint.empty() || a.ids.empty() || a.width == 0U)
        throw std::invalid_argument("usage: --checkpoint FILE --prompt-ids @FILE [--generate 32] [--prefill-chunk N] [--tail N] "
                                    "[--positions N] [--repeat 2] [--placement auto|pair|single] [--cut K] "
                                    "[--packed-decode] [--pair-graph|--no-pair-graph] [--lockstep-pulse-us N] [--dflash DIR [--ordered-draft]] [--lockstep-ep2 [--lockstep-head] [--lockstep-rounded-slots|--no-lockstep-rounded-slots] [--lockstep-balance] [--lockstep-row-cuts] [--attention-tp off|q|qkv|heads|sum [--attention-output] [--attention-rounded]] [--parallel-draft|--no-parallel-draft] [--lockstep-draft-tp off|ffn|all] "
                                    "[--lockstep-wire exact_slots|fast_fp32_reduce|fast_bf16_reduce|int8_g256]] "
                                    "[--topology FILE --node ID | --rank R] [--transport usb4auto|usb4gpu|tcp] [--peer HOST] [--coop-head|--coop-ep2-slots [--coop-wire exact_slots|fast_bf16_reduce|int8_g256|auto]] | --self-cut K1[,K2..]");
    if (a.row_cuts && (!a.lockstep || a.lockstep_wire.empty() || a.lockstep_wire == "exact_slots"))
        throw std::invalid_argument("--lockstep-row-cuts requires a reduced lockstep wire");
    if (a.balance_tiles && (!a.lockstep || (!a.lockstep_wire.empty() && a.lockstep_wire != "exact_slots")))
        throw std::invalid_argument("--lockstep-balance requires exact slots");
    if (a.rounded_slots && (!a.lockstep || (!a.lockstep_wire.empty() && a.lockstep_wire != "exact_slots")))
        throw std::invalid_argument("--lockstep-rounded-slots requires lockstep exact slots");
    if (a.trunk != strix::spec::DraftTrunk::replicated && (!a.pair_graph || !a.parallel_draft))
        throw std::invalid_argument("--lockstep-draft-tp requires parallel draft graphs");
    if (a.pulse_us && (!a.pair_graph || a.transport != "usb4gpu" || !a.lockstep ||
                       (!a.dflash.empty() && !a.parallel_draft)))
        throw std::invalid_argument("--lockstep-pulse-us requires GPU-direct graphs and symmetric execution");
    if (a.attention.partial && (a.lockstep_wire.empty() || a.lockstep_wire == "exact_slots" ||
        a.attention.output || a.attention.rounded))
        throw std::invalid_argument("--attention-tp sum requires a reduced wire and no extra attention options");
    if ((a.attention.output || a.attention.rounded) && !a.attention_tp)
        throw std::invalid_argument("attention projection options need --attention-tp");
    if (a.attention_tp && (!a.lockstep || !a.pair_graph))
        throw std::invalid_argument("--attention-tp requires --lockstep-ep2 and --pair-graph");
    if (a.ordered_draft && a.dflash.empty()) throw std::invalid_argument("--ordered-draft requires --dflash");
    if (a.parallel_draft && (!a.lockstep || a.dflash.empty()))
        throw std::invalid_argument("--parallel-draft requires --lockstep-ep2 and --dflash");
    if (a.pair_graph && !a.lockstep && !a.packed && a.dflash.empty())
        throw std::invalid_argument("--pair-graph requires a packed scalar or block route");
    if (!a.lockstep && (a.lockstep_head || !a.lockstep_wire.empty()))
        throw std::invalid_argument("--lockstep-head and --lockstep-wire require --lockstep-ep2");
    if (a.lockstep) {
        if (a.coop_slots || a.coop_head || !a.self_cut.empty() || a.cut || a.pipe_profile ||
            a.placement == "single" || (a.transport != "usb4auto" && a.transport != "usb4gpu"))
            throw std::invalid_argument("--lockstep-ep2 requires an uncut USB4 pair");
        a.packed = true;
        if (a.lockstep_wire.empty()) a.lockstep_wire = "exact_slots";
        a.mode = ls::wire_mode(a.lockstep_wire);
        // Verified bit-exact 2x Strix Halo defaults (opt out with explicit --no-* / --attention-tp off flags).
        if (!a.no_pair_graph && !a.pair_graph) a.pair_graph = true;
        if (!a.attention_tp_set && a.pair_graph && a.mode == ls::WireMode::exact_slots) {
            a.attention_tp = true;
            a.split_kv = true;
        }
        if (!a.no_rounded_slots && a.mode == ls::WireMode::exact_slots && !a.balance_tiles)
            a.rounded_slots = true;
        if (!a.no_parallel_draft && !a.dflash.empty())
            a.parallel_draft = true;
    }
    if (!a.dflash.empty()) {
        if (!a.self_cut.empty() || a.coop_head || a.coop_slots || a.cut || a.pipe_profile)
            throw std::invalid_argument("--dflash requires an uncut single target or --lockstep-ep2");
        a.packed = true;
    } else if (a.rot_lut.off || a.rot_lut.named()) throw std::invalid_argument("--dflash-rot-lut requires --dflash");
    if (a.packed && (a.coop_head || a.coop_slots || !a.self_cut.empty()))
        throw std::invalid_argument("--packed-decode requires a single target or --lockstep-ep2");
    if (!a.coop_slots && a.coop_wire_set && a.wire != strix::dist::coop::WireMode::exact_slots)
        throw std::invalid_argument("reduced wire needs --coop-ep2-slots");
    if (a.coop_slots && !a.coop_wire_set)
        a.wire = strix::dist::coop::default_wire_mode(draft_tier == strix::profile::Name::turbo);
    if ((a.coop_head || a.coop_slots) && (a.coop_head == a.coop_slots || !a.self_cut.empty() ||
        (a.transport != "usb4auto" && a.transport != "usb4gpu") || a.repeat != 1U || a.cut || a.pipe_profile || a.placement == "single"))
        throw std::invalid_argument("choose --coop-head or --coop-ep2-slots, usb4auto or usb4gpu, one fresh pair run");
    const auto prompt = strix::cli::pair_ids(a.ids, parse_u32);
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
    if (!a.positions) {
        a.positions = static_cast<unsigned>(prompt.size()) + a.gen;
        if (!a.dflash.empty()) a.positions = std::max(a.positions, kMiniMaxVerifyRows);
    }
    if (!a.dflash.empty() && a.positions < kMiniMaxVerifyRows)
        throw std::invalid_argument("positions below DFlash2 block size");
    if (a.positions < prompt.size() + a.gen) throw std::invalid_argument("--positions below prompt + generated tokens");
    const unsigned cut = a.cut ? a.cut : planned_cut();
    if (cut == 0U || cut >= kLogicalVisits) throw std::invalid_argument("--cut must be 1..47");

    if (!a.self_cut.empty()) {   // one device: identity of the visit-range hooks, the seam and the state export/import
        size_prefill();
        auto d = load(a);
        const auto ref = run_cut(*d, prompt, a.width, a.gen, 0U);
        print_run("self-cut uncut", ref, prompt.size());
        int bad = 0;
        for (const auto k : strix::cli::comma_ids(a.self_cut, parse_u32)) {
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
    if (a.lockstep && topo.size() != 2U) throw std::invalid_argument("--lockstep-ep2 needs two ranks");
    if (pair && a.packed && !a.lockstep) throw std::invalid_argument("packed pair requires --lockstep-ep2");
    if (pair && !a.lockstep && !a.coop_head && !a.coop_slots && !a.width_set) {
        // Two-stage flow-shop prefill needs smaller chunks to overlap stage 0 and stage 1.
        a.width = prompt.size() <= 8192U ? 1024U : (prompt.size() <= 16384U ? 2048U : 4096U);
    }
    size_prefill();
    auto d = load(a);
    if (a.lockstep || a.packed) return lockstep_run(*d, topo, a, prompt);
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
