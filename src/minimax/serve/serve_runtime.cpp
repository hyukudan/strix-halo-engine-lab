#include "minimax/engine/mm_defaults.hpp"
#include "strix/route_receipt.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/deployment.hpp"
#include "serve_runtime.hpp"
#include <stdexcept>
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#ifdef STRIX_MINIMAX_NATIVE
#include "strix/dist/communicator_hip.hpp"
#include "strix/device/hip_gate.hpp"
#include "strix/deploy/minimax_layercut.hpp"
#include "serve_runner.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "minimax/serve/minimax_cohort.hpp"
#include "minimax/serve/minimax_tokenizer.hpp"
#include "strix/dist/open_transport.hpp"
#include "xport/borrowed_transport.hpp"
#include "minimax/xfer/minimax_xfer.hpp"
#include "minimax/pfx/pf_startup.hpp"
#include "strix/minimax/session_startup.hpp"
#include "strix/minimax/asset_input.hpp"
#include "strix/pair/replicated_state.hpp"
#include "strix/serve/cohort_pair_hello.hpp"
#include "strix/serve/startup_phases.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include <csignal>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace strix::minimax::serve {
namespace {
namespace mm = strix::minimax::engine;
namespace sv = strix::serve;
namespace ms = strix::minimax::serve;
namespace ds = strix::minimax::dspark;
using native::Runner;
using native::env_num;
using lead::Sched;
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b-a).count(); }
// Signal storage outlives every Lead and transport; no monitor thread.
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }
// The transport shared in turn by the communicator and the exchange module (as strix-minimax-rank).
using Borrowed = strix::xport::BorrowedTransport<
    strix::xport::BorrowedAbort::forward, strix::xport::BorrowedState::base_default>;

// The shared multi-request decoder route (default with two or more slots; STRIX_MM_SERVE_COHORT=0 on a rank keeps the private lead; minimax_cohort.hpp): the
// engine calls it binds. Prefill is the private lead's whole-prompt call sequence (a task opened, with the drafter's
// prefill taps when the lane holds a context, then resumed to completion); decode the runner's step with the drafter
// context appends; draft the runner's DSpark block (both ranks); sampling the runner's pair slice exchange. Task ids and
// generations count the calls, the same on both ranks.
// Drafter contexts beyond one chunk are opt-in with one slot. Engine::prefill_resume streams each
// chunk's taps in order. A prompt with a context runs chunk-serial because grouped units carry no taps.
struct CohortNative {
    CohortNative(Runner& runner, bool by_slot, std::string producer)
        : run(runner), state_producer(std::move(producer)), slot_draft(by_slot) {}
    Runner& run;
    std::string state_producer;
    bool slot_draft;
    const bool append_sync = ms::serve_append_sync(strix::envcfg::text("STRIX_MM_SERVE_APPEND_SYNC"),
                                                   ms::serve_baseline(strix::envcfg::text));
    std::uint64_t task = 0;
    std::uint32_t slots() const { return run.eng.slots(); }
    bool drafter() const { return run.dd != nullptr; }
    void set_taps(bool on) { run.eng.set_taps(on); }
    void retire(std::uint64_t mask) { run.retire_contexts(mask); }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context) {
        // pos0 != 0: the slot's retained prefix (the decoder's restore, aligned to prefill_reuse_rows; the runner checks it
        // against the rows the slot's last prefill wrote)
        ++task;
        run.prefill_begin(slot, tokens, context, task, 0, task, pos0);
        std::uint32_t next = 0;
        while (!run.prefill_unit(~0U, &next)) {}
        return next;
    }
    // Stepped prompts (the decoder's bounded pieces): the same task as prefill(), run one chunk (all layers of the open
    // chunk or group, the engine's resumable unit) at a time until the rows the scheduler handed are read; the other
    // slots decode between two calls, as the private lead's prefill units allow.
    void prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context) {
        ++task;
        stepped_rows = tokens.size();
        run.prefill_begin(slot, tokens, context, task, 0, task, pos0);
    }
    // The engine's unit is one chunk or a group of chunks (a 6K prompt can be ONE grouped unit), resumable at every
    // layer boundary (the same arithmetic: the private lead pauses there too). A piece of `rows` reads the open unit in
    // layer slices: `at` of L layers counts as at/L of its rows, so pieces finer than the unit still bound the gap.
    bool prefill_advance(std::uint64_t rows, std::uint32_t& next) {
        constexpr unsigned layers = static_cast<unsigned>(strix::model_data::minimax_m3_1_flash::dims::layers);
        for (;;) {
            const std::uint64_t left = run.eng.prefill_rows_left(), unit = run.eng.prefill_unit_rows();
            const unsigned at = run.eng.prefill_layer();
            const std::uint64_t base = stepped_rows - left;  // rows of the finished units
            if (left != 0U && unit != 0U && base + unit * at / layers >= rows) return false;
            unsigned budget = layers - at;  // the rest of the open unit
            if (unit != 0U && rows < base + unit) {
                const std::uint64_t want = ((rows - base) * layers + unit - 1U) / unit;  // the layers that read `rows`
                budget = static_cast<unsigned>(std::max<std::uint64_t>(want, std::uint64_t{at} + 1U) - at);
            }
            if (run.prefill_unit(budget, &next)) return true;
        }
    }
    void prefill_cancel() { run.prefill_cancel(task); }
    std::uint64_t stepped_rows = 0;
    // Grouped prompts (the decoder's prefill_group_first): the runner's multi-slot prefill; one task id per member, as
    // the members' solo prefill calls would count them.
    unsigned group_width() const { return run.eng.prefill_slots_width(); }
    std::uint64_t group_member_rows() const { return run.eng.prefill_slots_member_rows(); }
    bool int4_regime(std::uint64_t rows) const { return run.eng.prefill_int4_regime(rows); }
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        std::vector<mm::Engine::PrefillMember> members(slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) members[i] = {slots[i], prompts[i], 0U};
        const std::uint64_t generation0 = task + 1U;
        task += members.size();
        const auto next = run.prefill_slots(members, generation0);
        std::copy(next.begin(), next.end(), firsts.begin());
    }
    std::vector<std::uint32_t> step(std::span<const mm::Row> rows, std::uint64_t append) {
        auto next = run.step(rows, append);
        // The appended taps are device-to-device copies and drafter kernels on the engine's own (null) stream, and the
        // step has already read its picks back: the next engine or drafter call is queued behind them, so stream order
        // alone completes the append first. STRIX_MM_SERVE_APPEND_SYNC=1 (or baseline mode) restores the full
        // device synchronize after every appending step (the private lead's step plan keeps it).
        if (append != 0U && append_sync) Runner::synchronize();
        return next;
    }
    void commit_taps(std::span<const mm::Row> rows, std::uint64_t append,
                     std::span<const strix::session::SlotRows> lanes, std::span<const std::uint32_t> keep) {
        if (run.commit_taps(rows, append, lanes, keep) && append_sync) Runner::synchronize();
    }
    void draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
               std::vector<double>& probability) {
        const auto d = run.draft(slot, anchor, pos);
        tokens.assign(d.tokens.begin(), d.tokens.end());
        if (d.has_confidence) {
            probability.resize(d.confidence.size());
            for (std::size_t i = 0; i < d.confidence.size(); ++i)
                probability[i] = static_cast<double>(d.confidence[i]);
        } else {
            probability.clear();
        }
    }
    void draft_batch(std::span<const sv::CohortProposal> lanes,
                     std::span<std::array<std::uint32_t, ds::block>> tokens,
                     std::span<std::vector<double>> probabilities) {
        run.draft_batch(lanes, tokens, probabilities);
    }
    bool owns_draft_slots() const { return slot_draft; }
    void draft_owned_slots(std::span<const strix::spec::pair_round::SlotDraft> lanes,
                           std::span<std::array<std::uint32_t, ds::block>> tokens) {
        run.draft_owned_slots(lanes, tokens);
    }
    void sample_outputs(std::size_t rows, const sv::SamplingRowMask& mask, std::span<const sv::PairSamplingRow> choices,
                        std::span<std::uint32_t> out) {
        run.sample_cohort_outputs(rows, mask, choices, out);
    }
    // Lane state (the shared KV home): this rank's K / V / index rows of the slot, rank-local, no exchange.
    std::size_t state_row_bytes() const { return mm::Engine::kStateRowBytes; }
    std::string state_layout() const {  // a share is this rank's half of the pair at this capacity and row size
        return "minimax-kv-rows-v2 rank " + std::to_string(run.eng.rank()) + " capacity " +
               std::to_string(run.eng.capacity()) + " row " + std::to_string(mm::Engine::kStateRowBytes) +
               " producer " + state_producer;
    }
    std::vector<std::uint8_t> export_state(std::uint32_t slot, std::uint64_t rows) {
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * mm::Engine::kStateRowBytes);
        run.eng.export_rows(slot, 0, rows, bytes.data());
        return bytes;
    }
    void import_state(std::uint32_t slot, std::uint64_t rows, std::uint64_t captured, std::span<const std::uint8_t> bytes) {
        if (rows > captured || bytes.size() != static_cast<std::size_t>(captured) * mm::Engine::kStateRowBytes)
            throw std::invalid_argument("MiniMax cohort route: slot state size");
        run.eng.import_prefix(slot, rows, captured, bytes.data());
        run.install_resident(slot, rows);  // the next prefill of the slot may restart at `rows`
    }
    ds::ContextSnapshot export_draft_context(std::uint32_t slot, std::uint64_t rows = 0) {
        return run.export_draft_context(slot, rows);
    }
    void import_draft_context(std::uint32_t slot, const ds::ContextSnapshot& snapshot, std::uint64_t frontier) {
        run.import_draft_context(slot, snapshot, frontier);
    }
};
inline bool cohort_prefix_requested() {
    // on the cohort route prefix reuse is default on; only STRIX_MM_SERVE_PREFIX=0 turns it off
    // (read as text: the private lead reads the same switch default-off)
    const char* v = strix::envcfg::text("STRIX_MM_SERVE_PREFIX");
    return v == nullptr || std::string_view(v) != "0";
}
inline bool cohort_route_requested(std::uint32_t slots) {
    // default by slots (cohort::default_route: one slot keeps the private lead's lane speculator)
    return strix::envcfg::flag("STRIX_MM_SERVE_COHORT", cohort::default_route(slots), strix::EnvFlagMatch::exact);
}


class NativeAssets final : public ServiceAssets {
    // Reverse destruction: Lead -> sessions -> Runner/drafter -> engine ->
    // communicator -> exchange modules -> host transport. Base queue/Shared live longer.
    ServePreparation settings;
    std::unique_ptr<strix::dist::DeviceExchange> gpu_direct;
    std::unique_ptr<strix::dist::Transport> transport;
    std::unique_ptr<strix::minimax::xfer::Exchanger> exchanger;

    pfx::Startup prefill_exchange;
    std::unique_ptr<strix::dist::Communicator> comm_owner;
    std::unique_ptr<mm::Engine> engine_owner;
    std::unique_ptr<ds::DraftFile> draft_file;
    std::unique_ptr<ds::DeviceDrafter> drafter;
    std::unique_ptr<Runner> runner_owner;
    std::unique_ptr<strix::minimax::session::Runtime> session_runtime;
    ms::SessionCounts session_counts;
    std::unique_ptr<lead::Lead<mm::Engine,Runner>> lead_owner;
    // Shared multi-request decoder route (both ranks voted): replaces lead_owner on rank 0 and native::follow on
    // rank 1. Destroyed before the runner / engine; the replica is closed first (ends rank 1's follow).
    bool cohort_route = false;
    bool slot_draft = false;
    cohort::Options cohort_options;  // the same on both ranks (pair-agreed capacity, sampling and DSpark settings)
    std::unique_ptr<CohortNative> cohort_native;
    cohort::Lead<CohortNative> cohort_lead;
    std::unique_ptr<sv::CohortSession> cohort_session;
    std::optional<int> exit_code;
    void close_cohort() noexcept {
        if (cohort_session) if (const auto* home = cohort_session->lane_store()) {
            const auto st = home->stats();
            std::fprintf(stderr, "rank 0: cohort home entries %llu hits %llu misses %llu restored rows %llu turn hits %llu "
                         "turns kept %llu refused %llu checkpoints %llu declined=%llu capture failed %llu\n",
                         static_cast<unsigned long long>(st.entries), static_cast<unsigned long long>(st.hits),
                         static_cast<unsigned long long>(st.misses), static_cast<unsigned long long>(st.restored_rows),
                         static_cast<unsigned long long>(st.turn_hits), static_cast<unsigned long long>(st.turn_admitted),
                         static_cast<unsigned long long>(st.turn_refused), static_cast<unsigned long long>(st.checkpoints),
                         static_cast<unsigned long long>(st.restore_declined), static_cast<unsigned long long>(st.capture_failed));
        }
        cohort_session.reset();
        cohort_lead.close();
        if (cohort_options.lane_spec == sv::PairLaneSpec::speculate && settings.opt.rank == 0 && runner_owner)
            runner_owner->report_packed_drafts();
    }
public:
    explicit NativeAssets(const ServePreparation& p) : settings(p) {
        shared.sampler_options = p.sampler_options;
        try {
        sv::StartupPhases phases;
        mm::Options opt{p.opt.model_dir,p.opt.rank,p.opt.slots,p.opt.capacity,p.opt.max_rows};
        const auto& transport_spec=p.transport_spec;
        const auto& dspark_dir=p.dspark_dir; const auto& dspark_exl3=p.dspark_exl3;
        const auto& model_id=p.model_id; const auto& check=p.check; const auto& check_nested=p.check_nested;
        const auto check_tokens=p.check_tokens, check_child_layers=p.check_child_layers;
        const auto check_only=p.check_only;
        const auto dspark_mode=p.dspark_mode; const auto dspark_prior=p.dspark_prior;
        const auto dspark_inflight=p.dspark_inflight;
        const auto lane_spec = p.lane_spec;
        const bool wide_cohort = lane_spec != sv::PairLaneSpec::legacy;
        auto deploy_spec=p.deploy_spec; auto deploy_provider=p.deploy_provider;
        std::shared_ptr<const strix::deploy::Plan> deployment_plan;
        // Parse the retained native session CLI before constructing transport/device.
        strix::minimax::session::RunOptions session_options;
        for(std::size_t i=0;i<p.session_arguments.size();++i) {
            const auto& a=p.session_arguments[i];
            if(!strix::minimax::session::parse_option(session_options,a,[&] {return p.session_arguments.at(++i);}))
                throw std::invalid_argument("unknown session option " + a);
        }
        const strix::minimax::defaults::Lookup lookup=[](const char* key){return strix::envcfg::lookup_unrecorded(key);};
        strix::minimax::defaults::Cli cli;cli.app="serve";cli.transport=transport_spec;
        cli.slots=opt.slots;cli.capacity=opt.capacity;cli.max_rows=opt.max_rows;
        strix::minimax::defaults::SessionConfig session_config;
        strix::minimax::defaults::apply_host_defaults("serve");  // the one host-path table, serving column
        g_stop.store(false);
        std::signal(SIGINT,on_signal); std::signal(SIGTERM,on_signal);
        const auto capabilities = strix::minimax::defaults::transport_capabilities(transport_spec, lookup);
        const auto pair_model_identity = mm::Engine::pair_model_identity(opt.model_dir);
        auto opened = strix::dist::open_pair(transport_spec, opt.rank, {std::chrono::seconds(300), capabilities});
        transport = std::move(opened.host);
        gpu_direct = std::move(opened.direct);
        auto receipt = std::move(opened.receipt);
        if (deploy_spec) {
            const auto exchange = [&](auto out, auto in) { transport->exchange(out,in); };
            auto plan = strix::deploy::resolve_native_route(*deploy_spec,
                strix::deploy::exchange_pair_facts(opt.rank, strix::deploy::probe_device(), exchange),
                strix::deploy::MinimaxLayercutProvider(*deploy_provider));
            strix::deploy::agree_plan(plan, exchange);
            std::fprintf(stderr, "%s\n", plan.to_json().c_str());
            strix::deploy::require_plan(plan);
            if (plan.chosen.topology != "tp2") throw std::logic_error("MiniMax serve requires the admitted TP2 route");
            opt.capacity = plan.chosen.context; opt.slots = plan.chosen.slots;
            cli.capacity = opt.capacity; cli.slots = opt.slots;
            deployment_plan = std::make_shared<const strix::deploy::Plan>(std::move(plan));
        }
        opt.step_rows = sv::pair_step_rows(wide_cohort && sv::wide_cohort_rows_enabled(),
            cohort::kStepRows, opt.slots, lane_spec == sv::PairLaneSpec::speculate ? cohort::kStepRows : 1U, opt.max_rows,
            sv::cohort_startup_step_limits());
        const auto copy_verify_choice = strix::envcfg::choice("STRIX_MM_COPY_VERIFY_ROWS", {"0", "8", "16", "32"}, 0);
        const std::uint32_t copy_verify_rows = copy_verify_choice > 0 && opt.slots == 1U && !wide_cohort
            ? cohort::kStepRows << static_cast<unsigned>(copy_verify_choice - 1) : 0U;
        if (copy_verify_rows != 0U && opt.max_rows >= copy_verify_rows) opt.step_rows = copy_verify_rows;
        strix::dist::Group group;
        group.transport_capabilities = capabilities;
        group.rank = opt.rank;
        group.world = 2;
        group.plan = 0x4d4d5331ULL;  // "MMS1"
        if (deployment_plan) group.plan ^= std::stoull(deployment_plan->hash(),nullptr,16);
        const std::size_t max_bytes = std::max<std::size_t>(std::size_t{opt.max_rows} * 6144, 256 * 782 * 128) * sizeof(float);
        // exchange module for the decode steps (default on for host transports, off when a direct DeviceExchange is
        // open so decode routes through Communicator::device_exchange(); explicit STRIX_MM_XFER=on|load|off overrides)
        namespace md = strix::minimax::defaults;
        const bool direct_open = gpu_direct != nullptr;
        const auto xfer_mode = md::decode_exchange([](const char* key) { return strix::envcfg::lookup_unrecorded(key); }, direct_open);
        if (xfer_mode != md::DecodeExchange::off) {
            strix::minimax::xfer::Options xo;
            xo.rank = opt.rank;
            xo.capacity = strix::minimax::xfer::MmSchedule::row_bytes(opt.step_rows);
            xo.stream = nullptr;
            xo.from_env();
            exchanger = std::make_unique<strix::minimax::xfer::Exchanger>(std::make_unique<Borrowed>(*transport), xo);
        }
        // The prefill exchange module is decided before model loading. Pair hello checks
        // the same route, chunk size and CRC settings before either rank serves work.
        // When a direct DeviceExchange is open, default PFX off unless STRIX_MM_SERVE_PFX or STRIX_MM_PFX opts in.
        const bool serve_pfx = md::serve_pfx_default(cli) && (!direct_open || strix::envcfg::lookup_unrecorded("STRIX_MM_SERVE_PFX") != nullptr);
        const char* raw_pfx = strix::envcfg::lookup_unrecorded("STRIX_MM_PFX");
        const bool pfx_active = raw_pfx != nullptr ? std::string_view(raw_pfx) == "on" : serve_pfx;
        md::decline_direct_profile_wires(direct_open, xfer_mode == md::DecodeExchange::active, pfx_active);
        const bool long_contexts = ms::serve_long_prompt_contexts(
            strix::envcfg::text("STRIX_MM_SERVE_DSPARK_LONG"), ms::serve_baseline(lookup), opt.slots);
        prefill_exchange = pfx::open(*transport, opt.rank, opt.max_rows, serve_pfx, serve_pfx);
        comm_owner = std::make_unique<strix::dist::Communicator>(group, std::make_unique<Borrowed>(*transport),
                                                                 std::move(gpu_direct), max_bytes);
        auto& comm = *comm_owner;
        cli.transport = strix::dist::negotiated_transport(transport_spec, comm.device_exchange() != nullptr,
                                                          strix::minimax::defaults::kRouteHost, strix::minimax::defaults::kRouteGpu);
        if (!receipt.empty()) std::printf("transport: %s\n", receipt.c_str());
        std::printf("connected: rank %u transport %s\n", opt.rank, comm.transport_name().c_str());
        std::fflush(stdout);
        phases.mark("transport");
        // The drafter file is host-only and independent of the target weights: read it beside the weight load.
        const bool draft_overlap = !dspark_dir.empty() && sv::startup_overlap_enabled();
        auto draft_read = sv::startup_overlap([&]() -> std::unique_ptr<ds::DraftFile> {
            return dspark_dir.empty() ? nullptr : ds::DraftFile::open(dspark_dir, dspark_exl3.empty());
        }, draft_overlap);
        engine_owner = std::make_unique<mm::Engine>(opt, comm);
        auto& eng = *engine_owner;
        if (exchanger) eng.set_exchanger(exchanger.get(), xfer_mode == md::DecodeExchange::active);
        if (prefill_exchange.exchanger) {
            eng.set_prefill_exchanger(prefill_exchange.exchanger.get(), prefill_exchange.enabled);
            std::printf("rank %u: prefill exchange module %s, %s\n", opt.rank,
                        prefill_exchange.exchanger->name().c_str(), prefill_exchange.enabled ? "on" : "loaded (off)");
        }
        const auto lr = eng.load();
        phases.mark("weights");
        slot_draft = !wide_cohort && strix::envcfg::flag("STRIX_MM_SERVE_SLOT_DRAFT", false, strix::EnvFlagMatch::exact) &&
                     !strix::envcfg::flag("STRIX_MM_BASELINE", false, strix::EnvFlagMatch::exact) &&
                     !strix::envcfg::flag("STRIX_BASELINE", false, strix::EnvFlagMatch::exact);
        const std::uint32_t legacy_dspark_config = 0x4d4d0400U | (static_cast<std::uint32_t>(dspark_prior) << 7) | (static_cast<std::uint32_t>(dspark_mode) << 5) |
                                            (dspark_dir.empty() ? 0U : 16U) | dspark_inflight | (slot_draft ? 0x200U : 0U);
        const std::uint32_t dspark_config = wide_cohort ?
            0x4d4d4000U | dspark_inflight | (static_cast<std::uint32_t>(dspark_mode) << 6U) |
                (static_cast<std::uint32_t>(dspark_prior) << 8U) | (dspark_dir.empty() ? 0U : 0x400U) |
                (static_cast<std::uint32_t>(lane_spec) << 11U) |
                (lane_spec == sv::PairLaneSpec::speculate && !p.grouped_draft ? 0x2000U : 0U) : legacy_dspark_config;
        eng.agree_pair(pair_model_identity, true, dspark_config);
        std::printf("rank %u: load %.1f s, device used %.1f GiB\n", opt.rank, lr.seconds, lr.device_gib);
        std::fflush(stdout);
        phases.mark("peer-agree");
        // DSpark drafter on both ranks (both run every draft command; the target's residual taps are replicated)
        runner_owner = std::make_unique<Runner>(eng, comm);
        auto& run = *runner_owner;
        run.grouped_draft = p.grouped_draft;
        if (!dspark_dir.empty()) {
            const auto t0 = Clock::now();
            draft_file = draft_read.get();
            phases.mark(draft_overlap ? "drafter-read-join" : "drafter-read");
            ds::DeviceDrafter::Options dopt;
            dopt.slots = opt.slots;
            dopt.packed_blocks = lane_spec == sv::PairLaneSpec::speculate;
            dopt.capacity = opt.capacity;
            if (const char* e = ::strix::levers::raw("STRIX_MM_DSPARK_ATTN")) dopt.attn_variant = static_cast<std::uint32_t>(std::atoi(e));  // as the rank app
            // STRIX_MM_DSPARK_TP2 (resolver default all, item dspark_tp2; 0 = replicated): output-split placement of the drafter's dense linears over the pair
            // (strix/spec/dspark/output_split.hpp). Each rank stores and reads half of the split weights; every block pass
            // gathers the split activations with device exchanges. Same drafts bit for bit (per-output arithmetic is
            // unchanged). Needs lockstep block passes (no slot-owner drafts) and the built-in MXFP8 linears (no EXL3
            // hook). Both ranks agree the placement before the upload, or one would wait in an exchange the other skips.
            namespace osplit = strix::spec::dspark::output_split;
            const auto split = osplit::resolve(osplit::parse(::strix::levers::raw("STRIX_MM_DSPARK_TP2"), "STRIX_MM_DSPARK_TP2"),
                                               opt.world, ds::DeviceDrafter::kSplitWorld, !slot_draft, dspark_exl3.empty(), ms::serve_baseline(lookup));
            const auto split_peer = eng.peer2(osplit::agreement_word(split.set), 0U);
            if (split_peer[0] != osplit::agreement_word(split.set)) {
                eng.abort("dspark tp2 placement mismatch");
                throw std::runtime_error("STRIX_MM_DSPARK_TP2 resolves differently on the two ranks");
            }
            dopt.split = split.set;
            dopt.split_rank = opt.rank;
            drafter = std::make_unique<ds::DeviceDrafter>(draft_file->weights(), dopt);
            if (split.set != osplit::Set::none)
                drafter->set_output_gather([&eng](const void* local, void* remote, std::size_t bytes, hipStream_t stream) {
                    eng.exchange_device(local, remote, bytes, stream);
                });
            std::printf("rank %u: dspark tp2 %s (%s), %u exchanges per layer and block pass\n", opt.rank, osplit::name(split.set),
                        split.reason, osplit::exchanges_per_layer(split.set));
            if (!dspark_exl3.empty()) eng.attach_draft_exl3(dspark_exl3, *drafter);
            eng.set_taps(true);  // for the drafter-context gate; then the startup policy below (both ranks)
            run.dd = drafter.get();
            // The drafter's Markov chain form, as the rank CLI resolves it (cand by default: one payload exchange per
            // drafted block). Both ranks agree the form and the exchange shape before any draft; drafts only.
            const auto markov = ds::process_markov(ms::serve_baseline(lookup), false);
            if (markov.form == ds::MarkovForm::cand) {
                const auto [v0, vn] = eng.vocab_range();
                const auto& w = drafter->device_weights();
                run.cand_markov = std::make_unique<ds::CandMarkov>(w.markov_w1, w.markov_w2, ds::vocab, v0, vn,
                                                                   markov.candidates, markov.high_norm);
                run.cand = {run.cand_markov.get(), markov.device_exchange, markov.check};
                // STRIX_MM_MARKOV_DEVICE_GATE=1 (the resolver default): admission on the device, one host wait per block (same picks; no
                // protocol change: both forms issue the same exchanges, so it needs no pair agreement).
                run.cand_markov->set_device_gate(ds::markov_gate_form(markov).form == strix::spec::dspark::markov_gate::Form::device);
            }
            const auto markov_peer = eng.peer2(ds::markov_agreement_word(markov), ds::markov_agreement_sets(markov));
            if (markov_peer[0] != ds::markov_agreement_word(markov) || markov_peer[1] != ds::markov_agreement_sets(markov)) {
                eng.abort("dspark markov form mismatch");
                throw std::runtime_error("STRIX_MM_MARKOV / _C / _H / _XCHG / _CHECK differ between the ranks");
            }
            const auto markov_gate = ds::markov_gate_form(markov);
            std::printf("rank %u: dspark markov %s (C %u, |H| %u, exchange %s, check %u, gate %s (%s))\n", opt.rank,
                        ds::markov_form_name(markov.form), markov.candidates, markov.high_norm,
                        markov.device_exchange ? "device" : "host", markov.check ? 1U : 0U,
                        strix::spec::dspark::markov_gate::name(markov_gate.form), markov_gate.reason);
            std::printf("rank %u: dspark %s%s loaded in %.1f s (%.2f GB device, rings %.0f MB, %u slots)\n", opt.rank, dspark_dir.c_str(),
                        dspark_exl3.empty() ? "" : (" + EXL3 " + dspark_exl3).c_str(), secs(t0, Clock::now()),
                        static_cast<double>(drafter->weight_bytes()) / 1e9, static_cast<double>(drafter->ring_bytes()) / 1e6, opt.slots);
            std::fflush(stdout);
        }
        phases.mark("drafter-device");
        (void)eng.reserve_nested(drafter != nullptr);
        // A protocol/capacity handshake before any check or READY, independent of rank-1 environment policy.
        const auto peer_capacity = eng.peer(eng.nested_rows());
        if (peer_capacity != eng.nested_rows()) {
            eng.abort("nested capacity mismatch");
            throw std::runtime_error("nested capacity mismatch");
        }
        phases.mark("nested+peer");
        const bool session_cli = !session_options.prompt.empty() || !session_options.load.empty();
        try { session_config = strix::minimax::defaults::session_policy(cli, lookup, session_cli); }
        catch (const std::exception& e) { session_config.enabled = false; session_config.reason = e.what(); }
        const char* session_switch = ::strix::levers::raw("STRIX_SESSION_CACHE");
        const bool session_explicit = session_cli || (session_switch &&
            (std::string(session_switch) == "1" || std::string(session_switch) == "on"));
        bool prefix_agreed = false;
        // The cohort route retains prefixes by default (its slots' prefill rows, restored at the reuse alignment: ids equal
        // the cold prefill); STRIX_MM_SERVE_PREFIX=0 turns that off. The private lead keeps its opt-in.
        const bool copy_verify = copy_verify_rows != 0U && eng.max_step_rows() == copy_verify_rows;
        const bool cohort_request = wide_cohort || copy_verify || cohort_route_requested(eng.slots());
        const bool cohort_prefix = cohort_request && cohort_prefix_requested();
        const bool prefix_requested = session_config.reason != "baseline" && (lead::prefix_cache_requested() || cohort_prefix);
        bool conversation_agreed = false;
        const bool conversation_requested = prefix_requested && lead::conversation_cache_requested();
        bool cohort_agreed = false;
        const bool session_vote = ms::session_hello(eng, session_config.reason != "baseline" &&
            (session_config.enabled || session_explicit), prefix_requested, &prefix_agreed, eng.prefill_reuse_rows(),
            conversation_requested, &conversation_agreed, sv::pair_sampling_replays_seeds() ? &shared.sampling : nullptr,
            cohort_request, &cohort_agreed);
        // Every condition below is agreed by both ranks (hello votes, negotiated transport), so both take one route.
        if (cohort_agreed) {
            const char* refused = nullptr;  // the session command line runs on the shared route too (cohort_session_cli)
            if (refused) std::printf("minimax serve: cohort route off (%s); private lead\n", refused);
            cohort_route = refused == nullptr;
        }
        if (!cohort_route && opt.rank == 0U) {
            const char* reason = opt.slots == 1U ? "native-single-slot" : "cohort-disabled";
            const char* group_setting = lookup("STRIX_SERVE_PREFILL_GROUP");
            if (group_setting && std::string_view(group_setting) == "auto")
                sv::report_prefill_group({.explicit_mode = true}, sv::PrefillGroupCapacity::refused(reason), opt.slots);
            if (strix::envcfg::parse_flag(lookup("STRIX_SERVE_BURST_ADMISSION"), false, strix::EnvFlagMatch::exact))
                strix::profile::record_decline({"STRIX_SERVE_BURST_ADMISSION", "1", "0",
                    strix::profile::DeclineOrigin::backend, "phase=prefill", reason}, std::cerr);
            if (strix::envcfg::parse_flag(lookup("STRIX_SERVE_ROLLING_PREFILL"), false, strix::EnvFlagMatch::exact))
                strix::profile::record_decline({"STRIX_SERVE_ROLLING_PREFILL", "on", "off",
                    strix::profile::DeclineOrigin::load, {}, reason}, std::cerr);
        }
        if (wide_cohort && !cohort_route) throw std::invalid_argument("MiniMax lane speculation needs the shared cohort route");
        if (lane_spec == sv::PairLaneSpec::speculate && (!drafter || dspark_mode == ds::Mode::off || dspark_inflight == 0U))
            throw std::invalid_argument("STRIX_MM_SERVE_LANE_SPEC=1 requires an enabled DSpark drafter and context capacity");
        if (slot_draft && (!cohort_route || !drafter || dspark_mode == ds::Mode::off || dspark_inflight < 2U))
            throw std::invalid_argument("STRIX_MM_SERVE_SLOT_DRAFT needs the shared cohort route and an enabled DSpark drafter with inflight >= 2");
        if (slot_draft) std::printf("rank %u: MiniMax cohort DSpark slot owners (local vocabulary shard)\n", opt.rank);
        // Agreed on both ranks: a prefix vote cast only for the cohort route does not turn reuse on in the private lead.
        if (!cohort_route && prefix_agreed && !lead::prefix_cache_requested()) prefix_agreed = false;
        cohort_options.reuse_rows = cohort_route && prefix_agreed ? eng.prefill_reuse_rows() : 0U;
        // A named turn keeps the whole history, with prefill provenance recorded separately.
        bool cohort_turns = cohort_route && prefix_agreed && session_vote && session_config.enabled;
        if (cohort_route)
            std::printf("minimax serve: cohort route prefix reuse %s\n", prefix_agreed ? "on (slot prefixes, aligned)" : "off");
        if (prefix_requested && !prefix_agreed)
            std::printf("minimax serve: prefix reuse off (peer vote or prefill alignment differs)\n");
        if (conversation_requested && !conversation_agreed)
            std::printf("minimax serve: conversation cache off (peer vote differs); chunk-aligned reuse stays\n");
        run.prefix_reuse = prefix_agreed;
        shared.prefix_reuse = prefix_agreed;
        shared.prefill_int4_regime = [&eng](std::uint64_t rows) { return eng.prefill_int4_regime(rows); };
        run.conversation = conversation_agreed;
        shared.conversation = conversation_agreed;
        eng.set_unaligned_resume(conversation_agreed);
        strix::LoaderSnapshot tokenizer_snapshot;
        if (cohort_options.reuse_rows) {
            // Include the actual loaded files and executable (including the chat template).
            // Only rank 0 reads the tokenizer. Recheck that same file after parsing.
            auto snapshot = eng.loader_snapshot();
            if (opt.rank == 0U && !check_only) {
                const assets::Input tokenizer_input(opt.model_dir + "/tokenizer.json", &tokenizer_snapshot);
                snapshot.insert(snapshot.end(), tokenizer_snapshot.begin(), tokenizer_snapshot.end());
            }
            cli.rank = opt.rank;
            const auto model = strix::model_content_identity_hex(pair_model_identity);
            auto fields = defaults::cohort_cache_fields(cli, lookup, model, strix::route::fingerprint(),
                                                        cohort_options.reuse_rows, eng.max_step_rows());
            fields["gpu-runtime"] = ds::DeviceDrafter::runtime_identity();
            const auto record = session::compatibility(std::move(fields), snapshot, "/proc/self/exe");
            const auto producer = strix::sha256_bytes(std::as_bytes(std::span(record)));
            const auto limit = defaults::cohort_state_budget(lookup, session_options.budget);
            const auto pair = strix::pair::agree_state_retention(opt.rank, producer.bytes, limit, [&](auto send, auto recv) {
                eng.exchange_bytes(send.data(), recv.data(), send.size_bytes());
            });
            cohort_options.state_budget = pair.budget;
            cohort_turns = cohort_turns && pair.budget != 0U;
            shared.prefix_identity = {model, session::sha(pair.producers), "minimax-kv-rows-tp2-v2", 1};
            std::printf("rank %u: MiniMax cohort snapshot bytes=%llu local-limit=%llu policy=%s\n", opt.rank,
                        static_cast<unsigned long long>(pair.budget), static_cast<unsigned long long>(limit),
                        !pair.budget ? "off-no-budget" : pair.budget < limit ? "peer-limited" : "local-limit");
        } else if (prefix_agreed) {
            const auto snapshot = eng.loader_snapshot();
            strix::verify_loader_snapshot(snapshot);
            const auto record = strix::minimax::session::compatibility(
                {{"world","2"},{"capacity",std::to_string(opt.capacity)},{"slots",std::to_string(opt.slots)},
                 {"max_rows",std::to_string(opt.max_rows)},{"producer","resident-prefill-v1"}}, snapshot, "/proc/self/exe");
            const auto digest = strix::minimax::session::sha(std::span(
                reinterpret_cast<const std::uint8_t*>(record.data()), record.size()));
            shared.prefix_identity = {digest, digest, "minimax-resident-prefill-tp2-v1", 2};
        }
        if (session_vote && cohort_route) {
            session_config.enabled = false;
            session_config.reason = cohort_turns ? "cohort route (named sessions in the shared KV home)" :
                                                   "cohort route (named sessions off)";
        }
        if (session_vote && !cohort_route) {
            try {
                if (session_cli) {
                    session_config = strix::minimax::defaults::session_config(cli, lookup, UINT64_MAX, true,
                        !session_options.save.empty() ? session_options.save : !session_options.load.empty() ? session_options.load : session_options.directory);
                    if ((!session_options.save.empty() || !session_options.load.empty()) && !session_config.disk) {
                        session_config.enabled = false; session_config.reason = session_config.disk_reason;
                    }
                } else session_config = strix::minimax::defaults::session_config(cli, lookup);
            } catch (const std::exception& e) { session_config.enabled = false; session_config.reason = e.what(); }
            if (!session_options.budget) session_options.budget = session_config.ram_bytes;
            if (session_cli || session_options.directory.empty()) session_options.directory = session_config.directory;
            session_options.max_parked = session_config.max_parked;
            session_options.disk_budget = session_config.disk_bytes;
            session_options.disk_enabled = session_config.disk;
            const bool session_on = session_config.enabled;
            prepare_cache_owner(session_options.budget ? session_options.budget : UINT64_MAX);

            // Named sessions decode without the drafter by default: its taps force the ungrouped prefill (a 6.9K-token
            // first turn took 22 s instead of 13 s) and fixed-width-one drafting gave no decode gain there; output ids
            // are the same either way (target greedy). STRIX_MM_SESSION_DRAFT=1 keeps the drafter for named sessions.
            if (!session_cli) {
                const char* draft_env = ::strix::levers::raw("STRIX_MM_SESSION_DRAFT");
                session_options.draft = drafter != nullptr && draft_env != nullptr && std::string_view(draft_env) == "1";
            }
            session_runtime = strix::minimax::session::admit_runtime_pair(
                {session_on, session_explicit, session_config.reason}, eng.rank(),
                [&](const strix::minimax::session::StartupVote& vote) { return strix::minimax::session::exchange_startup(eng, vote); }, [&] {
                    std::fprintf(stderr, "session cache admission: ram_bytes=%llu disk_bytes=%llu disk=%s\n",
                        static_cast<unsigned long long>(session_options.budget), static_cast<unsigned long long>(session_options.disk_budget),
                        session_options.disk_enabled ? "on" : "off");
                    return with_cache_owner(session_options.budget, [&](const auto& owner) {
                        return std::make_unique<strix::minimax::session::Runtime>(eng,drafter.get(),opt,"/proc/self/exe",session_options,dspark_dir,dspark_exl3,draft_file ? draft_file->loader_snapshot() : strix::LoaderSnapshot{}, owner);
                    });
                }, [](const std::string& line) {
                    std::fprintf(stderr, "%s\n", line.c_str());
                });
        } else {
            std::fprintf(stderr, "session cache: off (%s)\n", session_config.reason.c_str());
        }
        phases.mark("session");
        if (session_runtime && session_cli) {
            strix::minimax::session::run_cli(*session_runtime,session_options); exit_code = 0; return;
        }

        if (!check.empty()) {
            const int bad = native::resume_check(eng, run, check, check_tokens, check_nested, check_child_layers);
            std::printf("rank %u resume-check: %s\n", opt.rank, bad == 0 ? "ALL IDENTICAL" : "MISMATCH");
            std::fflush(stdout);
            if (bad != 0) { exit_code = 4; return; }
            if (check_only) {  // structural gates only (e.g. a small --max-rows: groups then a single chunk), no serving
                std::printf("rank %u: check only, STOPPED\n", opt.rank);
                exit_code = 0; return;
            }
        }
        // taps only while DSpark is on (both ranks read the same STRIX_MM_SERVE_DSPARK; runtime switches via Command::taps)
        if (!drafter || dspark_mode == ds::Mode::off)
            std::fprintf(stderr, "rank %u: MiniMax decode: plain (DSpark %s)\n",
                         opt.rank, dspark_mode == ds::Mode::off ? "off" : "assets missing");
        const bool dspark_on = drafter != nullptr && dspark_mode == ds::Mode::on && lane_spec != sv::PairLaneSpec::plain;
        if (drafter != nullptr) eng.set_taps(dspark_on);
        if (cohort_route) {
            // Drafter contexts as the private lead keeps them: auto only while one request is in flight, on while at
            // most --dspark-inflight are.
            cohort_options.capacity = eng.capacity();
            cohort_options.lane_spec = lane_spec;
            cohort_options.step_rows = eng.max_step_rows();
            cohort_options.single_slot_copy_verify = copy_verify;
            cohort_options.sampling = shared.sampling && eng.slots() <= cohort::score_rows(cohort_options.step_rows);
            cohort_options.drafter_inflight = drafter == nullptr || dspark_mode == ds::Mode::off || lane_spec == sv::PairLaneSpec::plain ? 0U :
                dspark_mode == ds::Mode::automatic && !slot_draft && !wide_cohort ? std::min<std::uint32_t>(dspark_inflight, 1U) : dspark_inflight;
            if (wide_cohort)
                std::printf("rank %u: MiniMax lane-spec=%s round-rows=%u verify-pass-rows=%u\n", opt.rank,
                            sv::pair_lane_spec_name(lane_spec), sv::pair_round_rows(lane_spec, eng.slots(), cohort_options.step_rows),
                            cohort_options.step_rows);
            cohort_options.taps_always = dspark_on;
            std::printf("rank %u: MiniMax serve: cohort route (shared multi-request decoder, %u lanes, sampling %s, "
                        "dspark %s, drafter contexts <= %u live)\n", opt.rank, eng.slots(),
                        cohort_options.sampling ? "on" : "off", ds::mode_name(dspark_mode), cohort_options.drafter_inflight);
            std::fflush(stdout);
        }
        if (opt.rank != 0) {
            std::printf("%s\n", phases.line("rank 1").c_str());
            std::fflush(stdout);
            return;
        }
        {
            shared.policy.nest = env_num("STRIX_MM_SERVE_NEST", 1) != 0;
            shared.nest_rows = eng.nested_rows();
            shared.nest_reason = eng.nested_reason();
            shared.nest_taps = drafter != nullptr;
            shared.policy.sched = ms::sched_mode(::strix::levers::raw("STRIX_MM_SERVE_SCHED"));
            shared.policy.service_ms = ms::service_ms(::strix::levers::raw("STRIX_MM_SERVE_SERVICE_MS"));
            shared.policy.short_first = env_num("STRIX_MM_SERVE_SHORT_FIRST", 1) != 0;
            shared.unlimited_reason = eng.prefill_unlimited_reason();
            shared.policy.gap_ms = ms::gap_ms(::strix::levers::raw("STRIX_MM_SERVE_GAP_MS"));
            shared.policy.dspark_mode = dspark_mode;
            const char* lookup_env = ::strix::levers::raw("STRIX_MM_LOOKUP");
            shared.policy.lookup = lookup_env == nullptr ? draft_data::lookup : std::strcmp(lookup_env, "0") != 0;
            shared.policy.dspark_prior = dspark_prior;
            shared.policy.inflight = dspark_inflight;
            shared.policy.context_rows = long_contexts ? eng.capacity() : 0U;
            shared.policy.draft_slots = static_cast<std::uint32_t>(std::clamp(env_num("STRIX_MM_SERVE_DRAFT_SLOTS", 8), 1.0, 8.0));
        }
        auto& session_service = sessions;
        auto refresh_session_metadata = [this] {
            try {
                sessions.tasks.publish_metadata(ms::session_metadata(*session_runtime, session_counts, true),
                                                       ms::session_metadata(*session_runtime, session_counts, false));
            } catch (const std::exception& e) {
                auto error = sv::session_error("unavailable", std::string(e.what()) + "; retry after 1 second", 503);
                sessions.tasks.publish_metadata(error, error);
            }
        };
        if (session_runtime) {
            refresh_session_metadata();
            session_service.execute = [this, refresh_session_metadata](const std::string& body, const ms::SessionService::Publish& publish) {
                auto reply = ms::session_execute(*engine_owner, *session_runtime, body, session_counts, publish);
                refresh_session_metadata();
                return reply;
            };
        }
        auto& oi = info;
        oi.model = model_id;
        oi.context_tokens = opt.capacity;
        oi.slots = opt.slots;
        oi.transport = comm.transport_name();
        oi.load_seconds = lr.seconds;
        oi.device_used_bytes = static_cast<std::uint64_t>(std::max(0.0, lr.device_gib) * 1073741824.0);
        oi.draft = drafter != nullptr;
        oi.prefix_cache = prefix_agreed;

        session_enabled = session_runtime != nullptr;
        session_admin = session_enabled;
        if(deployment_plan) {
            deployment.deployment_json=[deployment_plan]{return deployment_plan->to_json();};
            deployment.deployment_id=[deployment_plan]{return deployment_plan->hash();};
        }
        {
            // Replica router admission: the pair hello's values (pack content, profile and route fingerprints) and
            // the drafter, so two workers admit each other only when they return the same tokens.
            const auto resolution = strix::minimax::defaults::profile_resolution(strix::envcfg::text);
            char levers[64];
            std::snprintf(levers, sizeof levers, "profile=%016llx|route=%016llx|draft=%u",
                static_cast<unsigned long long>(resolution.fingerprint()),
                static_cast<unsigned long long>(strix::route::fingerprint()), drafter != nullptr ? 1U : 0U);
            sv::bind_worker_execution_identity(deployment, "minimax", strix::model_content_identity_hex(pair_model_identity),
                strix::profile::name(resolution.profile), levers);
        }
        const auto tok=MinimaxTokenizer::load(opt.model_dir + "/tokenizer.json");
        strix::verify_loader_snapshot(tokenizer_snapshot);
        run.sampling_vocab = tok->vocab_size();
        tokenizer=api_tokenizer(tok);
        if (cohort_route) {
            cohort_native = std::make_unique<CohortNative>(run, slot_draft, shared.prefix_identity.profile);
            cohort_lead = cohort::make_lead(*cohort_native, eng, eng.slots(), cohort_options);
            {  // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
                const auto phase = strix::serve::co_forward_phase_program(strix::minimax::defaults::profile_resolution(lookup, settings.opt.rank).profile, {});
                cohort_lead.backend->set_phase_program(phase);
                strix::serve::print_co_forward_receipt(stderr, "minimax", phase, cohort_lead.backend->forward_prompt_rows().phase_programs);
            }
            cohort::DrafterPolicy drafter_policy;
            drafter_policy.mode = dspark_mode;
            drafter_policy.prior = dspark_prior;
            drafter_policy.assets = drafter != nullptr;
            drafter_policy.inflight = cohort_options.drafter_inflight;
            drafter_policy.live_gate = lane_spec == sv::PairLaneSpec::speculate;
            drafter_policy.chunk_rows = opt.max_rows;
            drafter_policy.max_rows = long_contexts ? eng.capacity() : opt.max_rows;
            drafter_policy.prompt_text = [tok](const std::vector<std::uint32_t>& ids) { return tok->decode(ids, true); };
            auto hooks = cohort::session_hooks(eng.capacity(), cohort_options.sampling, shared.sampler_options,
                                               std::move(drafter_policy), [this] {
                if (g_stop.load()) queue.shutdown();  // a signal ends the owner between requests
                cohort_lead.replica->keepalive();
                runner_owner->quiesce();  // both ranks idle (rank 1 quiesces on the keepalive), as the private lead's heartbeat
            });
            if (cohort_options.reuse_rows != 0U) {
                // The shared KV home (CohortLaneStore): prompt checkpoints of the slots' reuse-aligned prefill rows, each
                // rank holding its own share (one logical payload per lane), under the session layer's RAM budget.
                hooks.retention.identity = shared.prefix_identity;
                hooks.retention.fixed_prefill_row_bytes = mm::Engine::kStateRowBytes;
                hooks.retention.policy.max_entries = 64;
                hooks.retention.policy.max_bytes = cohort_options.state_budget;
                if (cohort_turns || conversation_agreed)
                    hooks.retention.resident = sv::CohortRetention::Resident::prompt;
                if (cohort_turns) {
                    // conversation mode: named sessions keep their complete turns (session / session_id), at most
                    // max_parked of them, each bounded by the whole context's rows
                    hooks.retention.policy.completed_turns = true;
                    hooks.retention.policy.max_entries = std::max<std::uint64_t>(session_config.max_parked, 1U);
                    const std::uint64_t turn_bytes = eng.capacity() * mm::Engine::kStateRowBytes;
                    session_enabled = true;  // the API passes `session` to the job (the shared home keeps the turns)
                    hooks.turn = [turn_bytes](const sv::GenerationJob& job) -> std::shared_ptr<const sv::CohortTurn> {
                        const std::string& id = !job.session_id.empty() ? job.session_id : job.session;
                        if (id.empty()) return {};
                        auto turn = std::make_shared<sv::CohortTurn>();
                        turn->metadata = {id, "minimax-chat", "pair-tp2", ""};
                        turn->max_state_bytes = turn_bytes;
                        return turn;
                    };
                }
            }
            const auto regime_cap = p.lane_spec_regime ? std::optional{sv::kLaneSpecRegimeMaxLive} : std::nullopt;
            auto cohort_config = cohort::config(eng.capacity(), true, eng.slots(), lane_spec, cohort_options.step_rows,
                                                regime_cap, settings.round_prices ? &*settings.round_prices : nullptr,
                                                shared.policy.short_first);
            if (regime_cap) {
                std::string caps;
                for (const auto cap : cohort_config.max_draft_by_live)
                    caps += (caps.empty() ? "" : ",") + std::to_string(cap);
                std::fprintf(stderr, "strix-pair-lane-spec/v1 mode=regime verify_pass_rows=%u prices=%s draft_caps=%s\n",
                             cohort_options.step_rows, settings.round_prices ? "frozen-table" : "prior", caps.c_str());
            }
            {  // Bounded prompt pieces beside decoding lanes (stepped engine prefill tasks, read in layer slices): a quarter
               // of the engine chunk per piece, one decode round each (share 0); the task's units and bits do not depend
               // on it. A co-forward phase program keeps whole prompts.
               // STRIX_SERVE_PROMPT_PIECES=0 = whole prompts (the shared binder's off switch).
                const bool co_forward = cohort_lead.backend->phase_program().enabled;
                const std::uint32_t piece = co_forward ? 0U : std::max(1U, settings.opt.max_rows / 4U);
                if (piece != 0U && piece < cohort_config.prompt_slice)
                    sv::bind_mixed_service(cohort_config, {piece, 0.0}, sv::PromptPieceRule{1U, 0U}, cohort_config.prompt_slice);
                std::fprintf(stderr, "minimax prompt pieces: %s rows=%u share=%.1f%s\n",
                             cohort_config.prompt_slice_decoding != 0U ? "on" : "off", cohort_config.prompt_slice_decoding,
                             cohort_config.prompt_share,
                             cohort_config.prompt_slice_decoding != 0U ? "" : co_forward ? " reason=co-forward"
                             : piece == 0U || piece >= cohort_config.prompt_slice ? " reason=one-piece" : " reason=off-switch");
            }
            const char* lookup_windows = lookup("STRIX_MM_LOOKUP");  // =0 drops the lookup windows, as on the Lead
            cohort_config.context_draft = lane_spec != sv::PairLaneSpec::plain &&
                (lookup_windows == nullptr || std::strcmp(lookup_windows, "0") != 0);
            if (copy_verify) {
                cohort_config.sampled_drafts = false;
                const auto depth = copy_verify_rows - 1U;
                cohort_config.max_draft = depth;
                cohort_config.max_draft_by_live = {depth, depth, 0U};
                cohort_config.draft.max_rows = depth;
                std::fprintf(stderr, "strix-minimax-copy-verify/v1 max_rows=%u mode=greedy\n", copy_verify_rows);
            }
            // STRIX_SERVE_STEP_TRACE=1: one stderr line per scheduler step (diagnostic; no schedule or bits change)
            const char* step_trace = lookup("STRIX_SERVE_STEP_TRACE");
            cohort_config.trace_steps = step_trace != nullptr && std::strcmp(step_trace, "1") == 0;
            if (cohort_config.trace_steps) {
                // diagnostic: each request's prompt ids and, when it ends, its ids and restored rows (the home's keys)
                auto prepare = std::move(hooks.prepare);
                hooks.prepare = [prepare = std::move(prepare)](const sv::GenerationJob& job, sv::CohortRequest& request) {
                    if (prepare) prepare(job, request);
                    std::string line = "cohort-trace prompt session '" + (!job.session_id.empty() ? job.session_id : job.session) +
                                       "' n " + std::to_string(job.prompt.size()) + " ids";
                    for (const auto id : job.prompt) line += " " + std::to_string(id);
                    std::fprintf(stderr, "%s\n", line.c_str());
                };
                auto finished = std::move(hooks.finished);
                hooks.finished = [finished = std::move(finished), wide_cohort](const sv::GenerationJob& job, const sv::CohortResult& result) {
                    if (wide_cohort) sv::trace_pair_lane_ids(job.prompt, result);
                    std::string line = "cohort-trace result restored " + std::to_string(result.restored) + " n " +
                                       std::to_string(result.ids.size()) + " ids";
                    for (const auto id : result.ids) line += " " + std::to_string(id);
                    std::fprintf(stderr, "%s\n", line.c_str());
                    if (finished) finished(job, result);
                };
            }
            cohort_session = std::make_unique<sv::CohortSession>(queue, *cohort_lead.replica, cohort_config,
                                                                 std::move(hooks));
            concurrent_cohort = eng.slots() >= 2U;
            if (session_cli) {
                // the session command line through the shared home's disk tier (one named session, then exit)
                if (!cohort_turns) throw std::runtime_error("MiniMax session command line: named sessions are off");
                sv::CohortCliOptions cli_options;
                cli_options.id = session_options.id;
                cli_options.prompt = session_options.prompt;
                cli_options.load = session_options.load;
                cli_options.save = session_options.save;
                cli_options.suffix = session_options.suffix;
                cli_options.output = session_options.output;
                cli_options.control_output = session_options.control_output;
                cli_options.generate = session_options.generate;
                cli_options.suffix_generate = session_options.suffix_generate;
                const std::uint64_t turn_bytes = eng.capacity() * mm::Engine::kStateRowBytes;
                const auto r = sv::run_cohort_cli(*cohort_session, queue, cli_options,
                    [turn_bytes](const std::string& id) -> std::shared_ptr<const sv::CohortTurn> {
                        auto turn = std::make_shared<sv::CohortTurn>();
                        turn->metadata = {id, "minimax-chat", "pair-tp2", ""};
                        turn->max_state_bytes = turn_bytes;
                        return turn;
                    });
                std::printf("rank 0: session cli (shared home): history %zu ids, continuation %zu ids, restored %llu rows\n",
                            r.history.size(), r.suffix_ids.size(), static_cast<unsigned long long>(r.restored));
                std::fflush(stdout);
                exit_code = 0;
                return;
            }
        } else {
            lead_owner=make_lead<mm::Engine,Runner>(eng,run,opt.max_rows,dspark_on,g_stop,
                session_runtime ? &sessions : nullptr);
        }
        if (!p.token_prompts.empty()) {
            const std::array stops{tok->eos_id()};
            std::cout << sv::run_token_cli_batch(runtime(), queue, p.token_prompts, p.max_tokens, stops).dump() << '\n';
            exit_code = 0;
            return;
        }
        phases.mark("tokenizer+lead");
        std::printf("%s\n", phases.line("rank 0").c_str());
        std::fflush(stdout);
        } catch (...) { fail(); throw; }
    }
    ~NativeAssets() override { close(); close_cohort(); }
    std::optional<int> startup() override {return exit_code;}
    [[nodiscard]] bool supports_sampling() const noexcept override {
        if(cohort_session)return cohort_options.sampling;
        return lead_owner && lead_owner->supports_sampling();
    }
    sv::SessionRuntime& runtime() override {
        if(cohort_session)return cohort_session->runtime();
        if(!lead_owner)throw std::logic_error("MiniMax follower/qualification has no leader runtime");
        return lead_owner->runtime();
    }
    int follow() override {
        if(cohort_route) {
            cohort_native=std::make_unique<CohortNative>(*runner_owner, slot_draft, shared.prefix_identity.profile);
            // after rank 0's idle keepalive both ranks are at an idle boundary: the private follower's heartbeat quiesce
            const auto messages=cohort::follow(*cohort_native,*engine_owner,engine_owner->slots(),cohort_options,
                                               [this]{ runner_owner->quiesce(); });
            if (cohort_options.lane_spec == sv::PairLaneSpec::speculate) runner_owner->report_packed_drafts();
            std::printf("rank 1: cohort route, %llu control messages\n",static_cast<unsigned long long>(messages));
            std::printf("rank 1: STOPPED\n"); return 0;
        }
        native::follow(*engine_owner,*runner_owner,session_runtime.get());
        std::printf("rank 1: STOPPED\n"); return 0;
    }
    void close() noexcept override {
        g_stop.store(true); ServiceAssets::close();
        if(lead_owner)lead_owner->runtime().shutdown();
        if(cohort_session)cohort_session->runtime().shutdown();
    }
    void fail() noexcept override {
        close();
        try {if(engine_owner)engine_owner->abort("serve lifecycle failure");} catch(...) {}
        // Setup can fail before Engine construction. Wake the peer in that case,
        // and still close the host channel if the engine's abort itself failed.
        try {if(transport)transport->abort("serve lifecycle failure");} catch(...) {}
    }
};
} // namespace
std::unique_ptr<ServiceAssets> load_native_service(const ServePreparation& p) {
    strix::device::bind_hip_service();
    return std::make_unique<NativeAssets>(p);
}
} // namespace strix::minimax::serve
#else
namespace strix::minimax::serve {
std::unique_ptr<ServiceAssets> load_native_service(const ServePreparation&) {
    throw std::runtime_error("MiniMax native execution unavailable: build the native engine and required local assets; CPU reference operations do not execute this model");
}
} // namespace strix::minimax::serve
#endif
