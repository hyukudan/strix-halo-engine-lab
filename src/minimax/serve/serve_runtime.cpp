#include "strix/route_receipt.hpp"
#include "serve_runtime.hpp"
#include <stdexcept>
#ifdef STRIX_MINIMAX_NATIVE
#include "strix/dist/communicator_hip.hpp"
#include "strix/device/hip_gate.hpp"
#include "strix/deploy/minimax_layercut.hpp"
#include "serve_runner.hpp"
#include "minimax/serve/minimax_cohort.hpp"
#include "minimax/serve/minimax_tokenizer.hpp"
#include "strix/dist/open_transport.hpp"
#include "xport/borrowed_transport.hpp"
#include "minimax/xfer/minimax_xfer.hpp"
#include "strix/minimax/session_startup.hpp"
#include "strix/serve/startup_phases.hpp"
#include <csignal>
#include <cstring>
#include <cstdio>
#include <cstdlib>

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

// The shared multi-request decoder route (opt-in, STRIX_MM_SERVE_COHORT=1 on both ranks; minimax_cohort.hpp): the
// engine calls it binds. Prefill is the private lead's whole-prompt call sequence (a task opened, with the drafter's
// prefill taps when the lane holds a context, then resumed to completion); decode the runner's step with the drafter
// context appends; draft the runner's DSpark block (both ranks); sampling the runner's pair slice exchange. Task ids and
// generations count the calls, the same on both ranks.
struct CohortNative {
    explicit CohortNative(Runner& runner) : run(runner) {}
    Runner& run;
    std::uint64_t task = 0;
    std::uint32_t slots() const { return run.eng.slots(); }
    bool drafter() const { return run.dd != nullptr; }
    void set_taps(bool on) { run.eng.set_taps(on); }
    void retire(std::uint32_t mask) { run.retire_contexts(mask); }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context) {
        if (pos0 != 0) throw std::logic_error("MiniMax cohort route: a prompt is one prefill from position 0");
        ++task;
        run.prefill_begin(slot, tokens, context, task, 0, task, 0);
        std::uint32_t next = 0;
        while (!run.prefill_unit(~0U, &next)) {}
        return next;
    }
    std::vector<std::uint32_t> step(std::span<const mm::Row> rows, std::uint32_t append) {
        auto next = run.step(rows, append);
        if (append != 0U) Runner::synchronize();  // as the private lead's step plan: appends complete before the next call
        return next;
    }
    void draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
               std::vector<double>& probability) {
        const auto d = run.draft(slot, anchor, pos);
        tokens.assign(d.tokens.begin(), d.tokens.end());
        probability.clear();  // the device block carries tokens only (greedy DSpark), as the cohort's propose_slot
    }
    void sample_outputs(std::size_t rows, std::uint32_t mask, std::span<const sv::PairSamplingRow> choices,
                        std::span<std::uint32_t> out) {
        run.sample_outputs(rows, mask, choices, out);
    }
};
inline bool cohort_route_requested() {
    return strix::envcfg::flag("STRIX_MM_SERVE_COHORT", false, strix::EnvFlagMatch::exact);
}


class NativeAssets final : public ServiceAssets {
    // Reverse destruction: Lead -> sessions -> Runner/drafter -> engine ->
    // communicator -> exchanger -> host transport. Base queue/Shared live longer.
    ServePreparation settings;
    std::unique_ptr<strix::dist::DeviceExchange> gpu_direct;
    std::unique_ptr<strix::dist::Transport> transport;
    std::unique_ptr<strix::minimax::xfer::Exchanger> exchanger;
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
    cohort::Options cohort_options;  // the same on both ranks (pair-agreed capacity, sampling and DSpark settings)
    std::unique_ptr<CohortNative> cohort_native;
    cohort::Lead<CohortNative> cohort_lead;
    std::unique_ptr<sv::CohortSession> cohort_session;
    std::optional<int> exit_code;
    void close_cohort() noexcept {
        cohort_session.reset();
        cohort_lead.close();
    }
public:
    explicit NativeAssets(const ServePreparation& p) : settings(p) {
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
        auto deploy_spec=p.deploy_spec; auto deploy_provider=p.deploy_provider;
        std::shared_ptr<const strix::deploy::Plan> deployment_plan;
        // Parse the retained native session CLI before constructing transport/device.
        strix::minimax::session::RunOptions session_options;
        for(std::size_t i=0;i<p.session_arguments.size();++i) {
            const auto& a=p.session_arguments[i];
            if(!strix::minimax::session::parse_option(session_options,a,[&] {return p.session_arguments.at(++i);}))
                throw std::invalid_argument("unknown session option " + a);
        }
        const strix::minimax::defaults::Lookup lookup=[](const char* key){return std::getenv(key);};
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
        strix::dist::Group group;
        group.transport_capabilities = capabilities;
        group.rank = opt.rank;
        group.world = 2;
        group.plan = 0x4d4d5331ULL;  // "MMS1"
        if (deployment_plan) group.plan ^= std::stoull(deployment_plan->hash(),nullptr,16);
        const std::size_t max_bytes = std::max<std::size_t>(std::size_t{opt.max_rows} * 6144, 256 * 782 * 128) * sizeof(float);
        // exchange module for the decode steps (default on, STRIX_MM_XFER=off disables)
        const char* xfer_env = std::getenv("STRIX_MM_XFER");

        if (xfer_env == nullptr || std::string(xfer_env) != "off") {
            strix::minimax::xfer::Options xo;
            xo.rank = opt.rank;
            xo.capacity = strix::minimax::xfer::MmSchedule::row_bytes(8);
            xo.stream = nullptr;
            xo.from_env();
            exchanger = std::make_unique<strix::minimax::xfer::Exchanger>(std::make_unique<Borrowed>(*transport), xo);
        }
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
        if (exchanger) eng.set_exchanger(exchanger.get(), true);
        const auto lr = eng.load();
        phases.mark("weights");
        const std::uint32_t dspark_config = 0x4d4d0400U | (static_cast<std::uint32_t>(dspark_prior) << 7) | (static_cast<std::uint32_t>(dspark_mode) << 5) |
                                            (dspark_dir.empty() ? 0U : 16U) | dspark_inflight;
        eng.agree_pair(pair_model_identity, true, dspark_config);
        std::printf("rank %u: load %.1f s, device used %.1f GiB\n", opt.rank, lr.seconds, lr.device_gib);
        std::fflush(stdout);
        phases.mark("peer-agree");
        // DSpark drafter on both ranks (both run every draft command; the target's residual taps are replicated)
        runner_owner = std::make_unique<Runner>(eng, comm);
        auto& run = *runner_owner;
        if (!dspark_dir.empty()) {
            const auto t0 = Clock::now();
            draft_file = draft_read.get();
            phases.mark(draft_overlap ? "drafter-read-join" : "drafter-read");
            ds::DeviceDrafter::Options dopt;
            dopt.slots = opt.slots;
            dopt.capacity = opt.capacity;
            if (const char* e = std::getenv("STRIX_MM_DSPARK_ATTN")) dopt.attn_variant = static_cast<std::uint32_t>(std::atoi(e));  // as the rank app
            drafter = std::make_unique<ds::DeviceDrafter>(draft_file->weights(), dopt);
            if (!dspark_exl3.empty()) eng.attach_draft_exl3(dspark_exl3, *drafter);
            eng.set_taps(true);  // for the drafter-context gate; then the startup policy below (both ranks)
            run.dd = drafter.get();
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
        const char* session_switch = std::getenv("STRIX_SESSION_CACHE");
        const bool session_explicit = session_cli || (session_switch &&
            (std::string(session_switch) == "1" || std::string(session_switch) == "on"));
        bool prefix_agreed = false;
        const bool prefix_requested = session_config.reason != "baseline" && lead::prefix_cache_requested();
        bool conversation_agreed = false;
        const bool conversation_requested = prefix_requested && lead::conversation_cache_requested();
        bool cohort_agreed = false;
        const bool session_vote = ms::session_hello(eng, session_config.reason != "baseline" &&
            (session_config.enabled || session_explicit), prefix_requested, &prefix_agreed, eng.prefill_reuse_rows(),
            conversation_requested, &conversation_agreed, sv::pair_sampling_replays_seeds() ? &shared.sampling : nullptr,
            cohort_route_requested(), &cohort_agreed);
        // Every condition below is agreed by both ranks (hello votes, negotiated transport), so both take one route.
        if (cohort_agreed) {
            const char* refused = prefix_agreed ? "prefix reuse is on" : session_cli ? "a session command line" :
                comm.device_exchange() != nullptr ? "a GPU-direct transport needs the follower quiesce" : nullptr;
            if (refused) std::printf("minimax serve: cohort route off (%s); private lead\n", refused);
            cohort_route = refused == nullptr;
        }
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
        if (prefix_agreed) {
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
            session_config.reason = "cohort route (named sessions are served by the private lead)";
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
                const char* draft_env = std::getenv("STRIX_MM_SESSION_DRAFT");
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
        const bool dspark_on = drafter != nullptr && dspark_mode == ds::Mode::on;
        if (drafter != nullptr) eng.set_taps(dspark_on);
        if (cohort_route) {
            // Drafter contexts as the private lead keeps them: auto only while one request is in flight, on while at
            // most --dspark-inflight are.
            cohort_options.capacity = eng.capacity();
            cohort_options.sampling = shared.sampling;
            cohort_options.drafter_inflight = drafter == nullptr || dspark_mode == ds::Mode::off ? 0U :
                dspark_mode == ds::Mode::automatic ? std::min<std::uint32_t>(dspark_inflight, 1U) : dspark_inflight;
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
            shared.policy.sched = ms::sched_mode(std::getenv("STRIX_MM_SERVE_SCHED"));
            shared.policy.service_ms = ms::service_ms(std::getenv("STRIX_MM_SERVE_SERVICE_MS"));
            shared.policy.short_first = env_num("STRIX_MM_SERVE_SHORT_FIRST", 1) != 0;
            shared.unlimited_reason = eng.prefill_unlimited_reason();
            shared.policy.gap_ms = ms::gap_ms(std::getenv("STRIX_MM_SERVE_GAP_MS"));
            shared.policy.dspark_mode = dspark_mode;
            const char* lookup_env = std::getenv("STRIX_MM_LOOKUP");
            shared.policy.lookup = lookup_env == nullptr ? draft_data::lookup : std::strcmp(lookup_env, "0") != 0;
            shared.policy.dspark_prior = dspark_prior;
            shared.policy.inflight = dspark_inflight;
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
        if(deployment_plan) {
            deployment.deployment_json=[deployment_plan]{return deployment_plan->to_json();};
            deployment.deployment_id=[deployment_plan]{return deployment_plan->hash();};
        }
        const auto tok=MinimaxTokenizer::load(opt.model_dir + "/tokenizer.json");
        run.sampling_vocab = tok->vocab_size();
        tokenizer=api_tokenizer(tok);
        if (cohort_route) {
            cohort_native = std::make_unique<CohortNative>(run);
            cohort_lead = cohort::make_lead(*cohort_native, eng, eng.slots(), cohort_options);
            cohort::DrafterPolicy drafter_policy;
            drafter_policy.mode = dspark_mode;
            drafter_policy.prior = dspark_prior;
            drafter_policy.assets = drafter != nullptr;
            drafter_policy.inflight = cohort_options.drafter_inflight;
            drafter_policy.max_rows = opt.max_rows;
            drafter_policy.prompt_text = [tok](const std::vector<std::uint32_t>& ids) { return tok->decode(ids, true); };
            auto hooks = cohort::session_hooks(eng.capacity(), cohort_options.sampling, shared.sampler_options,
                                               std::move(drafter_policy), [this] {
                if (g_stop.load()) queue.shutdown();  // a signal ends the owner between requests
                cohort_lead.replica->keepalive();
            });
            auto cohort_config = cohort::config(eng.capacity());
            const char* lookup_windows = lookup("STRIX_MM_LOOKUP");  // =0 drops the lookup windows, as on the Lead
            cohort_config.context_draft = lookup_windows == nullptr || std::strcmp(lookup_windows, "0") != 0;
            // STRIX_SERVE_STEP_TRACE=1: one stderr line per scheduler step (diagnostic; no schedule or bits change)
            const char* step_trace = lookup("STRIX_SERVE_STEP_TRACE");
            cohort_config.trace_steps = step_trace != nullptr && std::strcmp(step_trace, "1") == 0;
            cohort_session = std::make_unique<sv::CohortSession>(queue, *cohort_lead.replica, cohort_config,
                                                                 std::move(hooks));
        } else {
            lead_owner=make_lead<mm::Engine,Runner>(eng,run,opt.max_rows,dspark_on,g_stop,
                session_runtime ? &sessions : nullptr);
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
            cohort_native=std::make_unique<CohortNative>(*runner_owner);
            const auto messages=cohort::follow(*cohort_native,*engine_owner,engine_owner->slots(),cohort_options);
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
