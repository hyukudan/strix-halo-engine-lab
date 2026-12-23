#include <fstream>
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/verify/chained_verify.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/mtp/resident_causal.hpp"
#include "strix/spec/mtp/cohort_round_draft_batch.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/spec/mtp/mtp_cohort_partition.hpp"
#include "strix/cohort_small_plan.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/host_phase_timing.hpp"
#include "strix/prompt_terminal_diagnostics.hpp"
#include "strix/spec/mtp/hip_mtp_greedy_runtime.hpp"
#include "strix/spec/mtp/mtp_depth_policy.hpp"
#include "strix/spec/mtp/mtp_sidecar_binding.hpp"
#include "strix/spec/mtp/hip_mtp_window_verifier.hpp"
#include "strix/spec/mtp/mtp_batch_window_controller.hpp"
#include "strix/spec/mtp/mtp_window_schedule.hpp"
#include "strix/spec/mtp/mtp_batch_window_controller.hpp"
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include "strix/spec/mtp/hip_mtp_history_copy.hpp"
#include "strix/ple_embedding_lookup.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/session/cycle_pack.hpp"
#include <hip/hip_runtime.h>
#include <optional>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
namespace strix {
namespace {
void require(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
bool draft_batch_verify();
double cohort_context_gate();
// STRIX_SERVE_RECEIPT=1: wall time this thread spent proposing drafts since the last hip_mtp_take_serve_draft_ms().
// The outermost scope counts; with the switch unset no clock is read.
double& serve_draft_ms(){thread_local double ms=0.0;return ms;}
struct ServeDraftScope {
    static unsigned& depth(){thread_local unsigned d=0;return d;}
    bool on=strix::serve::cycle_receipt_enabled() && depth()++==0U;
    std::chrono::steady_clock::time_point t0=on?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    bool counted=strix::serve::cycle_receipt_enabled();
    void close() {
        if(!counted) return;
        counted=false;--depth();
        if(on) serve_draft_ms()+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    }
    ~ServeDraftScope(){close();}
};
// STRIX_COHORT_MAX_ROWS=2|4|8 and STRIX_COHORT_ROWS=16|32 (cohort_cycle below documents both).
std::uint32_t cohort_max_rows_override() {
    static const std::uint32_t rows=[]{const char* v=envcfg::lookup_unrecorded("STRIX_COHORT_MAX_ROWS");
        const auto n=v?std::atoi(v):0;return n==2||n==4||n==8?static_cast<std::uint32_t>(n):0U;}();
    return rows;
}
std::uint32_t cohort_budget_rows() {
    static const std::uint32_t rows=[]{const char* v=envcfg::lookup_unrecorded("STRIX_COHORT_ROWS");
        const auto n=v?std::atoi(v):(strix::cohort_auto()?16:0);return n==16||n==32?static_cast<std::uint32_t>(n):0U;}();
    return rows;
}
// STRIX_MTP_DEVICE_HANDOFF=1: a cycle that continues (no EOS, budget left) leaves its reconciliation's teacher
// cache rows queued on the predictor stream; the next draft chain enqueues behind them and its completion
// checks their status, so the host's next-cycle setup overlaps their GPU time instead of a fence. Same
// launches in the same stream order: tokens, drafts and caches are unchanged.
bool mtp_device_handoff() {
    // Default on, off under YaRN (spec::device_handoff_default).
    static const bool on=strix::envcfg::flag("STRIX_MTP_DEVICE_HANDOFF",
        spec::device_handoff_default(spec::configured_mtp_depth_policy(),spec::MtpRotaryInput::yarn()));
    return on;
}
bool session_matches(const SerialSessionContext& a,const SerialSessionContext& b) {
    return a.execution_identity==b.execution_identity && a.state_layout_identity==b.state_layout_identity &&
        a.runtime_compatibility_identity==b.runtime_compatibility_identity &&
        a.next_position==b.next_position && a.committed_tokens==b.committed_tokens &&
        a.health==b.health && a.state.valid==b.state.valid && a.state.generations==b.state.generations &&
        a.arithmetic_lineage.history_identity==b.arithmetic_lineage.history_identity &&
        a.arithmetic_lineage.tainted==b.arithmetic_lineage.tainted &&
        a.arithmetic_lineage.intervals==b.arithmetic_lineage.intervals;
}

std::function<void(std::uint32_t, std::uint32_t)> paged_ple_draft_hint(const ExecutionRuntimeResources& resources,
    std::uint64_t position, std::uint32_t pending) {
    if (!ple_window_warm::enabled()) return {};
    const auto* backend = dynamic_cast<const FileMappedPleEmbeddingLookupBackend*>(resources.ple_embedding_lookup);
    if (!backend || !backend->paged_source() || !resources.ple_history_hash_contract ||
        !resources.session_state_layout || !resources.session_state_memory) return {};
    try {
        const auto contract = *resources.ple_history_hash_contract;
        if (!contract.ngram_size || contract.ngram_size > PleHistoryHashContract::maximum_ngram) return {};
        const auto count = static_cast<std::size_t>(contract.ngram_size - 1U);
        std::array<std::uint32_t, PleHistoryHashContract::maximum_ngram - 1U> previous{};
        if (position) {
            const auto state = resolve_session_state(*resources.session_state_layout, *resources.session_state_memory,
                SessionStateComponent::ngram_history);
            if (state.storage != SessionStateStorage::host || !state.address || state.bytes < count * sizeof(std::uint32_t))
                return {};
            std::memcpy(previous.data(), reinterpret_cast<const void*>(state.address), count * sizeof(std::uint32_t));
        } else std::fill_n(previous.begin(), count, contract.eos_token_id);
        auto source = backend->paged_source();
        const auto first = hash_ple_token(contract, pending, std::span(previous).first(count));
        source->warm(std::span(first.row_ids).first(first.row_count));
        return [source = std::move(source), contract, previous = first.next_context, count, next = 0U]
            (std::uint32_t step, std::uint32_t token) mutable noexcept {
            if (step != next) return;
            try {
                const auto hash = hash_ple_token(contract, token, std::span(previous).first(count));
                source->warm(std::span(hash.row_ids).first(hash.row_count));
                previous = hash.next_context;
                ++next;
            } catch (...) {} // speculative hints do not change the target path
        };
    } catch (...) { return {}; }
}
}
struct HipMtpGreedyRuntime::Impl {
    std::shared_ptr<HipMtpRuntime> mtp;
    QualifiedMtpDraftPlan plan;
    ActivatedMtpDraftPlan activation;
    std::shared_ptr<HipMtpTargetHidden> target;
    std::shared_ptr<HipMtpWindowVerifier> window;
    SerialSessionContext* session;
    ExecutionRuntimeResources resources;
    DirectLaunchDispatcher* dispatcher;
    std::shared_ptr<const void> owner;
    DraftProposalStateContext draft;
    std::unique_ptr<QualifiedMtpForwardRuntimeAdapter> adapter;
    std::unique_ptr<QualifiedMtpDraftBackend> backend;
    bool busy=false,failed=false,cycled=false;
    float min_probability=0.0F;
    spec::MtpConfidenceDepth confidence_depth;
    bool group_by_depth=false;
    // The drafts of the cycle in progress (between begin_cycle_draft and finish_cycle).
    std::vector<std::uint32_t> candidates;
    HipMtpDeviceSeed next_device_seed, previous_feedback;
    std::vector<float> probabilities,runner_ups;
    std::vector<TokenDraft> lookup_drafts;
    std::optional<spec::DualSam> suffix;
    double relative_row_cost=-1.;
    void extend_block(std::uint32_t limit,bool sampled) {
        if(!suffix || candidates.empty() || candidates.size()>=limit) return;
        std::vector<double> costs(limit+2U);
        for(std::size_t r=1;r<costs.size();++r) {
            const double drafts=static_cast<double>(r-1U);
            costs[r]=1.0+(relative_row_cost>=0.0?drafts*relative_row_cost:drafts/limit);
        }
        spec::SuffixTailPolicy policy{costs};
        policy.max_total_rows=limit+1U;
        for(double p:ngram_acceptance) {
            policy.survival*=p;
            policy.expected+=policy.survival;
        }
        const auto added=sampled?spec::append_suffix_tail(*suffix,lookup_drafts,policy)
                                :spec::append_suffix_tail(*suffix,candidates,policy);
        if(sampled) while(candidates.size()<lookup_drafts.size())
            candidates.push_back(lookup_drafts[candidates.size()].token);
        ngram_acceptance.insert(ngram_acceptance.end(),added,policy.prior);
    }

    // Choose the deterministic source before drawing any predictor token.
    // Switching sources after observing a draw would change its proposal law.
    bool draft_from_history(std::uint32_t pending,std::uint32_t room,TokenSampler* sampler) {
        if(!room || (sampler && sampler->coupled())) return false;
        std::vector<double> frame_acceptance,context_acceptance,lookup_acceptance;
        auto context_tokens=context && !context_observe
            ? context->begin_lookup_first(pending,room,context_acceptance)
            : std::vector<std::uint32_t>{};
        // A zero room advances the source's history without probing after a higher-priority hit.
        auto frame_tokens=frame?frame->begin_cycle(pending,{},0U,context_tokens.empty()?room:0U,frame_acceptance)
            :std::vector<std::uint32_t>{};
        auto lookup_tokens=ngram?ngram->begin_cycle(pending,{},0U,
            context_tokens.empty() && frame_tokens.empty()?room:0U,lookup_acceptance,true):std::vector<std::uint32_t>{};
        if(!context_tokens.empty()) {
            candidates=std::move(context_tokens);
            ngram_acceptance=std::move(context_acceptance);
        } else if(!frame_tokens.empty()) {
            candidates=std::move(frame_tokens);
            ngram_acceptance=std::move(frame_acceptance);
            frame->used(candidates.size());
            if(context) context->discard_selection();
        } else if(!lookup_tokens.empty()) {
            candidates=std::move(lookup_tokens);
            ngram_acceptance=std::move(lookup_acceptance);
            ngram->used(candidates.size());
        } else return false;
        if(sampler) for(std::size_t r=0;r<candidates.size();++r)
            lookup_drafts.push_back(sampler->draft_point(candidates[r],session->next_position+1U+r));
        return true;
    }
    std::optional<spec::GreedyArmSelector> selector;
    double extra_predictor_cost=0;
    // A draft chain between draft_begin and draft_end (begin_cycle_draft runs all phases in order).
    struct DraftState {
        std::optional<spec::GreedyArmSelector::Arm> arm;
        std::uint32_t depth=0,pending=0;bool cost_model=false,survival=false,full_chain=false,open=false,copy_first=false;
        bool history_first=false,cohort_lookup_hit=false,paged_first=false;
        bool block_first=false; // the block proposer supplied the candidates (set_block_proposer)
        std::size_t burst_predictor_rows=0; // predictor prefix still present after the solo cost cut and chain copy
        std::uint64_t position=0; // the session frontier at draft_begin (the pending id's position)
        // Candidate rows this cycle could hold whatever the drafted depth (window, budget, context and retained
        // rows): the room of a cohort cycle's context extension (extend_cohort_drafts).
        std::uint32_t room=0;
        std::uint64_t forward_start=0, predictor_steps=0;
        std::chrono::steady_clock::time_point start{};
    } ds;
    std::unique_ptr<MtpNgramDraft> ngram;
    std::unique_ptr<MtpFrameDraft> frame; // strict tool-call frames (batch runner default on; before the n-gram extension)
    std::unique_ptr<MtpContextDraft> context; // opt-in replacement of `ngram`, or beside it when context_observe
    std::unique_ptr<HipMtpHistoryCopy> history_copy;
    // Paged-history trigram lookup (shared owner, this request's slot) and the burst depth selector; both opt-in.
    std::shared_ptr<lookup::paged_engine::PagedLookupDraft> paged;
    std::optional<std::uint32_t> paged_slot;
    std::unique_ptr<spec::dflash::BurstDepthSelector> burst;
    std::optional<spec::MissBudgetController> miss_budget;
    std::uint32_t burst_position=0;double burst_draft_ms=-1.0; // the open cycle's anchor position / draft wall
    std::chrono::steady_clock::time_point burst_verify_start{}; // end of the open cycle's draft phase
    // Lanes of the cohort round that prefetched this slot's row (hip_mtp_paged_lookup_prefetch); 1: none.
    std::uint32_t paged_round_lanes=1U;
    ~Impl() {
        if(paged && paged_slot) try {paged->close(*paged_slot);} catch(...) {}
    }
    std::shared_ptr<spec::BlockProposer> block; // set_block_proposer: an external block source before the drafts
    spec::BlockProposal block_proposal;
    bool context_observe=false; // the context drafter only learns and proposes wide cycles
    bool context_first=false;
    bool cohort_lookup_first=false;
    double mtp_accepted_ema=-1.0; // accepted candidates per drafted (not copy-first) cycle, for copy-first
    // Wide copy verify: the open proposal's frontier and pre-proposal state (abandon_wide_cycle restores it), and
    // the cooldown after an abandoned cycle (no proposal while the committed frontier is at or before wide_resume).
    bool wide_open=false,wide_cycled=false;
    DraftProposalStateContext wide_draft;
    std::uint64_t wide_frontier=0,wide_resume=0;
    std::vector<double> ngram_acceptance;
    // Candidates from this index on came from a context source (n-gram/context drafter); SIZE_MAX: none.
    std::size_t external_first=SIZE_MAX;
    bool pack_reconcile=false; // STRIX_SERVE_CYCLE_PACK: this cycle's reconcile completion is packed by the cohort
    bool cohort_external=false; // a cohort extension set the verifier's external rows (cleared at finish_cycle)
    // STRIX_MTP_DRAFT_DEPTH_MAX=N (opt-in, drafts only) or set_draft_depth_max: predictor drafts per cycle at most.
    std::uint32_t depth_max=[]{const char* v=envcfg::lookup_unrecorded("STRIX_MTP_DRAFT_DEPTH_MAX");
        const auto n=v?std::atoi(v):0;return n>0?static_cast<std::uint32_t>(n):0U;}();
    const spec::MtpDepthPolicy depth_policy=spec::configured_mtp_depth_policy();
    [[nodiscard]] spec::MtpDepthPolicy cycle_depth_policy() const noexcept {
        return depth_policy.fixed() && mtp->draft_head() && !target->token_sampler()?depth_policy:spec::MtpDepthPolicy{};
    }
    Impl(std::shared_ptr<HipMtpRuntime> m,QualifiedMtpDraftPlan q,ActivatedMtpDraftPlan a,
         std::shared_ptr<HipMtpTargetHidden> t,SerialSessionContext& s,const ExecutionRuntimeResources& r,
         DirectLaunchDispatcher& d,std::shared_ptr<const void> o)
        :mtp(std::move(m)),plan(std::move(q)),activation(std::move(a)),target(std::move(t)),
         session(&s),resources(r),dispatcher(&d),owner(std::move(o)) {
        require(mtp && target && owner,"MTP greedy consumer requires retained actual owners");
        require_qualified_mtp_draft_plan(plan);
        const auto& p=mtp->resources();
        require_rotary_producer_identity(target->model().rotary_identity(),p.model().rotary_identity());
        require(plan.native_arithmetic_profile_identity==mtp->numerical_profile_identity() &&
            activation.native_arithmetic_profile_identity==mtp->numerical_profile_identity(),
            "MTP greedy qualification/activation does not bind actual native arithmetic profile");
        require(plan.base.plan_identity==p.plan().plan_identity &&
            plan.base.proposal_identity==p.binding().compatibility_identity,
            "MTP greedy qualified plan differs from actual native owner");
        draft=make_mtp_draft_proposal_state(p.binding(),s);
        adapter=std::make_unique<QualifiedMtpForwardRuntimeAdapter>(p.model(),activation,
            MtpForwardPhysicalResources{&p.manifest(),&p.runtime_binding()},*mtp,*mtp,*mtp);
        backend=std::make_unique<QualifiedMtpDraftBackend>(plan,p.binding(),p.state_memory(),*adapter);
    }
};
HipMtpGreedyRuntime::HipMtpGreedyRuntime(std::shared_ptr<HipMtpRuntime> m,
    QualifiedMtpDraftPlan q,ActivatedMtpDraftPlan a,std::shared_ptr<HipMtpTargetHidden> t,
    SerialSessionContext& s,const ExecutionRuntimeResources& r,DirectLaunchDispatcher& d,
    std::shared_ptr<const void> owner)
    :impl_(std::make_unique<Impl>(std::move(m),std::move(q),std::move(a),std::move(t),s,r,d,std::move(owner))){}
HipMtpGreedyRuntime::~HipMtpGreedyRuntime() {
    if(!impl_ || !impl_->mtp || !mtp_device_handoff()) return;
    try {impl_->mtp->settle_deferred();} catch(...) {}
    const auto n=impl_->mtp->deferred_completion_counts();
    std::fprintf(stderr,"mtp device handoff: deferred %llu carried %llu settled %llu\n",
        static_cast<unsigned long long>(n[0]),static_cast<unsigned long long>(n[1]),static_cast<unsigned long long>(n[2]));
}
bool HipMtpGreedyRuntime::failed() const noexcept {
    return impl_->failed || impl_->mtp->failed() || (impl_->window && impl_->window->failed());
}
const HipMtpRuntime& HipMtpGreedyRuntime::native_runtime() const noexcept {return *impl_->mtp;}
void HipMtpGreedyRuntime::defer_reconcile_for_cycle_pack(bool on) noexcept {impl_->pack_reconcile=on;}
bool HipMtpGreedyRuntime::draft_chain_open() const noexcept {return impl_->ds.open;}
void HipMtpGreedyRuntime::use_window_verifier(std::shared_ptr<HipMtpWindowVerifier> window) {
    auto& i=*impl_;require(!i.busy && !failed() && !i.cycled && window && window->target_owner()==i.target,
        "MTP window verifier must retain the same actual idle target before the first cycle");
    i.window=std::move(window);
    i.window->prepare_admission(*i.session);
}
void HipMtpGreedyRuntime::enable_ngram_draft(std::span<const std::uint32_t> prompt,MtpNgramDraftConfig config) {
    auto& i=*impl_;
    require(!i.busy && !i.cycled && i.window && (!i.target->token_sampler() || !i.target->token_sampler()->coupled()),
        "MTP n-gram draft extension needs the window verifier with greedy or rejection sampling and no cycle yet");
    i.ngram=std::make_unique<MtpNgramDraft>(config);
    i.ngram->reset(prompt);
}
void HipMtpGreedyRuntime::enable_context_draft(std::span<const std::uint32_t> prompt,MtpContextDraftConfig config,bool observe_only,
    bool lookup_first,bool cohort_lookup_first) {
    auto& i=*impl_;
    require(!i.busy && !i.cycled && i.window && (!i.target->token_sampler() || !i.target->token_sampler()->coupled()) &&
        (observe_only || !i.ngram) && (!lookup_first || !observe_only) &&
        !(lookup_first && cohort_lookup_first),
        "MTP context draft needs the window verifier with greedy or rejection sampling, no n-gram extension and no cycle yet");
    i.context=std::make_unique<MtpContextDraft>(config);i.context_observe=observe_only;i.context_first=lookup_first;
    i.cohort_lookup_first=cohort_lookup_first;
    i.context->reset(prompt);
}
void HipMtpGreedyRuntime::enable_frame_draft(std::span<const std::uint32_t> prompt,MtpFrameDraftConfig config) {
    auto& i=*impl_;
    require(!i.busy && !i.cycled && i.window && (!i.target->token_sampler() || !i.target->token_sampler()->coupled()),
        "MTP frame draft needs the window verifier with greedy or rejection sampling and no cycle yet");
    i.frame=std::make_unique<MtpFrameDraft>(config);
    i.frame->reset(prompt);
}
const MtpFrameDraftStats* HipMtpGreedyRuntime::frame_stats() const noexcept {
    return impl_->frame?&impl_->frame->stats():nullptr;
}
void HipMtpGreedyRuntime::set_block_proposer(std::shared_ptr<spec::BlockProposer> proposer,
    std::span<const std::uint32_t> prompt,bool exact) {
    auto& i=*impl_;
    require(!i.busy,"MTP block proposer binds to an idle owner");
    i.block=std::move(proposer);
    i.selector.reset();
    i.extra_predictor_cost=0;
    i.relative_row_cost=-1.;
    i.suffix.reset();
    if(i.block && envcfg::flag("STRIX_SPEC_SUFFIX_TAIL",false))
        i.suffix.emplace(prompt);
    if(i.block) {
        const auto mode=envcfg::choice("STRIX_ARM_SELECTOR",{"off","measured","deterministic","1"},0);
        using Pricing=spec::GreedyArmSelector::Pricing;
        if(mode) {
            const bool measured=mode==1 && !exact && !i.target->token_sampler();
            auto costs=spec::GreedyArmSelector::default_costs;
            if(const auto* path=envcfg::lookup_unrecorded("STRIX_ARM_COST_FILE"); !measured && path && *path) {
                std::ifstream input(path);
                for(auto& cost:costs)
                    require((input>>cost) && std::isfinite(cost) && cost>0,"expected positive MTP, block and plain costs");
                // Optional marginal price beyond the calibrated one-step MTP pass.
                // Keep legacy three-price files flat and seeded decisions independent of timers.
                if(!(input>>std::ws).eof()) {
                    require((input>>i.extra_predictor_cost) && std::isfinite(i.extra_predictor_cost) &&
                        i.extra_predictor_cost>=0,"expected nonnegative marginal predictor cost");
                    // Optional fifth field prices each additional verify row
                    // relative to the anchor plus draft pass, for both sources.
                    if(!(input>>std::ws).eof()) {
                        require((input>>i.relative_row_cost) && std::isfinite(i.relative_row_cost) &&
                            i.relative_row_cost>=0,"expected nonnegative relative verify row cost");
                        require((input>>std::ws).eof(),"unexpected trailing arm costs");
                    }
                }
            }
            i.selector.emplace(measured?Pricing::measured:Pricing::deterministic,costs);
        }
        i.block->set_relative_row_cost(i.relative_row_cost);
    }
}
bool HipMtpGreedyRuntime::block_proposed_cycle() const noexcept {return impl_->ds.block_first;}
bool HipMtpGreedyRuntime::enable_history_copy(std::span<const std::uint32_t> prompt) {
    auto& i=*impl_;
    require(!i.busy && !i.cycled && !i.history_copy,"MTP history copy must bind before the first cycle");
    if (!i.window || i.window->survival_controller() || hip_mtp_full_chain_diagnostic() ||
        i.target->token_sampler() || !i.mtp->draft_head()) return false;
    i.history_copy=std::make_unique<HipMtpHistoryCopy>(prompt);
    return true;
}
const lookup::HistoryCopyStats* HipMtpGreedyRuntime::history_copy_stats() const noexcept {
    return impl_->history_copy?&impl_->history_copy->stats():nullptr;
}
bool HipMtpGreedyRuntime::enable_paged_lookup(std::shared_ptr<lookup::paged_engine::PagedLookupDraft> owner,
    std::span<const std::uint32_t> prompt) {
    auto& i=*impl_;
    require(!i.busy && !i.cycled && !i.paged_slot,"MTP paged lookup must bind before the first cycle");
    if (!owner || !i.window || i.window->survival_controller() || hip_mtp_full_chain_diagnostic() ||
        i.target->token_sampler() || !i.mtp->draft_head()) return false;
    const auto slot=owner->open(prompt);
    if (!slot) return false;
    i.paged=std::move(owner);i.paged_slot=slot;
    return true;
}
lookup::paged_engine::PagedLookupDraft* HipMtpGreedyRuntime::paged_lookup() const noexcept {
    return impl_->paged_slot?impl_->paged.get():nullptr;
}
std::optional<std::uint32_t> HipMtpGreedyRuntime::paged_lookup_slot() const noexcept {return impl_->paged_slot;}
std::optional<lookup::paged_engine::Lane> HipMtpGreedyRuntime::paged_lookup_lane(const HipMtpTargetHiddenTicket& initial,
    std::uint32_t rows,std::uint32_t budget,std::span<const std::uint32_t> eos) const {
    const auto& i=*impl_;
    if(!i.paged || !i.paged_slot || !initial.valid() || !rows || !budget) return std::nullopt;
    const auto pending=initial.predicted_token();
    if(std::find(eos.begin(),eos.end(),pending)!=eos.end()) return std::nullopt;
    // An upper bound of the lane's draft room: propose() clips the row to the depth draft_begin resolves.
    return lookup::paged_engine::Lane{*i.paged_slot,pending,
        lookup::paged_engine::lane_room(rows,lookup::paged::kMaxHistory,budget),eos};
}
bool HipMtpGreedyRuntime::enable_burst_depth(const spec::dflash::BurstDepthPolicy& policy) {
    return enable_burst_depth(policy,false);
}
bool HipMtpGreedyRuntime::enable_burst_depth(const spec::dflash::BurstDepthPolicy& policy,bool survival_feedback) {
    auto& i=*impl_;
    require(!i.busy && !i.cycled && !i.burst,"MTP burst depth must bind before the first cycle");
    if (!i.window || i.window->survival_controller() || hip_mtp_full_chain_diagnostic() ||
        i.target->token_sampler() || !i.mtp->draft_head() || i.cycle_depth_policy().fixed()) return false;
    spec::dflash::BurstDepthRoute route;
    route.lanes=1U; // one selector per request: its own lane gear and its own solo cost table
    route.survival_feedback=survival_feedback;
    route.verify_widths.push_back(1U);
    for(const auto& owner:i.window->window_owners())
        if(owner && owner->logical_rows()>route.verify_widths.back() && owner->logical_rows()<=i.window->max_admitted_rows())
            route.verify_widths.push_back(owner->logical_rows());
    if(route.verify_widths.back()<2U) return false;
    i.burst=std::make_unique<spec::dflash::BurstDepthSelector>(policy,route);
    return true;
}
const spec::dflash::BurstDepthSelector* HipMtpGreedyRuntime::burst_depth() const noexcept {return impl_->burst.get();}
void HipMtpGreedyRuntime::enable_miss_budget(bool enabled) noexcept {
    if(enabled) {
        if(!impl_->miss_budget) impl_->miss_budget.emplace();
    } else {
        impl_->miss_budget.reset();
    }
}
void HipMtpGreedyRuntime::observe_miss_budget(spec::MissSample sample,unsigned rows,unsigned accepted,double plain_ms) noexcept {
    if(impl_->miss_budget) impl_->miss_budget->observe(sample,rows,accepted,plain_ms);
}
const spec::MissBudgetController* HipMtpGreedyRuntime::miss_budget() const noexcept {
    return impl_->miss_budget?&*impl_->miss_budget:nullptr;
}
void HipMtpGreedyRuntime::note_paged_lookup_round(std::uint32_t lanes) noexcept {
    impl_->paged_round_lanes=std::max(lanes,1U);
}
void hip_mtp_paged_lookup_prefetch(std::span<const HipMtpGreedyCohortMember> members,std::span<const std::uint32_t> rows) {
    lookup::paged_engine::PagedLookupDraft* owner=nullptr;
    std::vector<lookup::paged_engine::Lane> lanes;
    std::vector<HipMtpGreedyRuntime*> bound;
    for(std::size_t k=0;k<members.size();++k) {
        const auto& c=members[k];
        if(!c.runtime || !c.initial) continue;
        auto* const theirs=c.runtime->paged_lookup();
        if(!theirs || (owner && theirs!=owner)) continue;
        const auto lane=c.runtime->paged_lookup_lane(*c.initial,rows.size()==1U?rows[0]:rows[k],c.budget,c.eos);
        if(!lane) continue;
        owner=theirs;lanes.push_back(*lane);bound.push_back(c.runtime);
    }
    if(lanes.size()<2U) return;
    owner->prefetch(lanes);
    // The lanes read their row at the copy cap of this round's width, with or without a live device.
    for(auto* const runtime:bound) runtime->note_paged_lookup_round(static_cast<std::uint32_t>(lanes.size()));
}
const MtpContextDraftStats* HipMtpGreedyRuntime::context_stats() const noexcept {
    return impl_->context?&impl_->context->stats():nullptr;
}
const MtpNgramDraftStats* HipMtpGreedyRuntime::ngram_stats() const noexcept {
    return impl_->ngram?&impl_->ngram->stats():nullptr;
}
void HipMtpGreedyRuntime::set_draft_min_probability(float p) {
    auto& i=*impl_;require(!i.busy && !i.cycled && p>=0.0F && p<=1.0F,"MTP draft minimum probability is set once in [0, 1] before cycles");
    i.min_probability=p;
}
void HipMtpGreedyRuntime::set_draft_confidence_depth(spec::MtpConfidenceDepth policy) {
    auto& i=*impl_;require(!i.busy && !i.cycled,"MTP draft depth policy must be set before cycles");
    i.confidence_depth=policy;
}
void HipMtpGreedyRuntime::set_depth_grouping(bool enabled) noexcept {impl_->group_by_depth=enabled;}
bool HipMtpGreedyRuntime::depth_grouping() const noexcept {return impl_->group_by_depth;}

void HipMtpGreedyRuntime::set_draft_depth_max(std::uint32_t n) {
    auto& i=*impl_;require(!i.busy,"MTP draft depth cap is set between cycles");
    i.depth_max=n;
}
std::uint32_t HipMtpGreedyRuntime::draft_depth_max() const noexcept {
    const auto& i=*impl_;
    const auto policy=i.cycle_depth_policy();
    return i.depth_max?policy.cap(i.depth_max):policy.fixed_depth;
}
void HipMtpGreedyRuntime::prime_prompt(std::span<const HipMtpReplayRow> rows) {
    auto& i=*impl_;require(!i.busy && !failed(),"MTP greedy consumer is busy or failed");
    i.busy=true;
    try {i.mtp->prime_committed_rows(i.plan,i.activation,rows);i.busy=false;}
    catch(...){i.mtp->cancel();i.failed=true;i.busy=false;poison_draft_proposal_state(i.draft);throw;}
}
HipMtpTargetHiddenTicket HipMtpGreedyRuntime::prefill_prompt(std::span<const std::uint32_t> tokens) {
    auto& i=*impl_;
    require(!i.busy && !failed() && !i.cycled && !tokens.empty() &&
        i.session->next_position==0 && i.mtp->next_source_position()==0 &&
        i.resources.session_state_layout && i.target->retained_rows()>=3,
        "MTP prompt ingestion requires fresh actual target/predictor owners");
    const auto capacity=std::min(i.resources.session_state_layout->context_tokens,
        i.mtp->resources().model().effective_max_positions());
    require(tokens.size()<=capacity && tokens.size()<=i.mtp->resources().context_capacity(),
        "MTP prompt exceeds retained target/predictor capacity");
    for(auto token:tokens) require(token<i.mtp->resources().model().vocab_size,
        "MTP prompt token is outside target vocabulary");
    i.busy=true;
    try {
        HipMtpTargetHiddenTicket previous;
        for(auto token:tokens) {
            auto current=i.target->execute_serial(*i.session,i.resources,*i.dispatcher,token);
            if(previous.valid()) {
                const HipMtpReplayRow row{previous,token};
                i.mtp->prime_committed_rows(i.plan,i.activation,std::span<const HipMtpReplayRow>(&row,1));
            }
            previous=std::move(current);
        }
        i.draft=make_mtp_draft_proposal_state(i.mtp->resources().binding(),*i.session);
        i.busy=false;return previous;
    } catch(...) {i.mtp->cancel();i.failed=true;i.busy=false;poison_draft_proposal_state(i.draft);throw;}
}
std::uint32_t HipMtpGreedyRuntime::begin_cycle_draft(const HipMtpTargetHiddenTicket& initial,
    std::uint32_t max_candidates,std::uint32_t budget,std::span<const std::uint32_t> eos,bool cost_model,
    bool allow_history_copy,bool multi_lane) {
    ServeDraftScope serve_draft;
    const auto depth=draft_begin(initial,max_candidates,budget,eos,cost_model,allow_history_copy,multi_lane);
    spec::run_resident_draft_chain(*this);
    return depth;
}
std::uint32_t HipMtpGreedyRuntime::draft_begin(const HipMtpTargetHiddenTicket& initial,
    std::uint32_t max_candidates,std::uint32_t budget,std::span<const std::uint32_t> eos,bool cost_model,
    bool allow_history_copy,bool multi_lane) {
    auto& i=*impl_;require(!i.busy && !failed() && budget,"MTP greedy cycle requires idle healthy owner and nonzero budget");
    require(initial.valid() && session_matches(initial.committed_session(),*i.session),
        "MTP greedy cycle requires exact current committed target ticket");
    initial.admit_rotary_reader(i.target->model().rotary_identity());
    require(initial.target_content_identity()==i.mtp->resources().shared_target().target_model_content_identity,
        "MTP greedy cycle target content differs from bound target");
    require(i.resources.session_state_layout && i.target->retained_rows()>=3,
        "MTP greedy cycle requires bounded target context and at least three retained target rows");
    const auto capacity=std::min(i.resources.session_state_layout->context_tokens,
        i.mtp->resources().model().effective_max_positions());
    require(i.session->next_position<capacity &&
        initial.source_position()<i.mtp->resources().context_capacity(),
        "MTP greedy cycle has no remaining target/predictor capacity");
    const auto remaining=std::min(capacity-i.session->next_position,
        i.mtp->resources().context_capacity()-initial.source_position());
    auto limit=std::min(max_candidates,i.mtp->resources().budget().maximum_candidate_depth);
    if(i.window)limit=std::min(limit,i.window->max_admitted_rows()-1U);
    const auto room=static_cast<std::uint32_t>(std::min<std::uint64_t>(std::min(std::min(
        i.mtp->resources().budget().maximum_candidate_depth,i.window?i.window->max_admitted_rows()-1U:max_candidates),budget-1),
        std::min<std::uint64_t>(remaining-1,i.target->retained_rows()-3)));
    // At most depth_max predictor drafts per cycle (the "MTP depth N" policy); the window controller still sizes
    // the window and context rows may still fill it.
    if(i.depth_max)limit=std::min(limit,i.depth_max);
    const auto depth_policy=i.cycle_depth_policy();
    limit=depth_policy.cap(limit);
    // Burst depth (opt-in): the lane's gear bounds the predictor drafts of this cycle; an ending cycle drafts nothing.
    if(i.burst && std::find(eos.begin(),eos.end(),initial.predicted_token())==eos.end())
        limit=i.burst->draft_limit(0U,limit);
    // Miss budget (opt-in): cache-miss telemetry bounds speculative drafts; disabled by default.
    if(i.miss_budget) limit=i.miss_budget->draft_limit(limit);
    const auto sampler=i.target->token_sampler();
    const auto confidence_depth=sampler?spec::MtpConfidenceDepth{}:i.confidence_depth;
    const auto depth=confidence_depth.limit(static_cast<std::uint32_t>(std::min<std::uint64_t>(
        std::min(limit,budget-1),std::min<std::uint64_t>(remaining-1,i.target->retained_rows()-3))));
    i.candidates.clear();i.probabilities.clear();i.lookup_drafts.clear();i.external_first=SIZE_MAX;
    i.ngram_acceptance.clear();
    const auto pending=initial.predicted_token();
    if(std::find(eos.begin(),eos.end(),pending)!=eos.end()) {
        try {
            i.mtp->settle_deferred();
            std::exchange(i.next_device_seed,{}).collect_feedback();
            return depth;
        } catch(...) {fail_cycle();throw;}
    }
    i.busy=true;
    try {
        require(!depth_policy.fixed() || !draft_batch_verify(),
            "fixed MTP depth excludes the draft batch readback diagnostic");
        host_phase_mark("0 cycle start",true);
        validate_draft_proposal_state(i.draft,*i.session);
        i.cycled=true;
        auto seed=std::exchange(i.next_device_seed,{});
        if(seed.feedback) i.previous_feedback=seed;
        if(seed.position!=i.session->next_position || seed.token!=pending) seed={};
        i.mtp->begin_cycle(pending,initial,std::move(seed));
        i.mtp->bind_draft_token_hint(paged_ple_draft_hint(i.resources, i.session->next_position, pending));
        begin_draft_proposal(i.draft,*i.session);
        host_phase_mark("1 begin cycle");
        // Persisted window costs: resolved before the first draft decision of the cycle (sampled sessions stay cold).
        if(i.window) i.window->prepare_cycle(*i.session);
        // STRIX_MTP_DRAFT_WORTH=0: draft until min_probability only, without asking the window cost model.
        static const bool worth=strix::envcfg::flag("STRIX_MTP_DRAFT_WORTH", true);
        // The survival controller owns the chain cut (no min-p stop) and sees runner-up probabilities.
        // Fixed policy and the full-chain diagnostic run every admitted predictor step.
        const bool full_chain=depth_policy.fixed() || hip_mtp_full_chain_diagnostic();
        const bool survival=cost_model && i.window && i.window->survival_controller() && !full_chain;
        // Without a min-p cut (and without the survival controller) the chain runs sync-free: no keep test.
        const std::function<bool(std::span<const float>)> keep=((worth && i.min_probability>0.0F) || survival) && cost_model && i.window && !full_chain?
            std::function<bool(std::span<const float>)>([&i,depth](std::span<const float> p){
                return i.window->worth_drafting(p,i.mtp->draft_runner_up_probabilities(),depth);}):
            std::function<bool(std::span<const float>)>{};
        require(!sampler || !depth || i.mtp->draft_head(),"MTP speculative sampling requires the draft chain");
        i.ds=Impl::DraftState{};
        i.ds.depth=depth;i.ds.room=room;i.ds.pending=pending;i.ds.cost_model=cost_model;i.ds.survival=survival;i.ds.full_chain=full_chain;
        i.ds.forward_start=i.mtp->execution_stats().full_forward_rows;
        i.ds.start=std::chrono::steady_clock::now();
        i.ds.position=i.session->next_position;
        // An external block proposal (set_block_proposer) takes the cycle as a gated context span does: no predictor
        // forward, external rows sized by the proposer's acceptance, the target verifies every row. Empty: the
        // cycle drafts as without the proposer.
        if(i.suffix) i.suffix->append(pending);
        const bool compete=i.selector && i.mtp->draft_head() && !multi_lane && (cost_model || sampler);
        const bool can_block=i.block && !full_chain && i.window && depth &&
            (!sampler || (!multi_lane && !sampler->coupled() && sampler->policy().temperature>0)) &&
            i.block->sampling(sampler?sampler->policy().temperature:0.0,
                sampler?speculation_rng_detail::identity_key(sampler->rng_identity()):0U,compete);
        if(can_block && compete)
            i.ds.arm=i.selector->begin();
        if(can_block && (!i.ds.arm || i.ds.arm==spec::GreedyArmSelector::block)) {
            i.block_proposal.clear();
            i.block->propose(pending,i.ds.position,depth,i.block_proposal);
            const auto& b=i.block_proposal;
            require(b.acceptance.size()==b.tokens.size(),"block proposal acceptance does not match its ids");
            if(!b.tokens.empty()) {
                const auto n=std::min<std::size_t>(b.tokens.size(),depth);
                for(std::size_t r=0;r<n;++r)
                    require(b.tokens[r]<i.mtp->resources().model().vocab_size,"block proposal id is outside the vocabulary");
                i.candidates.assign(b.tokens.begin(),b.tokens.begin()+static_cast<std::ptrdiff_t>(n));
                i.ngram_acceptance.assign(b.acceptance.begin(),b.acceptance.begin()+static_cast<std::ptrdiff_t>(n));
                // The common copy path below publishes these probabilities once.
                for(auto& p:i.ngram_acceptance) p=std::clamp(p,0.0,1.0);
                if(sampler) {
                    require(b.q.size()==b.tokens.size(),"missing block proposal laws");
                    for(std::size_t r=0;r<n;++r)
                        i.lookup_drafts.push_back(i.mtp->block_draft(i.ds.position+1U+r,b.tokens[r],b.q[r]));
                }
                const auto suffix_limit=(i.window && i.window->supports_chained_verify())
                    ? spec::compute_suffix_tail_draft_limit(depth,spec::spec_suffix_max_rows(),budget,remaining)
                    : depth;
                i.extend_block(suffix_limit,static_cast<bool>(sampler));
                // Block and suffix proposals bypass TokenSampler::draft().
                if(sampler) for(std::size_t r=0;r<i.lookup_drafts.size();++r) sampler->count_draft();
                i.ds.block_first=i.ds.history_first=i.ds.copy_first=true;
            }
        }
        if(i.ds.arm==spec::GreedyArmSelector::plain) {
            // Like an external span with no candidates: retain the anchor
            // checkpoint for teacher KV replay, suppress every copy extension.
            i.ds.history_first=i.ds.copy_first=true;
            i.ds.depth=i.ds.room=0U;
            i.ds.open=i.mtp->propose_chain_begin(i.plan,i.activation,*i.session,i.draft,0U,i.min_probability,{});
            return 0U;
        }
        if(i.ds.block_first) {
            // The block proposer's ids (above).
        } else if(i.cohort_lookup_first && multi_lane && depth && !sampler && !full_chain && i.mtp->draft_head()) {
            i.candidates=i.context->begin_cohort_lookup_first(pending,depth,i.ngram_acceptance,cohort_context_gate());
            i.ds.cohort_lookup_hit=i.ds.copy_first=!i.candidates.empty();
        } else if((sampler || i.context_first || survival) && !full_chain && i.mtp->draft_head()) {
            const bool found=i.draft_from_history(pending,depth,sampler.get());
            i.ds.copy_first=found && i.candidates.size()==depth;
        } else if(!sampler && i.context && !i.context_observe && cost_model && !survival && !full_chain && i.window && i.mtp->draft_head()) {
            i.candidates=i.context->begin_copy_cycle(pending,depth,i.ngram_acceptance,i.min_probability,i.mtp_accepted_ema);
            i.ds.copy_first=!i.candidates.empty();
        }
        // Chain copy: an established copy continues without a predictor forward.
        if(!i.ds.block_first && !sampler && i.context && i.context_observe && i.context->chain_enabled() && cost_model && !survival &&
           !full_chain && i.window && i.mtp->draft_head()) {
            i.candidates=i.context->chain_first(pending,depth,i.ngram_acceptance);
            i.ds.copy_first=!i.candidates.empty();
        }
        const auto paged_lanes=std::exchange(i.paged_round_lanes,1U);
        if (i.paged_slot && allow_history_copy && !i.ds.cohort_lookup_hit && !i.ds.block_first) {
            // The copy may fill the rows this cycle can verify (the caller's row cap, the window, the budget and
            // the context): the predictor's own depth caps do not bound a copy.
            const auto copy=i.paged->propose(*i.paged_slot,pending,std::min(room,max_candidates),eos,
                i.ds.copy_first || (i.frame && i.frame->may_preempt_history_copy(pending)),paged_lanes);
            if (copy.count) {
                i.candidates.assign(copy.tokens,copy.tokens+copy.count);
                i.ngram_acceptance.assign(copy.count,1.0); // a scheduling hint only: the target verifies every row
                i.ds.paged_first=i.ds.history_first=i.ds.copy_first=true;
            }
        }
        if (i.history_copy && allow_history_copy && !i.ds.cohort_lookup_hit && !i.ds.block_first) {
            const auto copy=i.history_copy->propose(pending,depth,eos,
                i.ds.copy_first || (i.frame && i.frame->may_preempt_history_copy(pending)));
            if (copy.count) {
                i.candidates.assign(copy.tokens,copy.tokens+copy.count);
                i.ngram_acceptance.assign(copy.count,1.0); // consensus is a scheduling hint only
                i.ds.history_first=i.ds.copy_first=true;
            }
        }
        if(i.ds.copy_first) {
            // Retain the native cycle/checkpoint and normal teacher reconciliation,
            // but perform no predictor forward for an already gated context span (depth 0 opens no chain).
            i.ds.open=i.mtp->propose_chain_begin(i.plan,i.activation,*i.session,i.draft,0U,i.min_probability,{});
            for(const auto p:i.ngram_acceptance)i.probabilities.push_back(static_cast<float>(p));
        } else if(i.mtp->draft_head()) {
            const bool confidence=confidence_depth.enabled() && !full_chain;
            const auto schedule=keep && !sampler && !confidence && i.candidates.empty()
                ? i.window->draft_schedule(depth) : spec::MtpDraftSchedule{};
            i.ds.open=i.mtp->propose_chain_begin(i.plan,i.activation,*i.session,i.draft,depth,
                full_chain || survival || confidence?0.0F:i.min_probability,
                confidence || !i.candidates.empty() || (sampler && i.block)?decltype(keep){}:keep,
                i.candidates,confidence?confidence_depth:spec::MtpConfidenceDepth{},depth_policy,schedule);
        } else i.candidates=i.backend->propose_candidates(*i.session,i.draft,depth);
    } catch(...) {fail_cycle();throw;}
    return depth;
}
bool HipMtpGreedyRuntime::draft_launch_step() {
    auto& i=*impl_;
    if(!i.busy || !i.ds.open) return false;
    try {return i.mtp->propose_chain_launch_step();} catch(...) {fail_cycle();throw;}
}
HipMtpRuntime* HipMtpGreedyRuntime::draft_batch_runtime() noexcept {
    auto& i=*impl_;
    return i.busy && !i.failed && i.ds.open && i.mtp->draft_batch_open()?i.mtp.get():nullptr;
}
MtpDraftBatchDecline HipMtpGreedyRuntime::draft_batch_decline() const noexcept {
    const auto& i=*impl_;
    return i.busy && !i.failed && i.ds.open?i.mtp->draft_batch_decline():MtpDraftBatchDecline::inactive;
}
bool HipMtpGreedyRuntime::draft_after_step() {
    auto& i=*impl_;
    if(!i.busy || !i.ds.open) return false;
    try {return i.mtp->propose_chain_after_step();} catch(...) {fail_cycle();throw;}
}
void HipMtpGreedyRuntime::draft_end() {
    auto& i=*impl_;require(i.busy && !i.failed,"MTP draft end requires a begun draft");
    const auto depth=i.ds.depth;const auto pending=i.ds.pending;const bool cost_model=i.ds.cost_model;
    const bool survival=i.ds.survival,full_chain=i.ds.full_chain;
    try {
        if(i.ds.open) {i.candidates=i.mtp->propose_chain_finish();i.ds.open=false;}
        else if(i.mtp->draft_head() && !i.ds.copy_first) i.candidates.clear();
        if(i.ds.arm)
            i.ds.predictor_steps=i.mtp->execution_stats().full_forward_rows-i.ds.forward_start;
        if(i.window && i.window->prices_draft_steps()) {
            const auto steps=i.mtp->execution_stats().full_forward_rows-i.ds.forward_start;
            i.window->note_draft(static_cast<std::uint32_t>(steps),
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-i.ds.start).count());
        } else if(survival || (i.window && i.window->depth_controller())) {
            const auto steps=i.context_first || i.confidence_depth.enabled()
                ? i.mtp->execution_stats().full_forward_rows-i.ds.forward_start
                : i.ds.copy_first?0U:i.candidates.size();
            i.window->note_draft(static_cast<std::uint32_t>(steps),
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-i.ds.start).count());
        }
        i.runner_ups.clear();
        if(i.mtp->draft_head() && !i.ds.copy_first){
            const auto p=i.mtp->draft_probabilities();i.probabilities.assign(p.begin(),p.end());
            const auto q=i.mtp->draft_runner_up_probabilities();i.runner_ups.assign(q.begin(),q.end());
        }
        if(i.burst) {
            i.burst_position=static_cast<std::uint32_t>(std::min<std::uint64_t>(i.session->next_position,0xffffffffU));
            // The drafter pass is priced only when the predictor ran (a copy-first cycle has no forward).
            i.burst_draft_ms=i.mtp->draft_head() && !i.ds.copy_first && !i.candidates.empty()
                ? std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-i.ds.start).count() : -1.0;
            // Logistic-survival Dinkelbach cut of a solo cost-model cycle: the leading predictor drafts worth their
            // verify rows. A cohort round keeps its batch window controller's cut.
            if(cost_model && !survival && !full_chain && !i.ds.copy_first && i.mtp->draft_head() &&
               !i.candidates.empty() && i.probabilities.size()==i.candidates.size()) {
                const std::size_t kept=i.burst->verify_drafts(0U,i.probabilities,
                    i.runner_ups.size()==i.probabilities.size()?std::span<const float>(i.runner_ups):std::span<const float>{},
                    i.burst_position);
                i.ds.burst_predictor_rows=kept;
                if(kept<i.candidates.size()) {
                    i.candidates.resize(kept);i.probabilities.resize(kept);
                    if(i.runner_ups.size()>kept) i.runner_ups.resize(kept);
                }
            }
            i.burst_verify_start=std::chrono::steady_clock::now();
        }
        if (i.ds.history_first) {
            // Initialise the incumbent sources' pending token without learning from a copy proposal.
            std::vector<double> unused;
            if (i.frame) (void)i.frame->begin_cycle(pending,{},0,0,unused);
            if (i.ngram) (void)i.ngram->begin_cycle(pending,{},0,0,unused);
            if (i.context) (void)i.context->begin_cycle_view(pending,{},0,0,unused);
            // A block proposer's cycle is one block pass: the window controller may size it adaptively.
            if(!i.candidates.empty()) {
                i.window->set_external_rows(0U,i.ngram_acceptance,i.ds.block_first);
                i.external_first=0U;
                i.cohort_external=true;
            }
            host_phase_mark("2 draft chain");
            finish_draft_proposal(i.draft);
            host_phase_mark("3 finish proposal");
            return;
        }
        if(i.ds.cohort_lookup_hit) {
            std::vector<double> unused;
            if(i.frame) (void)i.frame->begin_cycle(pending,{},0,0,unused);
            if(i.ngram) (void)i.ngram->begin_cycle(pending,{},0,0,unused);
            if(serve::cycle_receipt_enabled())
                std::fprintf(stderr,"mtp-cohort-lookup/v1 rows=%zu predictor_rows=0\n",i.candidates.size());
        }
        if(i.target->token_sampler() || i.context_first || i.ds.cohort_lookup_hit || survival) {
            if(!i.lookup_drafts.empty() && !i.ds.copy_first) {
                const auto neural=i.mtp->sampled_drafts();
                i.lookup_drafts.insert(i.lookup_drafts.end(),neural.begin(),neural.end());
            }
            if(!i.ngram_acceptance.empty()) {
                for(std::size_t row=0;row<i.ngram_acceptance.size();++row)
                    i.probabilities[row]=static_cast<float>(i.ngram_acceptance[row]);
                i.window->set_external_rows(0U,i.ngram_acceptance);
                i.cohort_external=true;
                i.external_first=0U;
            }
            host_phase_mark("2 draft chain");
            finish_draft_proposal(i.draft);
            host_phase_mark("3 finish proposal");
            return;
        }
        // Chain copy-first cycles keep the observing shadow (t36: without it the wide cells learn less, wide cycles
        // 18 -> 9 on rewrite-py-es); STRIX_MTP_CHAIN_SHADOW=0 drops it (diagnostic).
        static const bool chain_shadow=strix::envcfg::flag("STRIX_MTP_CHAIN_SHADOW", true);
        if(i.context && i.context_observe && (!i.ds.copy_first || chain_shadow) && cost_model && !survival && !full_chain && i.window &&
           i.probabilities.size()==i.candidates.size()) {
            // Observe only: the context drafter builds its shadows over the MTP drafts (learning at finish_cycle);
            // nothing it proposes is delivered, so the extension below sees the cycle unchanged. A chain copy-first
            // cycle has no drafts to observe (its shadow would learn from rows past the copy and inflate the cells
            // that gate wide cycles: json-transform t34, wide abandons 6 -> 15).
            std::size_t confident=0;
            double kept_expected=0.0,run=1.0;
            while(confident<i.candidates.size() && i.probabilities[confident]>=i.min_probability) {
                run*=i.probabilities[confident];kept_expected+=run;++confident;
            }
            std::vector<double> unused;
            (void)i.context->begin_cycle(pending,i.candidates,confident,depth,unused,i.min_probability,kept_expected);
            i.context->discard_selection();
        }
        // Strict tool-call frames take precedence over the n-gram extension in a cycle they propose for;
        // both are computed on the predictor's drafts so that each one's shadow learns as usual.
        std::vector<std::uint32_t> frame_extension;std::vector<double> frame_acceptance;std::size_t frame_confident=0;
        if(i.frame && cost_model && !survival && !full_chain && i.window && i.probabilities.size()==i.candidates.size() &&
           !i.ds.copy_first) {
            while(frame_confident<i.candidates.size() && i.probabilities[frame_confident]>=i.min_probability) ++frame_confident;
            frame_extension=i.frame->begin_cycle(pending,i.candidates,frame_confident,i.ds.room,frame_acceptance);
            // Only a proposal that goes beyond the drafts it would replace.
            if(frame_confident+frame_extension.size()<=i.candidates.size() && std::equal(frame_extension.begin(),frame_extension.end(),
               i.candidates.begin()+static_cast<std::ptrdiff_t>(frame_confident))) frame_extension.clear();
        }
        const bool framed=!frame_extension.empty();
        bool chained=false;
        if(!framed && i.context && i.context_observe && i.context->chain_enabled() && !i.ds.copy_first && cost_model && !survival && !full_chain &&
           i.window && i.probabilities.size()==i.candidates.size()) {
            // Chain copy after the confident drafts (it replaces the extension's rows for this cycle); a strict
            // tool-call frame takes precedence in a cycle it proposes for.
            std::size_t confident=0;
            while(confident<i.candidates.size() && i.probabilities[confident]>=i.min_probability) ++confident;
            if(confident<depth) {
                auto copy=i.context->chain_extend(pending,std::span<const std::uint32_t>(i.candidates).first(confident),depth-confident,
                    i.ngram_acceptance);
                if(!copy.empty()) {
                    chained=true;
                    // This solo extension installs its rows directly on the verifier, outside the cohort seam.
                    i.ds.burst_predictor_rows=std::min(i.ds.burst_predictor_rows,confident);
                    i.candidates.resize(confident);i.probabilities.resize(confident);
                    if(i.runner_ups.size()>confident) i.runner_ups.resize(confident);
                    for(std::size_t r=0;r<copy.size();++r) {
                        i.candidates.push_back(copy[r]);
                        i.probabilities.push_back(static_cast<float>(i.ngram_acceptance[r]));
                        if(!i.runner_ups.empty()) i.runner_ups.push_back(0.0F);
                    }
                    i.window->set_external_rows(confident,i.ngram_acceptance);
                }
            }
        }
        if(!chained && i.ngram && cost_model && !survival && !full_chain && i.window && i.probabilities.size()==i.candidates.size()) {
            // Keep the drafts up to the first one below the minimum probability; a context n-gram may
            // continue them up to the draft depth. The target verifies every row either way.
            std::size_t confident=0;
            while(confident<i.candidates.size() && i.probabilities[confident]>=i.min_probability) ++confident;
            auto extension=i.ngram->begin_cycle(pending,i.candidates,confident,depth,i.ngram_acceptance);
            if(framed) extension.clear(); // its shadow still learns
            if(!extension.empty()) {
                i.candidates.resize(confident);i.probabilities.resize(confident);
                if(i.runner_ups.size()>confident) i.runner_ups.resize(confident);
                for(std::size_t r=0;r<extension.size();++r) {
                    i.candidates.push_back(extension[r]);
                    i.probabilities.push_back(static_cast<float>(i.ngram_acceptance[r]));
                    if(!i.runner_ups.empty()) i.runner_ups.push_back(0.0F);
                }
                i.window->set_external_rows(confident,i.ngram_acceptance);
                i.ngram->used(extension.size());i.external_first=confident;
            }
        }
        if(framed) {
            const auto confident=frame_confident;
            i.candidates.resize(confident);i.probabilities.resize(confident);
            if(i.runner_ups.size()>confident) i.runner_ups.resize(confident);
            for(std::size_t r=0;r<frame_extension.size();++r) {
                i.candidates.push_back(frame_extension[r]);
                i.probabilities.push_back(static_cast<float>(frame_acceptance[r]));
                if(!i.runner_ups.empty()) i.runner_ups.push_back(0.0F);
            }
            i.ngram_acceptance=frame_acceptance;
            i.window->set_external_rows(confident,i.ngram_acceptance);
            i.frame->used(frame_extension.size());i.external_first=confident;
        }
        if(i.ds.copy_first){i.window->set_external_rows(0U,i.ngram_acceptance);i.external_first=0U;}
        if(i.context && !i.context_observe && cost_model && !survival && !full_chain && !i.ds.copy_first && i.window && !framed &&
           i.probabilities.size()==i.candidates.size()) {
            // Context proposals may follow any confident prefix (also none) and may replace a confident
            // chain with a longer context span; kept_drafts() is the MTP prefix they continue.
            std::size_t confident=0;
            double kept_expected=0.0,run=1.0;
            while(confident<i.candidates.size() && i.probabilities[confident]>=i.min_probability) {
                run*=i.probabilities[confident];kept_expected+=run;++confident;
            }
            auto extension=i.context->begin_cycle(pending,i.candidates,confident,depth,i.ngram_acceptance,i.min_probability,kept_expected);
            if(!extension.empty()) {
                confident=i.context->kept_drafts();
                i.candidates.resize(confident);i.probabilities.resize(confident);
                if(i.runner_ups.size()>confident) i.runner_ups.resize(confident);
                for(std::size_t r=0;r<extension.size();++r) {
                    i.candidates.push_back(extension[r]);
                    i.probabilities.push_back(static_cast<float>(i.ngram_acceptance[r]));
                    if(!i.runner_ups.empty()) i.runner_ups.push_back(0.0F);
                }
                i.window->set_external_rows(confident,i.ngram_acceptance);i.external_first=confident;
            }
        }
        host_phase_mark("2 draft chain");
        if(full_chain && hip_mtp_full_chain_diagnostic() && envcfg::lookup_unrecorded("STRIX_CYCLE_LOG"))
            std::fprintf(stderr,"draft_cost at=%llu depth=%zu ms=%.6f\n",
                static_cast<unsigned long long>(i.session->next_position-1U),i.candidates.size(),
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-i.ds.start).count());
        finish_draft_proposal(i.draft);
        host_phase_mark("3 finish proposal");
    } catch(...) {fail_cycle();throw;}
}
std::span<const std::uint32_t> HipMtpGreedyRuntime::drafted_candidates() const noexcept {return impl_->candidates;}
std::span<const TokenDraft> HipMtpGreedyRuntime::drafted_distributions() const noexcept {
    const auto& i=*impl_;
    if(!i.lookup_drafts.empty()) return i.lookup_drafts;
    return i.target->token_sampler()?i.mtp->sampled_drafts():std::span<const TokenDraft>{};
}
std::span<const float> HipMtpGreedyRuntime::drafted_probabilities() const noexcept {return impl_->probabilities;}
std::size_t HipMtpGreedyRuntime::drafted_external_first() const noexcept {return impl_->external_first;}
std::size_t HipMtpGreedyRuntime::drafted_external_count() const noexcept {
    return impl_->context_first || impl_->ds.cohort_lookup_hit || impl_->ds.survival || !impl_->lookup_drafts.empty()
        ?impl_->ngram_acceptance.size():SIZE_MAX;
}
std::size_t HipMtpGreedyRuntime::extend_cohort_drafts(std::uint32_t rows,double gate) {
    auto& i=*impl_;
    require(i.busy && !i.failed && !i.ds.open,"MTP cohort extension requires an ended draft chain");
    if((!i.ngram && !i.context && !i.frame) || !i.window || i.ds.copy_first || i.ds.survival || i.ds.full_chain || i.context_observe || i.context_first ||
       !i.mtp->draft_head() || i.target->token_sampler() || i.probabilities.size()!=i.candidates.size() ||
       i.external_first!=SIZE_MAX || rows<2U) return 0U;
    const std::size_t room=std::min<std::size_t>(rows-1U,i.ds.room);
    std::size_t confident=0;double kept_expected=0.0,run=1.0;
    while(confident<i.candidates.size() && i.probabilities[confident]>=i.min_probability) {
        run*=i.probabilities[confident];kept_expected+=run;++confident;
    }
    std::vector<std::uint32_t> extension;
    bool framed=false;
    if(i.frame) {
        extension=i.frame->begin_cycle(i.ds.pending,i.candidates,confident,room,i.ngram_acceptance);
        framed=!extension.empty() && !i.ngram_acceptance.empty() && i.ngram_acceptance.front()>=gate;
        if(!framed) extension.clear();
    }
    // Called once per drafted cohort cycle: the drafter's shadow learns at finish_cycle whether or not its
    // proposal clears the gate.
    if(framed) {
        if(i.ngram){std::vector<double> unused;(void)i.ngram->begin_cycle(i.ds.pending,i.candidates,confident,room,unused);}
    } else if(!i.ngram && !i.context) {
        return 0U;
    } else if(i.context) {
        extension=i.context->begin_cycle(i.ds.pending,i.candidates,confident,room,i.ngram_acceptance,i.min_probability,kept_expected);
        if(!extension.empty()) confident=i.context->kept_drafts();
    } else extension=i.ngram->begin_cycle(i.ds.pending,i.candidates,confident,room,i.ngram_acceptance);
    // The chain gate: only the leading context rows whose learned acceptance reaches `gate` (the rows of a cohort
    // window are shared by every session in it: a weak row costs the others).
    std::size_t keep=0;
    while(keep<extension.size() && keep<i.ngram_acceptance.size() && i.ngram_acceptance[keep]>=gate) ++keep;
    if(!keep) {
        if(i.context)i.context->discard_selection();
        return 0U;
    }
    extension.resize(keep);i.ngram_acceptance.resize(keep);
    i.candidates.resize(confident);i.probabilities.resize(confident);
    if(i.runner_ups.size()>confident) i.runner_ups.resize(confident);
    for(std::size_t r=0;r<keep;++r) {
        i.candidates.push_back(extension[r]);
        i.probabilities.push_back(static_cast<float>(i.ngram_acceptance[r]));
        if(!i.runner_ups.empty()) i.runner_ups.push_back(0.0F);
    }
    i.window->set_external_rows(confident,i.ngram_acceptance);
    i.cohort_external=true;i.external_first=confident;
    if(framed) i.frame->used(keep);
    else if(!i.context)i.ngram->used(keep);
    return keep;
}
void HipMtpGreedyRuntime::set_ngram_peers(std::span<const HipMtpGreedyRuntime* const> peers) {
    auto& i=*impl_;
    if(!i.ngram) return;
    std::vector<const MtpNgramDraft*> out;
    for(const auto* p:peers) if(p && p!=this && p->impl_->ngram) out.push_back(p->impl_->ngram.get());
    i.ngram->set_peers(std::move(out));
}
bool HipMtpGreedyRuntime::drafting() const noexcept {return impl_->busy;}
HipMtpWindowVerifier* HipMtpGreedyRuntime::window_verifier() const noexcept {return impl_->window.get();}
SerialSessionContext& HipMtpGreedyRuntime::target_session() const noexcept {return *impl_->session;}
DirectLaunchDispatcher& HipMtpGreedyRuntime::target_dispatcher() const noexcept {return *impl_->dispatcher;}
void HipMtpGreedyRuntime::fail_cycle() noexcept {
    auto& i=*impl_;
    if(i.cohort_external && i.window){i.window->clear_external_rows();i.cohort_external=false;}
    if(i.history_copy) i.history_copy->cancel();
    if(i.paged_slot) i.paged->cancel(*i.paged_slot);
    if(i.block) i.block->abandoned();
    i.mtp->cancel();i.next_device_seed={};i.previous_feedback={};
    i.failed=true;i.busy=false;poison_draft_proposal_state(i.draft);
}
namespace {
// STRIX_MTP_DRAFT_LOG=1: the cycle's outcome after its draft lines (source position, window rows, drafts, accepted, emitted ids).
void log_cycle(const HipMtpTargetHiddenTicket& initial,const HipMtpGreedyCycleResult& out) {
    static const bool log_cycles=envcfg::lookup_unrecorded("STRIX_MTP_DRAFT_LOG")!=nullptr;
    if(!log_cycles) return;
    std::fprintf(stderr,"cycle at=%llu rows=%u proposed=%u accepted=%u emitted=",static_cast<unsigned long long>(initial.source_position()),
        out.target_window_rows,out.proposed_candidates,out.accepted_candidates);
    for(std::size_t e=0;e<out.emitted_tokens.size();++e) std::fprintf(stderr,e?",%u":"%u",out.emitted_tokens[e]);
    std::fprintf(stderr,"\n");
}
}
HipMtpGreedyCycleResult HipMtpGreedyRuntime::finish_cycle(const HipMtpTargetHiddenTicket& initial,
    HipMtpVerifiedTargetRows verified,std::uint32_t budget,std::span<const std::uint32_t> eos) {
    auto& i=*impl_;require(i.busy && !i.failed,"MTP greedy cycle finish requires a drafted cycle");
    auto is_eos=[&](std::uint32_t t){return std::find(eos.begin(),eos.end(),t)!=eos.end();};
    HipMtpGreedyCycleResult out;
    out.target_forwards=verified.target_forwards;
    out.final_target=initial;
    out.proposed_candidates=static_cast<std::uint32_t>(i.candidates.size());
    try {
        host_phase_mark("8 verify tail");
        // The current target window has already queued its own acceptance.
        // Consume last cycle's feedback before delivering the current result.
        std::exchange(i.previous_feedback,{}).collect_feedback();
        // The request ends here. Its model owner committed a safe prefix or
        // restored its checkpoint; admission resets both target and predictor.
        // There is no next pending output to reconcile on a selection failure.
        if(verified.selection_failure.has_value()) {
            out.selection_failure=std::move(verified.selection_failure);
            out.emitted_tokens=std::move(verified.emitted_tokens);
            out.selection_receipt=std::move(verified.selection_receipt);
            require(out.selection_receipt && out.selection_receipt->size()==out.emitted_tokens.size(),"MTP failure receipt length differs");
            if(i.cohort_external){i.window->clear_external_rows();i.cohort_external=false;}
            if(i.history_copy) i.history_copy->cancel();
            if(i.paged_slot) i.paged->cancel(*i.paged_slot);
            if(i.block) i.block->abandoned();
            i.busy=false;return out;
        }
        require((verified.discarded_slot==verified.committed_rows.empty()) &&
                verified.committed_rows.size()==verified.emitted_tokens.size(),
            "MTP target verifier returned invalid committed output rows");
        std::vector<HipMtpReplayRow> replay;replay.reserve(verified.committed_rows.size());
        for(const auto& ticket:verified.committed_rows) {
            if(prefix_batch_certification_enabled() && prompt_terminal_digest_enabled()) out.output_logits_digests.push_back(ticket.terminal_logits_digest());
            replay.push_back({out.final_target,ticket.input_token()});out.final_target=ticket;
        }
        out.emitted_tokens=std::move(verified.emitted_tokens);
        out.consumed_target_rows=verified.committed_rows.size();
        out.accepted_candidates=verified.accepted_candidates;
        out.attempted_target_window=verified.attempted_window;out.accepted_target_window=verified.accepted_window;
        out.target_checkpoint_restored=verified.restored_checkpoint;
        out.target_r2_dispatches=verified.r2_dispatches;
        out.target_projection_launches_saved=verified.projection_launches_saved;
        out.target_window_rows=verified.chosen_rows;
        if(i.cohort_external){i.window->clear_external_rows();i.cohort_external=false;}
        if(!verified.discarded_slot) {
            out.eos=is_eos(out.emitted_tokens.back());out.terminal_budget=out.emitted_tokens.size()>=budget;
            log_cycle(initial,out);
            if(i.frame)i.frame->finish_cycle(out.emitted_tokens);
            if(i.ngram)i.ngram->finish_cycle(out.emitted_tokens);
            if(i.context) {
                i.context->finish_cycle(out.emitted_tokens,verified.verified_candidates,verified.accepted_candidates);
                if(!i.ds.copy_first) i.mtp_accepted_ema=i.mtp_accepted_ema<0.0?verified.accepted_candidates:
                    0.75*i.mtp_accepted_ema+0.25*verified.accepted_candidates;
            }
        }
        host_phase_mark("9 cycle bookkeeping");
        // Replay only committed teacher pairs into MTP KV. Block taps stay
        // owned by the target and advance via committed() even on idle rounds.
        i.mtp->set_reconciliation_rows(replay,out.final_target);
        i.next_device_seed=std::move(verified.device_seed);
        if(i.next_device_seed.packet) {
            const auto context=std::min(i.resources.session_state_layout->context_tokens,
                i.mtp->resources().model().effective_max_positions());
            if(out.eos || out.terminal_budget || i.session->next_position>=context ||
                out.final_target.source_position()>=i.mtp->resources().context_capacity()) {
                std::exchange(i.next_device_seed,{}).collect_feedback();
            } else if(verified.target_completion) {
                auto& target=*verified.target_completion;
                require(target.event && target.handle.valid() && target.position==initial.committed_session().next_position &&
                    target.handle.chunk_begin()==target.position,"MTP continuation target completion has a different frontier");
                // The promoted tickets in replay/checkpoint pin the completed rows.
                i.next_device_seed.target_event=std::move(target.event);
            }
        }
        i.mtp->defer_next_reconcile_completion(!verified.discarded_slot &&
            (((i.next_device_seed.input || i.next_device_seed.packet || mtp_device_handoff()) && !out.eos && !out.terminal_budget) || i.pack_reconcile));
        i.pack_reconcile=false;
        i.backend->reconcile_after_target(i.draft,*i.session,out.emitted_tokens);
        i.mtp->defer_next_reconcile_completion(false);
        reconcile_draft_proposal_state(i.draft,*i.session);
        host_phase_mark("a reconcile");
        if(i.next_device_seed.packet) host_phase_mark("a MTP epoch catch-up queued");
        if(verified.selection_receipt) {
            require(verified.selection_receipt->size()==out.emitted_tokens.size(),"MTP reconciled receipt length differs");
            out.selection_receipt=std::move(verified.selection_receipt);
        }
        if(i.history_copy) i.history_copy->finish(initial.predicted_token(),out.emitted_tokens,
            verified.verified_candidates,out.accepted_candidates);
        if(i.paged_slot) i.paged->finish(*i.paged_slot,initial.predicted_token(),out.emitted_tokens,
            i.ds.paged_first?verified.verified_candidates:0U,i.ds.paged_first?out.accepted_candidates:0U);
        if(i.burst && !out.emitted_tokens.empty()) {
            // The gear moves on every completed round; the costs learn from a solo cycle's own verify launch only
            // (a cohort launch is shared by its lanes).
            const bool priced=i.ds.cost_model && out.target_window_rows!=0U;
            i.burst->observe_round(0U,static_cast<std::uint32_t>(out.emitted_tokens.size()),
                priced?out.target_window_rows:0U,i.burst_position,
                priced?std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-i.burst_verify_start).count():-1.0,
                priced?i.burst_draft_ms:-1.0,
                {verified.verified_candidates,out.accepted_candidates,
                 verified.discarded_slot?0U:std::min(i.ds.burst_predictor_rows,i.external_first)});
        }
        if(i.suffix && !verified.discarded_slot && !out.emitted_tokens.empty())
            i.suffix->commit(std::span<const std::uint32_t>(out.emitted_tokens).first(out.emitted_tokens.size()-1U));
        const auto neural_rows=static_cast<std::uint32_t>(i.block_proposal.tokens.size());
        if(i.block) i.block->committed({initial.predicted_token(),i.ds.position,
            verified.discarded_slot?std::span<const std::uint32_t>{}:std::span<const std::uint32_t>(out.emitted_tokens),
            i.ds.block_first?std::min(neural_rows,verified.verified_candidates):verified.verified_candidates,
            i.ds.block_first?std::min(neural_rows,out.accepted_candidates):out.accepted_candidates,i.ds.block_first});
        if(i.ds.arm && !verified.discarded_slot) {
            const double wall=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-i.ds.start).count();
            const auto arm=*i.ds.arm;
            const auto& policy=i.selector->selector();
            const bool probe=policy.probing()==arm;
            const double marginal=arm==spec::GreedyArmSelector::mtp && i.ds.predictor_steps>1U
                ? i.extra_predictor_cost*static_cast<double>(i.ds.predictor_steps-1U) : 0.;
            i.selector->finish(arm,out.emitted_tokens,wall,marginal);
            static const bool trace=envcfg::flag("STRIX_SPEC_ARM_TRACE",false,EnvFlagMatch::exact);
            if(trace) std::fprintf(stderr,"strix-greedy-arm-pass/v1 arm=%s probe=%u block_proposed=%u "
                "emitted=%zu wall_ms=%.4f rate=%.6f active=%s steps=%llu rows=%u suffix=%zu\n",policy.stats(arm).name.c_str(),
                unsigned(probe),unsigned(i.ds.block_first),out.emitted_tokens.size(),wall,policy.rate(arm),
                policy.stats(policy.active()).name.c_str(),static_cast<unsigned long long>(i.ds.predictor_steps),
                out.target_window_rows,i.ds.block_first && i.candidates.size()>neural_rows
                    ? i.candidates.size()-neural_rows : std::size_t{0});
        }
        i.busy=false;return out;
    } catch(...) {fail_cycle();throw;}
}
std::vector<std::uint32_t> HipMtpGreedyRuntime::propose_wide(const HipMtpTargetHiddenTicket& initial,std::uint32_t rows,
    std::uint32_t budget,std::span<const std::uint32_t> eos,std::span<const std::uint32_t> forced) {
    auto& i=*impl_;
    require(!i.busy && !failed() && i.window && !i.target->token_sampler() && rows>=2U,
        "MTP wide cycle requires an idle healthy greedy owner with the window verifier");
    require(initial.valid() && session_matches(initial.committed_session(),*i.session),
        "MTP wide cycle requires exact current committed target ticket");
    initial.admit_rotary_reader(i.target->model().rotary_identity());
    require(forced.empty() || forced.size()+1U==rows,"MTP forced wide proposal must fill the wide rows");
    if(i.cycle_depth_policy().fixed()) return {};
    i.mtp->settle_deferred();
    const auto pending=initial.predicted_token();
    if(budget<rows || std::find(eos.begin(),eos.end(),pending)!=eos.end() || !i.resources.session_state_layout ||
       i.session->next_position<=i.wide_resume) return {};
    const auto capacity=std::min(i.resources.session_state_layout->context_tokens,i.mtp->resources().model().effective_max_positions());
    if(i.session->next_position+rows>capacity || i.mtp->next_source_position()!=initial.source_position() ||
       initial.source_position()+rows>=i.mtp->resources().context_capacity()) return {};
    for(const auto t:forced) require(t<i.mtp->resources().model().vocab_size,"MTP forced wide proposal is outside the vocabulary");
    validate_draft_proposal_state(i.draft,*i.session);
    std::vector<std::uint32_t> tokens;
    if(!forced.empty()) tokens.assign(forced.begin(),forced.end());
    else if(i.context) tokens=i.context->propose_wide(pending,rows-1U);
    if(tokens.empty()) return tokens;
    i.busy=true;
    try {
        i.wide_open=true;i.wide_cycled=i.cycled;i.wide_draft=i.draft;i.wide_frontier=i.session->next_position;
        i.cycled=true;
        // A wide cycle drafts nothing: the proposal state passes through its phases around the external forward.
        begin_draft_proposal(i.draft,*i.session);finish_draft_proposal(i.draft);
        i.candidates=tokens;i.probabilities.clear();i.runner_ups.clear();
    } catch(...) {fail_cycle();throw;}
    return tokens;
}
HipMtpTargetHiddenTicket HipMtpGreedyRuntime::replay_wide_row(std::uint32_t token) {
    auto& i=*impl_;
    require(i.busy && !i.failed && i.wide_open && !i.target->token_sampler() &&
            i.session->next_position>=i.wide_frontier &&
            i.session->next_position-i.wide_frontier<=i.candidates.size(),
            "MTP wide row requires a restored open greedy proposal");
    return i.target->execute_serial(*i.session,i.resources,*i.dispatcher,token);
}

HipMtpGreedyCycleResult HipMtpGreedyRuntime::finish_wide_cycle(const HipMtpTargetHiddenTicket& initial,
    HipMtpTargetHiddenTicket final_target,std::span<const MtpDeviceView> hidden,std::span<const std::uint32_t> inputs,
    std::vector<std::uint32_t> emitted,std::uint32_t verified,std::uint32_t rows,std::uint32_t budget,
    std::span<const std::uint32_t> eos) {
    auto& i=*impl_;require(i.busy && !i.failed && i.wide_open,"MTP wide cycle finish requires a proposed wide cycle");
    initial.admit_rotary_reader(i.target->model().rotary_identity());
    final_target.admit_rotary_reader(i.target->model().rotary_identity());
    HipMtpGreedyCycleResult out;
    try {
        const auto n=emitted.size();
        require(n && hidden.size()==n && inputs.size()==n && n<=rows && verified<=i.candidates.size() && n<=verified+1U &&
            inputs[0]==initial.predicted_token() && final_target.valid() &&
            final_target.source_position()==initial.source_position()+n && final_target.input_token()==inputs.back() &&
            final_target.predicted_token()==emitted.back() && session_matches(final_target.committed_session(),*i.session) &&
            hidden[0].address==initial.view().address,"MTP wide cycle rows do not continue the actual committed ticket");
        for(std::size_t r=1;r<n;++r) require(inputs[r]==i.candidates[r-1U] && inputs[r]==emitted[r-1U],
            "MTP wide cycle committed a row whose input is not the preceding target selection");
        // Teacher rows (h_{p-1}, pending), (h_p, x_1), ..., (h_{p+k-1}, x_k): the predictor cache reaches the new ticket.
        require(i.mtp->next_source_position()==initial.source_position(),"MTP wide cycle predictor frontier differs");
        i.mtp->prime_hidden_rows(i.plan,i.activation,hidden,inputs,i.target->model().rotary_identity());
        require(i.mtp->next_source_position()==final_target.source_position(),"MTP wide cycle did not reach the new frontier");
        // The draft vocabulary observes the pending token and the outputs, as begin_cycle and reconciliation do.
        if(i.mtp->draft_head()) {i.mtp->observe_draft_context(inputs.first(1));i.mtp->observe_draft_context(emitted);}
        reconcile_draft_proposal_state(i.draft,*i.session);
        const auto accepted=static_cast<std::uint32_t>(n-1U);
        out.final_target=std::move(final_target);
        out.proposed_candidates=static_cast<std::uint32_t>(i.candidates.size());
        out.accepted_candidates=accepted;out.consumed_target_rows=n;
        out.attempted_target_window=true;out.accepted_target_window=n==rows;out.target_checkpoint_restored=n<rows;
        if(n<rows) i.wide_resume=i.session->next_position;
        out.target_window_rows=rows;
        out.emitted_tokens=std::move(emitted);
        out.eos=std::find(eos.begin(),eos.end(),out.emitted_tokens.back())!=eos.end();
        out.terminal_budget=out.emitted_tokens.size()>=budget;
        log_cycle(initial,out);
        // A wide cycle is not an MTP-drafted cycle: mtp_accepted_ema (copy-first's comparison) is unchanged.
        if(i.context) i.context->finish_cycle(out.emitted_tokens,verified,accepted);
        if(i.ngram) i.ngram->finish_cycle(out.emitted_tokens);
        if(i.frame) i.frame->finish_cycle(out.emitted_tokens);
        if(i.history_copy) i.history_copy->finish(initial.predicted_token(),out.emitted_tokens,0U,0U);
        if(i.paged_slot) i.paged->finish(*i.paged_slot,initial.predicted_token(),out.emitted_tokens,0U,0U);
        if(i.block) i.block->committed({initial.predicted_token(),i.wide_frontier,out.emitted_tokens,0U,0U,false});
        i.candidates.clear();
        i.wide_open=false;i.busy=false;return out;
    } catch(...) {fail_cycle();throw;}
}
void HipMtpGreedyRuntime::abandon_wide_cycle(std::span<const std::uint32_t> truth) {
    auto& i=*impl_;require(i.busy && !i.failed && i.wide_open,"MTP wide cycle abandon requires a proposed wide cycle");
    try {
        require(!truth.empty() && truth.size()<=i.candidates.size()+1U && i.session->next_position==i.wide_frontier,
            "MTP abandoned wide cycle requires the restored proposal frontier");
        // Exactly the state before propose_wide: the predictor never saw the cycle (no begin_cycle, no rows).
        i.draft=i.wide_draft;i.cycled=i.wide_cycled;
        validate_draft_proposal_state(i.draft,*i.session);
        if(i.context) i.context->abandon_wide(truth);
        // Rows [frontier, frontier + truth.size()] hold the accepted prefix and the rejected row.
        i.wide_resume=i.wide_frontier+truth.size();
        i.candidates.clear();
        i.wide_open=false;i.busy=false;
    } catch(...) {fail_cycle();throw;}
}
HipMtpGreedyCycleResult HipMtpGreedyRuntime::cycle(const HipMtpTargetHiddenTicket& initial,
    std::uint32_t max_candidates,std::uint32_t budget,std::span<const std::uint32_t> eos,MtpSelectionTransaction* transaction) {
    auto& i=*impl_;
    auto is_eos=[&](std::uint32_t t){return std::find(eos.begin(),eos.end(),t)!=eos.end();};
    require(!transaction || (!i.target->token_sampler() && (!i.window || i.window->policy_selection_admitted())),
        "MTP transaction requires serial-equivalent greedy target execution");
    using Clock = std::chrono::steady_clock;
    static const bool log_timing = envcfg::lookup_unrecorded("STRIX_CYCLE_LOG") != nullptr;
    const auto draft_start = log_timing ? Clock::now() : Clock::time_point{};
    const auto draft_rows_start = log_timing ? i.mtp->execution_stats().full_forward_rows : 0U;
    std::optional<HipMtpResidentDraft> resident;
    std::uint32_t depth=0;
    if(spec::mtp_resident_window_enabled() && !transaction && i.window && i.cycle_depth_policy().fixed() &&
        !envcfg::lookup_unrecorded("STRIX_MTP_DRAFT_LOG")) {
        ServeDraftScope serve_draft;
        depth=draft_begin(initial,max_candidates,budget,eos,true);
        if(i.busy && i.ds.open && i.window->resident_rows(*i.session,depth,budget)) {
            try {
                i.mtp->enqueue_resident_fixed_chain();
                resident=i.mtp->propose_chain_resident();
                resident->collect=[&]() -> std::span<const std::uint32_t> {
                    i.candidates=i.mtp->propose_chain_finish_joined();
                    i.ds.open=false;
                    finish_draft_proposal(i.draft);
                    return i.candidates;
                };
            } catch(...) { fail_cycle();throw; }
        } else spec::run_resident_draft_chain(*this);
    } else depth=begin_cycle_draft(initial,max_candidates,budget,eos,true,!transaction);
    if(!i.busy){HipMtpGreedyCycleResult out;out.final_target=initial;out.eos=true;return out;}
    const bool measure_verify = strix::serve::cycle_receipt_enabled();
    const auto verify_start = measure_verify || log_timing ? Clock::now() : Clock::time_point{};
    if(i.window) {
        const auto verify = [&] {
            return i.window->verify(*i.session,*i.dispatcher,initial,i.candidates,budget,eos,
                i.mtp->draft_head()?std::span<const float>(i.probabilities):std::span<const float>{},
                drafted_distributions(),
                !resident && i.mtp->draft_head()?std::span<const float>(i.runner_ups):std::span<const float>{},
                transaction,resident?&*resident:nullptr);
        };
        const auto commit = [&](HipMtpVerifiedTargetRows verified) {
            std::optional<double> verify_ms;
            const auto verify_end = measure_verify || log_timing ? Clock::now() : Clock::time_point{};
            if(measure_verify) verify_ms = std::chrono::duration<double, std::milli>(verify_end-verify_start).count();
            const auto physical_rows=verified.physical_rows;
            const auto draft_steps=log_timing?i.mtp->execution_stats().full_forward_rows-draft_rows_start:0U;
            auto out = finish_cycle(initial,std::move(verified),budget,eos);
            if(log_timing) {
                const auto ms=[](Clock::duration elapsed) {return std::chrono::duration<double,std::milli>(elapsed).count();};
                std::fprintf(stderr,
                    "mtp-cycle-timing rows=%u active=%u steps=%llu accepted=%u emitted=%zu draft_ms=%.6f verify_ms=%.6f reconcile_ms=%.6f joined=%u requested=%u\n",
                    physical_rows,out.target_window_rows,static_cast<unsigned long long>(draft_steps),out.accepted_candidates,
                    out.emitted_tokens.size(),ms(verify_start-draft_start),ms(verify_end-verify_start),
                    ms(Clock::now()-verify_end),resident?1U:0U,depth);
            }
            out.verify_wall_ms = verify_ms;
            return out;
        };
        const auto cancel = [&] { if (drafting()) fail_cycle(); };
        return spec::settle_resident_draft(verify, commit, cancel);
    }
    static_cast<void>(depth);
    HipMtpGreedyCycleResult out;
    out.emitted_tokens.reserve(i.candidates.size()+2);
    std::vector<HipMtpReplayRow> replay;replay.reserve(i.candidates.size()+1);
    out.final_target=initial;
    out.proposed_candidates=static_cast<std::uint32_t>(i.candidates.size());
    auto pending=initial.predicted_token();
    try {
        std::exchange(i.previous_feedback,{}).collect_feedback();
        if(transaction)transaction->reset();
        const auto& candidates=i.candidates;
        for(std::size_t index=0;;++index) {
            replay.push_back({out.final_target,pending});
            const auto drafts=drafted_distributions();
            ++out.target_forwards;
            auto completed=i.target->execute_serial(*i.session,i.resources,*i.dispatcher,pending,
                index<drafts.size()?&drafts[index]:nullptr,
                transaction?HipMtpHostRowSelector{[&](auto row){
                    try{return transaction->select(row);}catch(const MtpSelectionError& e){out.selection_failure=e.what();return 0U;}
                }}:HipMtpHostRowSelector{},
                transaction && transaction->supports_known_argmax()?HipMtpKnownRowSelector{[&](std::uint32_t tok,std::uint32_t status) -> std::optional<std::uint32_t> {
                    try{return transaction->select_known(tok,status);}catch(const MtpSelectionError& e){out.selection_failure=e.what();return 0U;}
                }}:HipMtpKnownRowSelector{});
            if(out.selection_failure.has_value()) {
                out.selection_receipt=transaction->seal();i.busy=false;return out;
            }
            ++out.consumed_target_rows;
            if(prefix_batch_certification_enabled() && prompt_terminal_digest_enabled()) out.output_logits_digests.push_back(completed.terminal_logits_digest());
            pending=completed.predicted_token();out.final_target=std::move(completed);
            out.emitted_tokens.push_back(pending);
            const bool accepted=index<candidates.size() && candidates[index]==pending;
            if(accepted)++out.accepted_candidates;
            out.eos=is_eos(pending);out.terminal_budget=out.emitted_tokens.size()>=budget;
            if(out.eos || out.terminal_budget || !accepted)break;
        }
        if(measure_verify)
            out.verify_wall_ms = std::chrono::duration<double, std::milli>(Clock::now()-verify_start).count();
        log_cycle(initial,out);
        if(i.ngram)i.ngram->finish_cycle(out.emitted_tokens);
        if(i.frame)i.frame->finish_cycle(out.emitted_tokens);
        if(i.context)i.context->finish_cycle(out.emitted_tokens,std::min(i.candidates.size(),out.emitted_tokens.size()),out.accepted_candidates);
        host_phase_mark("9 cycle bookkeeping");
        i.mtp->set_reconciliation_rows(replay,out.final_target);
        i.mtp->defer_next_reconcile_completion((mtp_device_handoff() && !out.eos && !out.terminal_budget) || i.pack_reconcile);
        i.pack_reconcile=false;
        i.backend->reconcile_after_target(i.draft,*i.session,out.emitted_tokens);
        i.mtp->defer_next_reconcile_completion(false);
        reconcile_draft_proposal_state(i.draft,*i.session);
        host_phase_mark("a reconcile");
        if(transaction) {out.accepted_candidates=static_cast<std::uint32_t>(out.emitted_tokens.size()-1U);
            out.selection_receipt=transaction->seal();
            require(out.selection_receipt->size()==out.emitted_tokens.size(),"MTP serial receipt length differs");}
        i.busy=false;return out;
    } catch(...) {
        if(transaction)transaction->discard();
        // The target producer already poisons native execution failures. A
        // reconciliation/proposal failure disables this consumer and publishes
        // no speculative outputs; completed target history is never rolled back.
        fail_cycle();
        throw;
    }
}
namespace {
struct CohortItem {std::size_t member;std::uint32_t rows;};
// STRIX_SERVE_CYCLE_PACK: one fence for the predictor owners of a cohort phase (draft chain ends, deferred
// reconciliations) instead of one copy and fence per member. Scheduling only: same launches, same checks.
bool draft_batch_enabled(std::span<const HipMtpGreedyCohortMember> members={},bool prefer_batch=false);
bool cohort_cycle_pack(std::size_t members) {return members>=2U && strix::session::serve_cycle_pack_choice(members).on;}
void pack_predictor_owners(std::span<const HipMtpGreedyCohortMember> members,const std::vector<bool>& take) {
    static thread_local std::unique_ptr<strix::session::CyclePack> pack;
    std::vector<const HipMtpResources*> owners;
    for(std::size_t k=0;k<members.size();++k) if(take[k]) owners.push_back(&members[k].runtime->native_runtime().resources());
    if(owners.size()<2U) return;
    if(!pack) pack=std::make_unique<strix::session::CyclePack>();
    HipMtpResources::complete_packed(owners,*pack);
}
// Defers every member's reconciliation completion through its finish loop; settle() then fences them once.
struct PackedReconcile {
    struct FailMember {
        std::span<const HipMtpGreedyCohortMember> members;
        void operator()(std::size_t k) const noexcept {
            members[k].runtime->defer_reconcile_for_cycle_pack(false);
            members[k].runtime->fail_cycle();
        }
    };
    std::span<const HipMtpGreedyCohortMember> members;
    session::CyclePackSettlement<FailMember> settlement;
    bool on=false;
    PackedReconcile(std::span<const HipMtpGreedyCohortMember> m,std::size_t n):members(m),settlement(m.size(),FailMember{m}),on(cohort_cycle_pack(n)) {}
    void defer(std::size_t member) {if(on){settlement.take(member);members[member].runtime->defer_reconcile_for_cycle_pack(true);}}
    void settle() {
        if(!on) return;
        pack_predictor_owners(members,settlement.selected());
        settlement.settle([&](std::size_t k) {
            members[k].runtime->defer_reconcile_for_cycle_pack(false);
            members[k].runtime->native_runtime().resources().settle_deferred();
        });
    }
};
void default_small_cohorts(std::span<const HipMtpGreedyCohortMember> members,
    std::vector<CohortItem> items,std::vector<HipMtpGreedyCycleResult>& out,std::vector<bool>& open,
    HipMtpGreedyCohortStats* stats) {
        const auto fits=[&](const CohortItem& x,std::uint32_t rows) {
            const auto& r=*members[x.member].runtime;
            return r.window_verifier()->cohort_fits(r.target_session(),rows,r.drafted_candidates().size(),members[x.member].budget);
        };
    cohort_default_small_plan<CohortItem,MtpCohortVerifyDecline>(std::move(items),members.size(),fits,
        [&](const auto& groups,const auto& solo,const auto& why) {
        for(const auto& g:groups) {
            if(g.empty()) continue;
            std::uint32_t total=0;for(const auto& x:g)total+=x.rows;
            // Primary: the idle owner of the cohort's rows of any member that verifies with fewer rows.
            std::shared_ptr<HipKnownPrefixWindow> primary;
            for(const auto& x:g) if(x.rows!=total && (primary=members[x.member].runtime->window_verifier()->owner_with_rows(total))) break;
            require(!!primary,"MTP cohort has no idle owner of its total rows");
            std::vector<HipMtpCohortVerifyRequest> requests;
            for(const auto& x:g) {
                const auto& c=members[x.member];auto& r=*c.runtime;
                requests.push_back({r.window_verifier(),&r.target_session(),c.initial,r.drafted_candidates(),
                    r.drafted_probabilities(),c.budget,c.eos,x.rows,r.drafted_distributions(),c.transaction});
            }
            auto verified=HipMtpWindowVerifier::verify_cohort(requests,*primary);
            PackedReconcile packed(members,g.size());
            for(std::size_t k=0;k<g.size();++k) {
                const auto& c=members[g[k].member];
                auto& o=out[g[k].member];
                packed.defer(g[k].member);
                o=c.runtime->finish_cycle(*c.initial,std::move(verified[k]),c.budget,c.eos);
                open[g[k].member]=false;
                o.shared.verify_members=static_cast<std::uint32_t>(g.size());o.shared.verify_rows=g[k].rows;
            }
            packed.settle();
            if(stats){++stats->cohort_windows;stats->cohort_sessions+=g.size();stats->cohort_rows+=total;stats->shared.shared_window(g.size(),total);}
        }
        for(const auto& x:solo) {
            const auto& c=members[x.member];auto& r=*c.runtime;
            auto verified=r.window_verifier()->verify(r.target_session(),r.target_dispatcher(),*c.initial,r.drafted_candidates(),
                c.budget,c.eos,r.drafted_probabilities(),r.drafted_distributions(),{},c.transaction);
            out[x.member]=r.finish_cycle(*c.initial,std::move(verified),c.budget,c.eos);
            open[x.member]=false;
            out[x.member].shared.verify_decline=why[x.member];
            if(stats){++stats->solo_windows;stats->shared.decline(why[x.member]);}
        }
        });
}

// Global row budget (STRIX_COHORT_ROWS): items (largest first) fill groups of at most `budget` rows; a group's
// items fill chunks of at most STRIX_COHORT_STEP_ROWS (default eight); a chunk of two or more items runs on an idle owner of its total rows
// (4 or 8) that no member of the group verifies with, else its items run alone in the group's stream of steps.
// A group of one item verifies alone.
std::vector<HipMtpGreedyCycleResult> budget_cohorts(std::span<const HipMtpGreedyCohortMember> members,
    std::vector<CohortItem>& items,std::vector<HipMtpGreedyCycleResult>& out,std::vector<bool>& open,
    HipMtpGreedyCohortStats* stats,std::uint32_t budget) {
    // F1 is opt-in; cache at startup like the row-budget controls.
    const bool small_default=strix::cohort_small_default();
    const auto sum_of=[](const std::vector<CohortItem>& v){std::uint32_t s=0;for(const auto& x:v)s+=x.rows;return s;};
    std::stable_sort(items.begin(),items.end(),[](const CohortItem& a,const CohortItem& b){return a.rows>b.rows;});
    std::vector<CohortItem> solo;
    std::vector<MtpCohortVerifyDecline> why(members.size(),MtpCohortVerifyDecline::none); // a solo session's reason
    // The joint cycle's passes (strix::cohort_budget_groups / cohort_step_chunks, shared with the serve cohort route).
    std::vector<std::uint32_t> item_rows;
    for(const auto& item:items) {
        item_rows.push_back(item.rows);
        if(!item.rows){solo.push_back(item);why[item.member]=MtpCohortVerifyDecline::no_rows;}
    }
    std::vector<std::vector<CohortItem>> groups;
    for(const auto& indices:cohort_budget_groups(item_rows,budget)) {
        auto& g=groups.emplace_back();
        for(const auto index:indices) g.push_back(items[index]);
    }
    for(auto& g:groups) {
        if(cohort_default_small_group(sum_of(g),small_default)) {
            default_small_cohorts(members,std::move(g),out,open,stats);
            continue;
        }
        if(g.size()<2U){for(const auto& x:g) why[x.member]=MtpCohortVerifyDecline::alone;solo.insert(solo.end(),g.begin(),g.end());continue;}
        std::vector<std::uint32_t> row_counts;
        for (const auto& item : g) row_counts.push_back(item.rows);
        // Primaries: owners no member verifies with in this cycle, one per chunk.
        // The planned step: wider than the owners only when the window runs every chunk-shared family wide.
        const auto first=members[g[0].member].runtime->window_verifier()->owner_with_rows(g[0].rows);
        const auto step_rows=cohort_plan_step_rows(first && first->cohort_wide_rows_complete(),8U);
        const auto steps=cohort_step_chunks<HipKnownPrefixWindow>(row_counts,step_rows,8U,
            [&](std::size_t k,std::uint32_t rows){return members[g[k].member].runtime->window_verifier()->owner_with_rows(rows);});
        std::vector<std::shared_ptr<HipKnownPrefixWindow>> keep;
        std::vector<HipKnownPrefixWindow*> primaries;
        std::vector<std::size_t> sizes;
        std::vector<CohortItem> order;
        // Witness per order entry: the shared chunk's sessions (0: alone) and why a chunk member ran alone.
        std::vector<std::pair<std::uint32_t,MtpCohortVerifyDecline>> shared;
        for(const auto& step:steps) {
            std::vector<CohortItem> c;
            for(const auto index:step.members) c.push_back(g[index]);
            if(c.size()>=2U) {
                const auto total=sum_of(c);
                if(step.primary) {
                    primaries.push_back(step.primary.get());keep.push_back(step.primary);
                    sizes.push_back(c.size());order.insert(order.end(),c.begin(),c.end());
                    shared.insert(shared.end(),c.size(),std::pair{static_cast<std::uint32_t>(c.size()),MtpCohortVerifyDecline::none});
                    if(stats) stats->shared.shared_window(c.size(),total);
                    continue;
                }
            }
            const auto alone=c.size()>=2U?MtpCohortVerifyDecline::no_owner:MtpCohortVerifyDecline::alone;
            for(const auto& x:c){primaries.push_back(nullptr);sizes.push_back(1U);order.push_back(x);shared.push_back({0U,alone});}
        }
        std::vector<HipMtpCohortVerifyRequest> requests;
        std::uint32_t total=0;
        for(const auto& x:order) {
            const auto& c=members[x.member];auto& r=*c.runtime;total+=x.rows;
            requests.push_back({r.window_verifier(),&r.target_session(),c.initial,r.drafted_candidates(),
                r.drafted_probabilities(),c.budget,c.eos,x.rows,r.drafted_distributions(),c.transaction});
        }
        auto verified=HipMtpWindowVerifier::verify_cohort(requests,primaries,sizes);
        PackedReconcile packed(members,order.size());
        for(std::size_t k=0;k<order.size();++k) {
            const auto& c=members[order[k].member];
            auto& o=out[order[k].member];
            packed.defer(order[k].member);
            o=c.runtime->finish_cycle(*c.initial,std::move(verified[k]),c.budget,c.eos);
            open[order[k].member]=false;
            o.shared.verify_members=shared[k].first;o.shared.verify_rows=shared[k].first?order[k].rows:0U;
            o.shared.verify_decline=shared[k].second;
            if(stats) stats->shared.decline(shared[k].second);
        }
        packed.settle();
        if(stats){++stats->cohort_windows;stats->cohort_sessions+=order.size();stats->cohort_rows+=total;stats->cohort_chunks+=sizes.size();}
    }
    for(const auto& x:solo) {
        const auto& c=members[x.member];auto& r=*c.runtime;
        auto verified=r.window_verifier()->verify(r.target_session(),r.target_dispatcher(),*c.initial,r.drafted_candidates(),
            c.budget,c.eos,r.drafted_probabilities(),r.drafted_distributions(),{},c.transaction);
        out[x.member]=r.finish_cycle(*c.initial,std::move(verified),c.budget,c.eos);
        open[x.member]=false;
        out[x.member].shared.verify_decline=why[x.member];
        if(stats){++stats->solo_windows;stats->shared.decline(why[x.member]);}
    }
    return out;
}
// The drafting half of the witness (cohort_drafts), copied into the cycle results (the verification half is set
// where each session verifies).
void stamp_drafts(std::vector<HipMtpGreedyCycleResult>& out,const std::vector<MtpSharedExecutionCycle>& drafts) {
    for(std::size_t k=0;k<drafts.size() && k<out.size();++k) {
        auto& s=out[k].shared;const auto& d=drafts[k];
        s.draft_steps=d.draft_steps;s.draft_shared_steps=d.draft_shared_steps;s.draft_max_rows=d.draft_max_rows;s.draft_decline=d.draft_decline;
    }
}
}
namespace {
// Cohort context rows (opt-in through the request's context source, see extend_cohort_drafts): the chain gate,
// STRIX_BATCH_NGRAM_GATE (default 0.9): a context row joins a cohort window only at this learned acceptance.
double cohort_context_gate() {
    static const double gate=[]{const char* v=envcfg::lookup_unrecorded("STRIX_BATCH_NGRAM_GATE");
        const double g=v && *v?std::atof(v):0.9;return g>=0.0 && g<=1.0?g:0.9;}();
    return gate;
}
std::vector<HipMtpGreedyCycleResult> cohort_cycle(std::span<const HipMtpGreedyCohortMember> members,
    HipMtpGreedyCohortStats* stats);
// STRIX_MTP_DRAFT_BATCH=1 (opt-in): the open fast greedy chains of a cycle run draft step k as one multi-token MTP
// forward on a batch stream (HipMtpRuntime::draft_batch_*); every row's drafts, probabilities and caches equal
// its own chain's. Sessions that cannot join (sampled, exact draft, other kernel branches, copy-first, depth 0)
// keep their own interleaved chains. STRIX_MTP_DRAFT_BATCH_LOG=1 prints the batch counters at exit.
bool draft_batch_enabled(std::span<const HipMtpGreedyCohortMember> members,bool prefer_batch) {
    if (strix::envcfg::text("STRIX_MTP_DRAFT_BATCH"))
        return strix::envcfg::flag("STRIX_MTP_DRAFT_BATCH", false);
    return (prefer_batch && members.size() >= 2U) || std::count_if(members.begin(),members.end(),[](const auto& member) {
        return member.runtime && member.runtime->depth_grouping();
    }) >= 2;
}
bool draft_batch_verify() {
    static const bool on=spec::mtp_draft_batch_verify_requested(envcfg::lookup_unrecorded(spec::mtp_draft_batch_verify_env));
    return on;
}
bool draft_batch_verify_strict() {
    static const bool on=[]{const char* v=envcfg::lookup_unrecorded("STRIX_MTP_DRAFT_BATCH_VERIFY");return v && v[0]=='2';}();
    return on;
}
struct DraftBatchStream {
    hipStream_t stream=nullptr;
    ~DraftBatchStream() {if(stream) {(void)hipStreamSynchronize(stream);(void)hipStreamDestroy(stream);}}
    void* get() {
        if(!stream && hipStreamCreateWithFlags(&stream,hipStreamNonBlocking)!=hipSuccess) {
            stream=nullptr;throw std::runtime_error("MTP draft batch stream creation failed");
        }
        return stream;
    }
};
struct DraftBatchCounters {
    std::uint64_t cycles=0,batched_cycles=0,declined=0,steps=0,rows=0,solo_rows=0,verified=0,mismatched=0;
    std::uint64_t live[HipMtpDraftHead::max_batch+1U]{};  // by rows of one batched step (wide batch: up to the head's capacity)
    static bool log() {
        static const bool on=strix::envcfg::flag("STRIX_MTP_DRAFT_BATCH_LOG", false);
        return on;
    }
    ~DraftBatchCounters() {print();}
    void print() const {
        if((!log() && !draft_batch_verify()) || !cycles) return;
        std::fprintf(stderr,"draft batch: cycles=%llu batched=%llu declined=%llu steps=%llu rows=%llu solo_rows=%llu live=",
            static_cast<unsigned long long>(cycles),static_cast<unsigned long long>(batched_cycles),static_cast<unsigned long long>(declined),
            static_cast<unsigned long long>(steps),static_cast<unsigned long long>(rows),static_cast<unsigned long long>(solo_rows));
        for(std::uint32_t t=1;t<=HipMtpRuntime::draft_batch_capacity();++t) std::fprintf(stderr,t>1U?",%llu":"%llu",static_cast<unsigned long long>(live[t]));
        std::fprintf(stderr," verified=%llu mismatched=%llu\n",static_cast<unsigned long long>(verified),static_cast<unsigned long long>(mismatched));
    }
};
// STRIX_MTP_DRAFT_BATCH_AB=1 (measurement, with STRIX_MTP_DRAFT_BATCH=1): the batch runs on even cohort cycles only; joint
// cycles add their draft/target wall time and emitted tokens to the parity's totals per live-session count, printed every
// 64 cycles ("draft batch ab N=<sessions> on/off: cycles, draft ms, cycle ms, tokens per cycle").
bool draft_batch_ab() {
    static const bool on=strix::envcfg::flag("STRIX_MTP_DRAFT_BATCH_AB", false);
    return on;
}
struct DraftBatchAb {
    std::uint64_t cycle=0;bool on=false;
    // Host time of the current cycle's draft loop: enqueue (launch calls) and per-step waits (after-step calls), and steps.
    double pending_launch=0.0,pending_wait=0.0;std::uint64_t pending_steps=0;
    double draft[2][hip_mtp_draft_batch_rows+1U]{},total[2][hip_mtp_draft_batch_rows+1U]{};
    double launch[2][hip_mtp_draft_batch_rows+1U]{},wait[2][hip_mtp_draft_batch_rows+1U]{};
    std::uint64_t cycles[2][hip_mtp_draft_batch_rows+1U]{},tokens[2][hip_mtp_draft_batch_rows+1U]{},steps[2][hip_mtp_draft_batch_rows+1U]{};
    void add(std::size_t sessions,double draft_ms,double total_ms,std::uint32_t emitted) {
        const auto n=std::min<std::size_t>(sessions,hip_mtp_draft_batch_rows);const auto p=on?1U:0U;
        draft[p][n]+=draft_ms;total[p][n]+=total_ms;++cycles[p][n];tokens[p][n]+=emitted;
        launch[p][n]+=pending_launch;wait[p][n]+=pending_wait;steps[p][n]+=pending_steps;
        pending_launch=pending_wait=0.0;pending_steps=0;
        if((++cycle&31U)!=0U) return;
        for(std::size_t k=2;k<=hip_mtp_draft_batch_rows;++k) for(unsigned q=0;q<2U;++q) if(cycles[q][k]) {
            const auto c=static_cast<double>(cycles[q][k]);
            std::fprintf(stderr,"draft batch ab N=%zu %s: cycles=%llu draft_ms=%.3f cycle_ms=%.3f tokens=%.3f launch_ms=%.3f wait_ms=%.3f steps=%.2f\n",
                k,q?"on":"off",static_cast<unsigned long long>(cycles[q][k]),draft[q][k]/c,total[q][k]/c,static_cast<double>(tokens[q][k])/c,
                launch[q][k]/c,wait[q][k]/c,static_cast<double>(steps[q][k])/c);
        }
    }
};
DraftBatchAb& draft_batch_ab_timing() {thread_local DraftBatchAb t;return t;}
// The drafts of a cycle's open chains, step k of every session enqueued before any wait (each session's launches
// and waits are those of its own chain); with the draft batch, the batchable sessions' step k is one launch.
// executed (optional): + the predictor steps launched per member (STRIX_MTP_BATCH_LOG=2). Returns each member's
// drafting witness (steps, steps in a batched launch of two or more rows, why it drafted alone); stats (optional)
// gets the totals. Host counters only.
std::vector<MtpSharedExecutionCycle> cohort_drafts(std::span<const HipMtpGreedyCohortMember> members,std::vector<bool> stepping,
    HipMtpGreedyCohortStats* stats,std::vector<std::uint32_t>* executed=nullptr,bool prefer_batch=false) {
    thread_local DraftBatchStream batch_stream;
    thread_local DraftBatchCounters counters;
    std::vector<std::size_t> batch;std::vector<HipMtpRuntime*> runtimes;
    std::optional<std::uint32_t> shared;
    void* stream=nullptr;
    const bool batch_enabled=draft_batch_enabled(members,prefer_batch);
    bool batch_this_cycle=batch_enabled;
    if(batch_this_cycle && draft_batch_ab()) {
        auto& ab=draft_batch_ab_timing();ab.on=(ab.cycle&1U)==0U;batch_this_cycle=ab.on;
    }
    std::vector<MtpSharedExecutionCycle> witness(members.size());
    if(batch_this_cycle) {
        ++counters.cycles;
        thread_local std::size_t start=0;
        const auto first=members.empty()?0U:start++%members.size();
        for(std::size_t i=0;i<members.size();++i) {
            const auto m=(first+i)%members.size();
            if(!stepping[m]) continue;
            if(batch.size()>=HipMtpRuntime::draft_batch_capacity()) {witness[m].draft_decline=MtpDraftBatchDecline::capacity;continue;}
            if(auto* r=members[m].runtime->draft_batch_runtime()) {batch.push_back(m);runtimes.push_back(r);}
            else witness[m].draft_decline=members[m].runtime->draft_batch_decline();
        }
        auto why=MtpDraftBatchDecline::alone;
        if(batch.size()>=2U) shared=HipMtpRuntime::draft_batch_compatible(runtimes,&why);
        if(!shared) {
            if(batch.size()>=2U) ++counters.declined;
            for(const auto m:batch) witness[m].draft_decline=why;
            batch.clear();runtimes.clear();
        }
        else {
            stream=batch_stream.get();
            if(draft_batch_verify()) {
                // STRIX_MTP_DRAFT_BATCH_VERIFY_STAGGER=1: member i requests at most 1 + i % 8 drafts (divergent requested
                // depths and every live count as members stop), diagnostic only.
                static const bool stagger=strix::envcfg::flag("STRIX_MTP_DRAFT_BATCH_VERIFY_STAGGER", false);
                if(stagger) for(std::size_t i=0;i<runtimes.size();++i) runtimes[i]->draft_batch_verify_cap(1U+static_cast<std::uint32_t>(i%8U));
                HipMtpRuntime::draft_batch_verify_reference(runtimes);
            }
            HipMtpRuntime::draft_batch_enter(runtimes,stream);++counters.batched_cycles;
            if(stats) stats->shared.draft_batch(batch.size());
        }
    } else if(batch_enabled) {
        for(std::size_t m=0;m<members.size();++m) if(stepping[m]) witness[m].draft_decline=MtpDraftBatchDecline::ab_off;
    }
    std::vector<bool> in_batch(members.size(),false);
    for(const auto m:batch) in_batch[m]=true;
    using clock=std::chrono::steady_clock;
    const bool timing=batch_enabled && draft_batch_ab();
    clock::time_point t0{}, t1{};
    spec::run_resident_draft_round_steps<HipMtpRuntime*>(stepping, spec::causal_resident_runtime_enabled(),
        [&](const std::vector<bool>& active, spec::ResidentDraftStep<HipMtpRuntime*>& step) {
            if (timing) t0=clock::now();
            auto& rows=step.batch;
            auto& launched=step.launched;
            for (std::size_t b=0;b<batch.size();++b) if (active[batch[b]]) {
                rows.push_back(runtimes[b]);
                launched[batch[b]]=true;
            }
            if (!rows.empty()) {
                HipMtpRuntime::draft_batch_launch(rows,stream,*shared);
                ++counters.steps;counters.rows+=rows.size();++counters.live[rows.size()];
                if(stats) stats->shared.draft_launch(rows.size());
                for(const auto m:batch) if(launched[m]) {
                    auto& w=witness[m];
                    w.draft_shared_steps+=rows.size()>=2U?1U:0U;
                    w.draft_max_rows=std::max(w.draft_max_rows,static_cast<std::uint32_t>(rows.size()));
                }
                if(draft_batch_verify()) HipMtpRuntime::draft_batch_verify_step(runtimes,rows,stream);
            }
            for (std::size_t m=0;m<members.size();++m) if (active[m] && !in_batch[m]) {
                launched[m]=members[m].runtime->draft_launch_step();
                if (batch_enabled && launched[m]) ++counters.solo_rows;
            }
            if (timing) t1=clock::now();
            for (std::size_t m=0;m<members.size();++m) {
                if (!launched[m]) continue;
                if (executed) ++(*executed)[m];
                ++witness[m].draft_steps;
            }
        }, [&](std::size_t member, bool launched) {
            return launched && members[member].runtime->draft_after_step();
        }, [&] {
            if (!timing) return;
            auto& ab=draft_batch_ab_timing();
            ab.pending_launch+=std::chrono::duration<double,std::milli>(t1-t0).count();
            ab.pending_wait+=std::chrono::duration<double,std::milli>(clock::now()-t1).count();
            ++ab.pending_steps;
        });
    // The running totals every 8 cycles, every cycle when verifying (the exit summary needs an orderly shutdown).
    if(batch_enabled && DraftBatchCounters::log() && ((counters.cycles&7U)==0U || draft_batch_verify())) counters.print();
    if(!runtimes.empty() && draft_batch_verify()) {
        ++counters.verified;
        const auto differing=HipMtpRuntime::draft_batch_verify_check(runtimes,stream);
        counters.mismatched+=differing;
        // A running count after every verified cycle (the exit summary needs an orderly shutdown).
        std::fprintf(stderr,"draft batch verify: %llu cycles checked, %llu members differ, coverage %s\n",
                static_cast<unsigned long long>(counters.verified),static_cast<unsigned long long>(counters.mismatched),
                draft_batch_verify_coverage().c_str());
        // STRIX_MTP_DRAFT_BATCH_VERIFY=2: stop at the first difference.
        if(differing && draft_batch_verify_strict()) throw std::runtime_error("MTP draft batch differs from the one-token chains");
    }
    // Before gathering status from the owners, order those streams after the
    // shared draft stream. The ordinary chain finish then consumes the same
    // status and draft replies. Diagnostic snapshots above still see the batch.
    if(cohort_cycle_pack(members.size()))
        for(auto* runtime:runtimes) runtime->draft_batch_leave();
    if(stats) for(const auto& w:witness) stats->shared.decline(w.draft_decline);
    return witness;
}
std::vector<HipMtpGreedyCycleResult> joint_cycle(std::span<const HipMtpGreedyCohortMember> members,
    HipMtpGreedyCohortStats* stats,MtpBatchWindowController& controller) {
    using clock=std::chrono::steady_clock;
    const auto start=clock::now();
    // The served round's multi-session draft batch (STRIX_COHORT_DRAFT_BATCH, bitwise each session's chain).
    const bool batch_prefer=spec::cohort_cycle_prefers_draft_batch(spec::cohort_round_draft_batch(),members.size());
    std::vector<MtpBatchWindowController::Request> requests;
    for(const auto& c:members) {
        require(c.runtime && c.initial && c.runtime->window_verifier(),"joint MTP cycle requires a window verifier");
        std::uint32_t limit=0;
        for(auto r:{2U,4U,8U}) if(c.runtime->window_verifier()->cohort_fits(c.runtime->target_session(),r,1U,c.budget)) limit=r;
        // Context/budget tails use the established serial fallback. In particular
        // never admit physical padding outside the request's remaining capacity.
        if(!limit) {if(stats) ++stats->shared.joint_fallbacks;return cohort_cycle(members,stats);}
        const auto cap=c.runtime->draft_depth_max()?std::min(c.maximum_candidates,c.runtime->draft_depth_max()):c.maximum_candidates;
        while(limit>2U && limit>cap+1U) limit/=2U;
        requests.push_back({c.slot,limit,{}});
    }
    const auto configured=strix::cohort_joint_rows();
    const auto budget=std::max(configured,2U*static_cast<std::uint32_t>(members.size()));
    const auto plan=controller.plan(requests,budget);
    const auto planned=clock::now();
    std::vector<bool> open(members.size(),false);
    std::vector<std::uint32_t> executed(members.size(),0U); // predictor steps launched (paid), before extension
    std::vector<HipMtpGreedyCycleResult> out(members.size());
    try {
        hip_mtp_paged_lookup_prefetch(members,plan);
        for(std::size_t k=0;k<members.size();++k) {
            const auto& c=members[k];
            static_cast<void>(c.runtime->draft_begin(*c.initial,plan[k]?plan[k]-1U:0U,c.budget,c.eos,false,true,members.size()>1U));
            open[k]=c.runtime->drafting();
            if(!open[k]) {out[k].final_target=*c.initial;out[k].eos=true;}
        }
        const auto drafts=cohort_drafts(members,open,stats,&executed,batch_prefer);
        const auto chained=clock::now();
        std::uint32_t draft_steps=0;
        std::vector<std::size_t> retained(members.size(),0U);
        // The controller's acceptance history learns from predictor drafts only (context rows have their own).
        std::vector<std::size_t> predictor_rows(members.size(),0U);
        if(cohort_cycle_pack(members.size())) {
            std::vector<bool> chains(members.size(),false);
            for(std::size_t k=0;k<members.size();++k) chains[k]=open[k] && members[k].runtime->draft_chain_open();
            pack_predictor_owners(members,chains);
        }
        for(std::size_t k=0;k<members.size();++k) if(open[k]) {
            members[k].runtime->draft_end();
            retained[k]=members[k].runtime->drafted_probabilities().size();
            static_cast<void>(members[k].runtime->extend_cohort_drafts(requests[k].limit,cohort_context_gate()));
            requests[k].probabilities=members[k].runtime->drafted_probabilities();
            requests[k].external_first=members[k].runtime->drafted_external_first();
            requests[k].external_count=members[k].runtime->drafted_external_count();
            const auto total=requests[k].probabilities.size();
            const auto external=std::min(total-std::min(total,requests[k].external_first),requests[k].external_count);
            predictor_rows[k]=total-external;
            draft_steps+=static_cast<std::uint32_t>(predictor_rows[k]);
        }
        const auto drafted=clock::now();
        const auto rows=controller.choose(requests,budget);
        const auto chosen=clock::now();
        std::vector<CohortItem> items;
        for(std::size_t k=0;k<members.size();++k) if(open[k]) items.push_back({k,rows[k]});
        budget_cohorts(members,items,out,open,stats,budget);
        stamp_drafts(out,drafts);
        const auto end=clock::now();
        const auto draft_ms=std::chrono::duration<double,std::milli>(drafted-start).count();
        if(strix::serve::cycle_receipt_enabled()) serve_draft_ms()+=draft_ms;
        const auto target_ms=std::chrono::duration<double,std::milli>(end-drafted).count();
        std::vector<std::uint32_t> accepted;
        std::uint32_t emitted=0;
        for(const auto& r:out) {accepted.push_back(r.accepted_candidates);emitted+=static_cast<std::uint32_t>(r.emitted_tokens.size());}
        // The complete candidates (context rows included, marked by external_first) as choose() priced them: the yield
        // calibration compares like with like; observe() updates predictor histories below external_first only.
        controller.observe(requests,rows,accepted,draft_ms,target_ms,draft_steps);
        if(draft_batch_enabled(members,batch_prefer) && draft_batch_ab()) draft_batch_ab_timing().add(members.size(),draft_ms,draft_ms+target_ms,emitted);
        // STRIX_MTP_BATCH_LOG=2 adds the plan's estimate (of the executed plan, probes included) and per member
        // slot:position:limit:remaining budget:planned rows/predictor steps launched/predictor drafts retained
        // before extension/predictor drafts kept after it/all candidates/verified rows/accepted/emitted, the
        // phase times (plan, chain, extension, choose, verification) and each member's draft probabilities.
        static const int log=[] {const char* v=envcfg::lookup_unrecorded("STRIX_MTP_BATCH_LOG");return v && (v[0]=='1' || v[0]=='2')?v[0]-'0':0;}();
        if(log==2) {
            const auto& info=controller.last_plan();
            const auto ms=[](clock::time_point a,clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();};
            std::fprintf(stderr,"joint plan wall_ms=%lld sessions=%zu probe=%d expected=%.4f est_ms=%.4f members=",
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()),members.size(),
                info.probe?1:0,info.expected,info.ms);
            for(std::size_t k=0;k<members.size();++k)
                std::fprintf(stderr,"%s%u:%llu:%u:%u:%u/%u/%zu/%zu/%zu/%u/%u/%zu",k?",":"",members[k].slot,
                    static_cast<unsigned long long>(members[k].runtime->target_session().next_position),requests[k].limit,
                    members[k].budget,plan[k],executed[k],retained[k],predictor_rows[k],
                    requests[k].probabilities.size(),rows[k],out[k].accepted_candidates,out[k].emitted_tokens.size());
            std::fprintf(stderr," draft_ms=%.6f target_ms=%.6f phases=%.3f/%.3f/%.3f/%.3f/%.3f p=",draft_ms,target_ms,
                ms(start,planned),ms(planned,chained),ms(chained,drafted),ms(drafted,chosen),ms(chosen,end));
            for(std::size_t k=0;k<members.size();++k) {
                std::fputs(k?";":"",stderr);
                for(std::size_t j=0;j<requests[k].probabilities.size();++j)
                    std::fprintf(stderr,j?",%.3f":"%.3f",static_cast<double>(requests[k].probabilities[j]));
            }
            std::fputs("\n",stderr);
        }
        if(log) {
            std::fprintf(stderr,"joint cycle sessions=%zu rows=",members.size());
            for(std::size_t k=0;k<rows.size();++k) std::fprintf(stderr,k?",%u":"%u",rows[k]);
            std::fprintf(stderr," drafts=%u emitted=%u draft_ms=%.6f target_ms=%.6f\n",draft_steps,emitted,draft_ms,target_ms);
        }
        return out;
    } catch(...) {
        for(std::size_t k=0;k<members.size();++k) if(open[k]) members[k].runtime->fail_cycle();
        throw;
    }
}
// STRIX_COHORT_AB=1 (measurement): per cycle parity, the mean wall time of a cohort cycle (drafts, windows,
// acceptance and reconciliation) and the tokens it emitted, printed at exit; odd cycles run without the
// features of STRIX_COHORT_AB_OFF.
}
std::vector<HipMtpGreedyCycleResult> hip_mtp_greedy_cohort_cycle(std::span<const HipMtpGreedyCohortMember> members,
    HipMtpGreedyCohortStats* stats,MtpBatchWindowController* joint,MtpBatchWindowController* policy_joint) {
    for(const auto& c:members) if(c.transaction) require(c.runtime && c.runtime->window_verifier() &&
        c.runtime->window_verifier()->policy_selection_admitted(),"MTP cohort transaction owner is not serial equivalent");
    if(joint && std::any_of(members.begin(),members.end(),[](const auto& c){return c.transaction!=nullptr;})) {
        // Policy history never trains the ordinary shared controller. The ordinary
        // and policy groups still use their per-member transactions.
        std::vector<HipMtpGreedyCycleResult> out(members.size());
        for(bool policy:{false,true}) {
            std::vector<HipMtpGreedyCohortMember> group;std::vector<std::size_t> indices;
            for(std::size_t k=0;k<members.size();++k) if((members[k].transaction!=nullptr)==policy){group.push_back(members[k]);indices.push_back(k);}
            if(group.empty())continue;
            auto results=policy && policy_joint?joint_cycle(group,stats,*policy_joint):hip_mtp_greedy_cohort_cycle(group,stats,policy?nullptr:joint);
            for(std::size_t k=0;k<indices.size();++k)out[indices[k]]=std::move(results[k]);
        }
        return out;
    }
    ++known_window_cohort_cycle();
    static const bool log=[] {const char* v=envcfg::lookup_unrecorded("STRIX_MTP_BATCH_LOG");return v && (v[0]=='1' || v[0]=='2');}();
    if(joint || (!known_window_cohort_ab() && log)) {
        const auto start=std::chrono::steady_clock::now();
        const auto before=stats?*stats:HipMtpGreedyCohortStats{};
        std::vector<HipMtpGreedyCycleResult> out;
        if(joint) {
            // A group's sessions must fit one wide cohort step (every wide launcher's session table).
            static_assert(kMtpJointGroupLanesMax<=kCohortOperatorMaxSessions,"joint group wider than a wide cohort step");
            static_assert(2U*kMtpJointGroupLanesMax<=kCohortOperatorMaxRows,"joint group rows wider than a wide cohort step");
            thread_local std::size_t group_start=0;
            // Above the lane bound (fixed two rows each) STRIX_SERVE_JOINT_GROUP_LANES=9..64 lets one group take up to
            // that many requests (one target forward, one verify pass reads the weights for all); default 64 (8 = one
            // forward per eight). Up to 16 requests the groups are those of the former default 16.
            const auto cap=joint->max_group_lanes(members.size(),group_start);
            const auto groups=mtp_cohort_partition(members.size(),group_start++,cap);
            out.resize(members.size());
            for(const auto& group:groups) {
                std::vector<HipMtpGreedyCohortMember> part;
                for(const auto index:group) part.push_back(members[index]);
                auto results=joint_cycle(part,stats,*joint);
                for(std::size_t k=0;k<group.size();++k) out[group[k]]=std::move(results[k]);
            }
        } else out=cohort_cycle(members,stats);
        if(log) {
            const auto end=std::chrono::steady_clock::now();
            std::uint32_t emitted=0,max_members=0,draft_max_rows=0;
            for(const auto& r:out) {
                emitted+=static_cast<std::uint32_t>(r.emitted_tokens.size());
                max_members=std::max(max_members,r.shared.verify_members);draft_max_rows=std::max(draft_max_rows,r.shared.draft_max_rows);
            }
            // Shared-execution witness (tests/serve_slots_gate.py): chunks = budget/joint chunks, then
            // mtp_shared_execution_log (shared windows of two or more sessions, batched draft launches, declines).
            const auto witness=stats?" chunks="+std::to_string(stats->cohort_chunks-before.cohort_chunks)+
                mtp_shared_execution_log(before.shared,stats->shared,max_members,draft_max_rows):std::string();
            std::fprintf(stderr,"batch cycle sessions=%zu groups=%llu rows=%llu solo=%llu emitted=%u ms=%.6f begin_ns=%lld end_ns=%lld%s\n",
                members.size(),static_cast<unsigned long long>(stats?stats->cohort_windows-before.cohort_windows:0U),
                static_cast<unsigned long long>(stats?stats->cohort_rows-before.cohort_rows:0U),
                static_cast<unsigned long long>(stats?stats->solo_windows-before.solo_windows:0U),emitted,
                std::chrono::duration<double,std::milli>(end-start).count(),
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count()),
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count()),
                witness.c_str());
        }
        return out;
    }
    if (!known_window_cohort_ab()) return cohort_cycle(members, stats);
    const auto parity = known_window_cohort_cycle() & 1U;
    const auto start = std::chrono::steady_clock::now();
    auto out = cohort_cycle(members, stats);
    std::uint64_t emitted = 0;
    for (const auto& r : out) emitted += r.emitted_tokens.size();
    known_window_cohort_ab_timing().record(parity,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), emitted);
    return out;
}
namespace {
// The draft phase of a cohort cycle (cohort_cycle and hip_mtp_greedy_cohort_draft): every member drafts up to
// min(its candidates, cap - 1) and then the context rows of extend_cohort_drafts(cap). open[m]: member m's cycle is
// open (false: its pending token is EOS). On an exception the caller fails the open cycles.
std::vector<MtpSharedExecutionCycle> cohort_draft_phase(std::span<const HipMtpGreedyCohortMember> members,
    std::uint32_t cap,std::vector<bool>& open,HipMtpGreedyCohortStats* stats,bool prefer_batch=false) {
    // Drafts: every session's chain in phases, step k of all sessions (each on its own stream) enqueued
    // before any wait (STRIX_COHORT_DRAFT_INTERLEAVE=0: one session's chain after another). Each session's
    // launches and waits are those of its own chain.
    static const bool interleave=strix::envcfg::flag("STRIX_COHORT_DRAFT_INTERLEAVE", true);
    const bool interleaved=interleave && !known_window_cohort_feature_off("draft");
    ServeDraftScope serve_draft;
    hip_mtp_paged_lookup_prefetch(members,std::span<const std::uint32_t>(&cap,1U));
    for(std::size_t m=0;m<members.size();++m) {
        const auto& c=members[m];
        require(c.runtime && c.initial && c.runtime->window_verifier(),"MTP cohort cycle requires window-verified greedy runtimes");
        for(std::size_t o=0;o<m;++o)require(members[o].runtime!=c.runtime,"MTP cohort cycle requires distinct sessions");
        if(interleaved) {
            static_cast<void>(c.runtime->draft_begin(*c.initial,std::min(c.maximum_candidates,cap-1U),
                c.budget,c.eos,false,true,members.size()>1U));
            if(c.runtime->drafting()) open[m]=true;
        } else {
            static_cast<void>(c.runtime->begin_cycle_draft(*c.initial,std::min(c.maximum_candidates,cap-1U),
                c.budget,c.eos,false,true,members.size()>1U));
            if(c.runtime->drafting()) open[m]=true;
        }
    }
    std::vector<MtpSharedExecutionCycle> drafts;
    if(interleaved) {
        drafts=cohort_drafts(members,open,stats,nullptr,prefer_batch);
        if(cohort_cycle_pack(members.size())) {
            std::vector<bool> chains(members.size(),false);
            for(std::size_t m=0;m<members.size();++m) chains[m]=open[m] && members[m].runtime->draft_chain_open();
            pack_predictor_owners(members,chains);
        }
        for(std::size_t m=0;m<members.size();++m) if(open[m]) members[m].runtime->draft_end();
    }
    for(std::size_t m=0;m<members.size();++m) if(open[m])
        static_cast<void>(members[m].runtime->extend_cohort_drafts(cap,cohort_context_gate()));
    serve_draft.close();
    return drafts;
}
std::vector<HipMtpGreedyCycleResult> cohort_cycle(std::span<const HipMtpGreedyCohortMember> members,
    HipMtpGreedyCohortStats* stats) {
    std::vector<HipMtpGreedyCycleResult> out(members.size());
    std::vector<bool> open(members.size(),false);
    using Item=CohortItem;
    std::vector<Item> items;
    // Rows per session: at most 8 / sessions (4 for two, 2 for three or four), so that the sessions of a
    // cycle fill one 8-row cohort; drafts beyond that window are not drafted.
    // STRIX_COHORT_MAX_ROWS=2|4|8 overrides it.
    const std::uint32_t max_rows_override=cohort_max_rows_override();
    // STRIX_COHORT_ROWS=16|32: a global row budget per cycle instead of one 8-row cohort. Each session keeps
    // the rows it gets in an 8-row cohort (8 / sessions, at least 2), so up to four sessions run as before and
    // more fill one group of up to the budget instead of several cohorts; the sessions of a group run in one
    // stream of steps as chunks of at most eight rows (16 with STRIX_COHORT_STEP_ROWS=16). Measured: more rows per
    // session (4 at four sessions, 8 at two) cost more than the drafts they accept.
    const std::uint32_t budget_rows=cohort_budget_rows();
    const std::uint32_t cap=max_rows_override?max_rows_override:members.size()>=3U?2U:members.size()==2U?4U:8U;
    try {
        // The lockstep cycle drafts its sessions through the served round's multi-session batch too (same lever).
        auto drafts=cohort_draft_phase(members,cap,open,stats,
            spec::cohort_cycle_prefers_draft_batch(spec::cohort_round_draft_batch(),members.size()));
        for(std::size_t m=0;m<members.size();++m) {
            const auto& c=members[m];
            if(!open[m]){out[m].final_target=*c.initial;out[m].eos=true;continue;}
            auto rows=c.runtime->window_verifier()->cohort_rows(c.runtime->target_session(),
                c.runtime->drafted_candidates(),c.runtime->drafted_probabilities(),c.budget);
            if(rows>cap && c.runtime->window_verifier()->cohort_fits(c.runtime->target_session(),cap,
                c.runtime->drafted_candidates().size(),c.budget)) rows=cap;
            items.push_back({m,rows});
        }
        if(budget_rows) {
            budget_cohorts(members,items,out,open,stats,budget_rows);
            stamp_drafts(out,drafts);
            return out;
        }
        default_small_cohorts(members,std::move(items),out,open,stats);
        stamp_drafts(out,drafts);
        return out;
    } catch(...) {
        for(std::size_t m=0;m<members.size();++m) if(open[m]) members[m].runtime->fail_cycle();
        throw;
    }
}
}
std::vector<bool> hip_mtp_greedy_cohort_draft(std::span<const HipMtpGreedyCohortMember> members,std::uint32_t cap,
    HipMtpGreedyCohortStats* stats,bool full_batches) {
    require(cap>=1U,"MTP cohort draft needs at least the pending row");
    const bool round_batch = spec::cohort_round_draft_batch();
    const bool prefer = spec::cohort_round_prefers_draft_batch(round_batch, full_batches, members.size());
    const bool split = cap > 1U && spec::cohort_split_draft_batches(full_batches, spec::mtp_draft_batch_split(),
        draft_batch_enabled(members, prefer), members.size(), HipMtpRuntime::draft_batch_capacity());
    if (split) {
        for (std::size_t m = 0; m < members.size(); ++m)
            for (std::size_t other = 0; other < m; ++other)
                require(members[m].runtime != members[other].runtime,
                        "MTP cohort cycle requires distinct sessions");
    }
    const auto capacity = split ? HipMtpRuntime::draft_batch_capacity() : std::numeric_limits<unsigned>::max();
    // The served round drafts step k of all its open lanes as one multi-row launch (STRIX_COHORT_DRAFT_BATCH, bitwise
    // each lane's own chain); a member the batch cannot run declines and drafts alone on its own stream.
    return spec::open_resident_draft_round(members, capacity, spec::DraftPassPacking::balanced,
        [&](auto part, auto& open) {
            const bool prefer_part = spec::cohort_round_prefers_draft_batch(round_batch, full_batches, part.size());
            static_cast<void>(cohort_draft_phase(part, cap, open, stats, prefer_part));
        }, [](const auto& member) { member.runtime->fail_cycle(); });
}
std::vector<HipMtpGreedyCycleResult> hip_mtp_greedy_cohort_finish(std::span<const HipMtpGreedyCohortMember> members,
    std::vector<HipMtpVerifiedTargetRows> verified) {
    require(verified.size()==members.size(),"MTP cohort finish needs one verified window per member");
    std::vector<HipMtpGreedyCycleResult> out(members.size());
    PackedReconcile packed(members,members.size());
    for(std::size_t k=0;k<members.size();++k) {
        const auto& c=members[k];
        if(!verified[k].discarded_slot) packed.defer(k);
        out[k]=c.runtime->finish_cycle(*c.initial,std::move(verified[k]),c.budget,c.eos);
    }
    packed.settle();
    return out;
}
double hip_mtp_take_serve_draft_ms() noexcept {
    const auto ms=serve_draft_ms();
    serve_draft_ms()=0.0;
    return ms;
}
std::vector<HipMtpServeLever> hip_mtp_serve_levers() {
    const auto raw=[](const char* name){const char* v=envcfg::lookup_unrecorded(name);return std::string(v&&*v?v:"unset");};
    const bool interleave=strix::envcfg::flag("STRIX_COHORT_DRAFT_INTERLEAVE", true);
    const bool joint=strix::envcfg::flag("STRIX_MTP_BATCH_JOINT", false);
    const bool resident_runtime=spec::causal_resident_runtime_enabled();
    const auto depth_policy=spec::configured_mtp_depth_policy();
    // The served round's effective batch: STRIX_MTP_DRAFT_BATCH, when set, decides it (draft_batch_enabled).
    const bool round_batch=strix::envcfg::text("STRIX_MTP_DRAFT_BATCH")?strix::envcfg::flag("STRIX_MTP_DRAFT_BATCH", false):
        spec::cohort_round_draft_batch();
    return {
        {"mtp_device_accept","STRIX_MTP_DEVICE_ACCEPT",hip_mtp_device_accept_enabled(),hip_mtp_device_accept_enabled()?"1":"0"},
        {"mtp_continuation",std::string(hip_mtp_continuation_lever.env),hip_mtp_continuation_enabled(),hip_mtp_continuation_enabled()?"1":"0"},
        {"mtp_resident_window",spec::mtp_resident_window_env,spec::mtp_resident_window_enabled(),
            spec::mtp_resident_window_enabled()?"1":"0"},
        {"mtp_window_graph",spec::mtp_window_graph_env,spec::mtp_window_graph_enabled(),
            spec::mtp_window_graph_enabled()?"1":"0"},
        {"resident_draft_runtime","STRIX_SPEC_RESIDENT_RUNTIME",resident_runtime,resident_runtime?"1":"0"},
        {"mtp_depth_policy",spec::mtp_depth_policy_env,depth_policy.fixed(),
            depth_policy.fixed()?"fixed:"+std::to_string(depth_policy.fixed_depth):"adaptive"},
        {"cohort_rows","STRIX_COHORT_ROWS",cohort_budget_rows()!=0U,std::to_string(cohort_budget_rows())},
        {"cohort_max_rows","STRIX_COHORT_MAX_ROWS",cohort_max_rows_override()!=0U,std::to_string(cohort_max_rows_override())},
        {"cohort_step_rows","STRIX_COHORT_STEP_ROWS",envcfg::lookup_unrecorded("STRIX_COHORT_STEP_ROWS")!=nullptr,raw("STRIX_COHORT_STEP_ROWS")},
        {"draft_interleave","STRIX_COHORT_DRAFT_INTERLEAVE",interleave,interleave?"1":"0"},
        {"draft_batch","STRIX_MTP_DRAFT_BATCH",draft_batch_enabled(),draft_batch_enabled()?"1":"0"},
        {"cohort_draft_batch","STRIX_COHORT_DRAFT_BATCH",round_batch,round_batch?"1":"0"},
        {"cohort_draft_batch_split","STRIX_MTP_DRAFT_BATCH_SPLIT",spec::mtp_draft_batch_split(),
            spec::mtp_draft_batch_split()?"1":"0"},
        {"joint_window","STRIX_MTP_BATCH_JOINT",joint || mtp_serve_row_budget_enabled(),joint || mtp_serve_row_budget_enabled()?"1":"0"},
        {"row_budget","STRIX_SERVE_ROW_BUDGET",mtp_serve_row_budget_enabled(),mtp_serve_row_budget_enabled()?"1":"0"},
        {"row_measured","STRIX_SERVE_ROW_MEASURED",mtp_serve_row_budget_enabled() && mtp_serve_row_measured_lanes()!=0U,
            std::string(mtp_serve_row_measured_choice())+" lanes=0x"+[]{char b[16];std::snprintf(b,sizeof b,"%x",mtp_serve_row_measured_lanes());return std::string(b);}()},
        {"row_budget_max_lanes","STRIX_SERVE_ROW_BUDGET_MAX_LANES",mtp_serve_row_budget_enabled(),std::to_string(mtp_serve_row_budget_max_lanes())},
        {"joint_group_lanes","STRIX_SERVE_JOINT_GROUP_LANES",mtp_serve_row_budget_enabled() && mtp_serve_joint_group_lanes(0)!=8U,
            mtp_serve_joint_group_lanes(0)==mtp_serve_joint_group_lanes(1)?std::to_string(mtp_serve_joint_group_lanes(0)):std::string("ab")},
        {"cycle_pack","STRIX_SERVE_CYCLE_PACK",strix::session::serve_cycle_pack_choice(2).on,strix::session::serve_cycle_pack_choice(2).on?"1":"0"},
    };
}
} // namespace strix
