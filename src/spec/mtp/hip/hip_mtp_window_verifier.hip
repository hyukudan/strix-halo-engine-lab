#include "strix/spec/device_accept.hpp"
#include "strix/spec/verify/chained_verify.hpp"
#include "strix/serve/slot_windows.hpp"
#include "../../../device/hip_cost_identity.hpp"
#include "strix/env_flags.hpp"
#include "strix/host_phase_timing.hpp"
#include "strix/spec/mtp/hip_mtp_window_verifier.hpp"
#include "strix/spec/mtp/mtp_window_schedule.hpp"
#include "strix/spec/mtp/mtp_decode_policy.hpp"
#include "strix/spec/mtp/hip_mtp_head_spec.hpp"
#include "strix/spec/mtp/mtp_payload_geometry.hpp"
#include "strix/spec/verify/mtp_target_window_policy.hpp"
#include "strix/spec/mtp/mtp_window_controller.hpp"
#include "strix/spec/mtp/mtp_cost_table_session.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/spec/mtp/hip_mtp_native_validation.hpp"
#include "strix/arithmetic_lineage.hpp"
#include "strix/session_state_memory.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/cohort_small_plan.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_token_sampling.hpp"
#include "strix/dispatch_resources.hpp"
#include <functional>
#include <vector>
#include "strix/hip_token_sampling_device.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <optional>
#include <stdexcept>
#include <utility>
namespace strix {
namespace {
void require(bool value,const char* message){if(!value)throw std::invalid_argument(message);}
// All physically evaluated draft rows, including rows after the first rejection.
// Equality on those later rows is teacher-forced agreement, not prefix acceptance.
void log_verification_rows(std::uint64_t at,std::uint32_t rows,std::uint32_t active,
    std::span<const std::uint32_t> candidates,std::span<const std::uint32_t> selected,
    std::span<const float> probabilities,std::uint32_t accepted,std::span<const std::uint32_t> eos,
    std::uint32_t budget,bool diagnostic=false) {
    static const bool enabled=envcfg::flag("STRIX_MTP_VERIFY_LOG",false);
    if(!enabled)return;
    bool prefix=true;
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto compared=rows==1U?selected.size():static_cast<std::size_t>(active-1U);
    for(std::size_t k=0;k<candidates.size() && k<selected.size() && k<compared;++k) {
        const bool equal=candidates[k]==selected[k];
        const bool terminal=std::find(eos.begin(),eos.end(),selected[k])!=eos.end();
        const bool eligible=k+1U<budget;
        const bool reached=prefix && eligible;
        std::fprintf(stderr,"mtp-verify ns=%llu at=%llu d=%zu rows=%u active=%u budget=%u diagnostic=%u proposal=%u target=%u equal=%u eligible=%u reached=%u accepted=%u greedy_accept=%u eos=%u p=%.9g\n",
            static_cast<unsigned long long>(ns),static_cast<unsigned long long>(at),k+1U,rows,active,budget,diagnostic?1U:0U,
            candidates[k],selected[k],equal?1U:0U,eligible?1U:0U,reached?1U:0U,
            k<accepted?1U:0U,reached && equal && !terminal?1U:0U,terminal?1U:0U,k<probabilities.size()?probabilities[k]:-1.0F);
        prefix=reached && equal && !terminal;
    }
}
void write_position_word(const ExecutionRuntimeResources& resources,std::uint64_t value) {
    for(const auto& allocation:resources.session_state_layout->allocations) {
        if(allocation.component!=SessionStateComponent::position_history) continue;
        require(allocation.storage==SessionStateStorage::host && allocation.bytes>=sizeof(value) &&
            resources.session_state_memory->host_base,"MTP prefix commit requires the host position word");
        std::memcpy(reinterpret_cast<void*>(resources.session_state_memory->host_base+allocation.offset),&value,sizeof(value));
        return;
    }
    throw std::invalid_argument("MTP prefix commit found no position history");
}
bool session_equal(const SerialSessionContext& a,const SerialSessionContext& b) {
    return a.execution_identity==b.execution_identity && a.state_layout_identity==b.state_layout_identity &&
        a.runtime_compatibility_identity==b.runtime_compatibility_identity && a.next_position==b.next_position &&
        a.committed_tokens==b.committed_tokens && a.health==b.health && a.state.valid==b.state.valid &&
        a.state.generations==b.state.generations && a.arithmetic_lineage.history_identity==b.arithmetic_lineage.history_identity &&
        a.arithmetic_lineage.tainted==b.arithmetic_lineage.tainted && a.arithmetic_lineage.intervals==b.arithmetic_lineage.intervals;
}
// STRIX_MTP_REQUEST_RESET=0 keeps the controllers' estimates across requests.
bool mtp_request_reset() noexcept {
    static const bool reset=strix::envcfg::flag("STRIX_MTP_REQUEST_RESET", true);
    return reset;
}
}
bool hip_mtp_survival_controller() noexcept {
    static const bool enabled=[]{const char* v=envcfg::lookup_unrecorded("STRIX_MTP_CONTROLLER");return v && std::string_view(v)=="survival";}();
    return enabled;
}
namespace {
double clamped_logit(double p) {p=std::clamp(p,1e-6,1.0-1e-6);return std::log(p/(1.0-p));}
double sigmoid(double z) {return 1.0/(1.0+std::exp(-std::clamp(z,-30.0,30.0)));}
// P(draft k equals the target's greedy token | drafts 0..k-1 did): a logistic over the draft's own
// probability, its margin over the runner-up and its depth. The draft probability is a softmax over the draft
// vocabulary, not an acceptance rate. Prior weights are fitted offline on full-chain logs (every start
// position drafted to depth 7 on EN/ES/FR/code/agent prompts, Q4 draft, auto vocabulary); the history of
// earlier probabilities added nothing there once depth is known. Online, only the bias adapts to the
// recent workload (SGD on verified drafts, pulled back to the prior).
struct SurvivalCalibrator {
    static constexpr std::size_t width=5;
    // bias, logit p1, log(p1/p2) capped at 12, depth 1, depth >= 2
    static constexpr std::array<double,width> prior{0.1956,1.0131,-0.4434,-0.3505,-0.7112};
    // Acceptance of a draft not made yet, from its depth and the previous draft's probability:
    // bias, logit p(k-1), depth 1, depth >= 2.
    static constexpr std::array<double,4> lookahead{0.3911,0.1133,0.1019,-0.1015};
    double bias=prior[0],rate=0.0,pull=0.0;
    static std::array<double,width> features(std::size_t k,float p1,float p2) {
        const double margin=std::min(12.0,std::log(std::max(static_cast<double>(p1),1e-6)/std::max(static_cast<double>(p2),1e-6)));
        return {1.0,clamped_logit(p1),margin,k==1?1.0:0.0,k>=2?1.0:0.0};
    }
    double probability(std::size_t k,float p1,float p2) const {
        const auto x=features(k,p1,p2);double z=bias;
        for(std::size_t f=1;f<width;++f) z+=prior[f]*x[f];
        return sigmoid(z);
    }
    void update(std::size_t k,float p1,float p2,bool right) {
        if(rate>0.0) bias-=rate*(probability(k,p1,p2)-(right?1.0:0.0)+pull*(bias-prior[0]));
    }
    static double next(std::size_t k,float previous) {
        return sigmoid(lookahead[0]+lookahead[1]*clamped_logit(previous)+(k==1?lookahead[2]:0.0)+(k>=2?lookahead[3]:0.0));
    }
};
}
bool hip_mtp_full_chain_diagnostic() noexcept {
    static const bool enabled=strix::envcfg::flag("STRIX_MTP_DIAG_FULL_CHAIN", false);
    return enabled;
}
struct HipMtpWindowVerifier::Impl {
    struct Owner {
        std::shared_ptr<HipKnownPrefixWindow> window;
        std::array<std::shared_ptr<HipMtpTargetWindowCapture>,4> captures;
        std::uint32_t rows=0;
        std::shared_ptr<void> greedy_partials,greedy_replies;
        std::shared_ptr<HipMtpDeviceAccept> device_accept;
        bool warmed=false; // first window of an owner pays one-time admission and first-touch costs
        bool serial_equivalent=false;
    };
    std::shared_ptr<HipMtpTargetHidden> target;
    std::vector<Owner> owners; // ascending rows
    std::shared_ptr<HipKnownPrefixWindow> window; // largest owner; the checkpoint path has exactly one
    ExecutionRuntimeResources resources;
    std::shared_ptr<const void> resource_owner;
    std::unique_ptr<HipMtpTargetCheckpoint> checkpoint;
    std::uint64_t retained=0,maximum_history_intervals=0;
    bool busy=false,failed=false,bounded=false,prefix=false;
    bool packed_slot_owners=false;
    bool require_width_identity=false;
    spec::MtpVerifyWidthProof width_proof, width_identities;
    // Min-p controller (D-022): owner cost per cycle (draft included), serial cost per emitted token,
    // per-bin acceptance; host logic in MtpMinPWindowController.
    float min_probability=0.0F;
    float depth1_min_probability=0.0F;
    // Candidate rows from `external_first` on were proposed by another source (context n-grams) with
    // their own learned acceptance: used to size the next window, never fed to the draft calibration.
    std::size_t external_first=SIZE_MAX;
    std::vector<double> external;
    bool external_block_pass=false;
    bool timing_independent=false;
    bool block_bound=false;
    HipMtpWindowVerificationPolicy::WindowAgreement agree_window;
    std::vector<float> sampled_logits;
    std::vector<float> transaction_logits;
    struct DeviceAccept {
        HipMtpDeviceAccept* owner = nullptr;
        std::uint64_t epoch = 0;
    };
    spec::MtpContinuationEpochs continuation_epochs;
    std::array<std::shared_ptr<HipMtpDeviceAccept>, 2> continuation_slots;
    std::array<std::shared_ptr<HipMtpCohortAccept>, 2> cohort_accept_banks;
    DeviceAccept arm_device_accept(Owner& owner,HipMtpTargetWindowCapture& capture,
        std::uint64_t position,std::uint32_t pending,std::span<const std::uint32_t> candidates,std::uint32_t rows,
        std::uint32_t budget,std::span<const std::uint32_t> eos,const HipMtpResidentDraft* resident=nullptr) {
        const bool overlap=hip_mtp_continuation_enabled();
        const auto drafts=resident ? rows-1U : candidates.size();
        if((!overlap && !hip_mtp_device_accept_enabled()) || !owner.greedy_replies ||
            !HipMtpDeviceAccept::fits(drafts,eos.size())) return {};
        DeviceAccept accept;
        if(overlap) {
            const auto occupied=[](const auto& slot) { return slot && (slot.use_count()!=1 || !slot->ready_for_reuse()); };
            const auto reservation=continuation_epochs.reserve({occupied(continuation_slots[0]),occupied(continuation_slots[1])});
            if(!reservation.epoch) return {};
            auto& slot=continuation_slots[reservation.slot];
            if(!slot) slot=std::make_shared<HipMtpDeviceAccept>();
            accept={slot.get(),reservation.epoch};
        } else {
            if(!owner.device_accept) owner.device_accept=std::make_shared<HipMtpDeviceAccept>();
            accept={owner.device_accept.get(),0U};
        }
        capture.set_device_acceptance([=](const auto* replies,const auto* control,void* stream) {
            if(resident) accept.owner->enqueue_resident(replies,control,stream,position,pending,resident->tokens,
                rows-1U,rows,budget,eos,accept.epoch);
            else accept.owner->enqueue(replies,control,stream,position,pending,candidates,rows,budget,eos,accept.epoch);
        });
        return accept;
    }
    // The target window already provides checked mapped greedy replies. Its
    // authoritative host keep can commit while the independent packet copies.
    static HipMtpDeviceSeed continue_device_accept(DeviceAccept accept,const Owner& owner,
        std::uint64_t position,std::span<const std::uint32_t> candidates,std::span<const std::uint32_t> selected,
        std::uint32_t active,std::uint32_t budget,std::span<const std::uint32_t> eos,std::uint32_t keep) {
        const auto verified=static_cast<std::uint32_t>(spec::greedy_verified_rows(
            candidates,selected,std::min(active,budget),eos));
        require(verified!=0U,"MTP continuation requires a verified greedy prefix");
        const auto input=selected[verified-1U];
        const spec::DeviceWindowAcceptPlan plan{position+verified,input,verified-1U,
            recur::commit_gdn_slot_prefix(owner.window->deferred_gdn_control(),verified),
            verified==budget || std::find(eos.begin(),eos.end(),input)!=eos.end()};
        auto seed=accept.owner->continuation({plan,accept.epoch,plan.next_position-1U},keep,true);
        if(!seed.packet) {
            seed.collect_feedback();
            return {};
        }
        return seed;
    }
    static void validate_device_accept(const spec::DeviceWindowAcceptPlan& plan,std::uint64_t position,
        std::span<const std::uint32_t> selected,std::uint32_t budget,std::span<const std::uint32_t> eos) {
        const auto n=plan.commit.pending_rows;
        require(n && n<=selected.size() && n<=budget && plan.accepted==n-1U &&
            plan.next_position==position+n && plan.next_input==selected[n-1U] &&
            plan.terminal==(n==budget || std::find(eos.begin(),eos.end(),plan.next_input)!=eos.end()),
            "MTP device acceptance plan disagrees with the verified frontier");
    }
    HipMtpTargetWindowCapture::TransactionSelection transaction_selection(MtpSelectionTransaction& transaction,
        void* stream,std::span<const std::uint32_t> candidates,std::uint32_t rows,std::uint32_t budget,
        std::span<const std::uint32_t> eos) {
        return [this,&transaction,stream,candidates,rows,budget,eos,vocab=target->model().vocab_size](
            std::span<const ExecutionBufferAddress> logits,std::span<const HipGreedyRowsReply> replies) {
            return walk_mtp_selection(candidates,rows,budget,eos,[&](std::size_t r) {
                const auto t0=std::chrono::steady_clock::now();
                struct Timed {MtpSelectionTransaction& t;std::chrono::steady_clock::time_point t0;
                    ~Timed(){t.note_row_ns(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t0).count()));}}
                    timed{transaction,t0};
                if(r<replies.size()) if(const auto known=transaction.select_known(replies[r].token,replies[r].status)) return *known;
                read_hip_logits_row(logits[r],static_cast<std::uint32_t>(vocab),stream,transaction_logits);
                return transaction.select(transaction_logits);
            });
        };
    }
    std::unique_ptr<MtpMinPWindowController> minp;
    std::unique_ptr<MtpDepthWindowController> depth;
    std::unique_ptr<HipTokenSamplerDevice> device_sampler; // sampling-v1 on the GPU (STRIX_SAMPLE_PATH=host: host)
    // Sampled rows: decided in order from row 0 (the token at `first`) until the first row without a
    // draft, a rejection, EOS or `n` rows; later rows are never accepted. Spans must outlive the window.
    HipMtpTargetWindowCapture::RowSelection sampled_selection(std::shared_ptr<TokenSampler> sampler,std::uint64_t first,void* stream,
        std::uint32_t rows,std::uint32_t n,std::span<const TokenDraft> drafts,std::span<const std::uint32_t> eos) {
        sampled_decided=UINT32_MAX;
        return [this,sampler=std::move(sampler),first,stream,rows,n,drafts,eos](
            std::span<const ExecutionBufferAddress> logits,std::span<std::uint32_t> predictions) {
            const auto vocabulary=target->model().vocab_size;
            const bool timed=sample_timing_enabled();
            double readback=0.0;
            const auto start=std::chrono::steady_clock::now();
            std::vector<TokenDecision> decisions;
            if(device_token_sampling_enabled(sampler->policy())) {
                // Every row on the device at once; the stopping rule of TokenSampler::decide_rows on the results.
                if(!device_sampler) device_sampler=std::make_unique<HipTokenSamplerDevice>(static_cast<std::uint32_t>(vocabulary),spec::sampled_window_max_rows);
                std::vector<DeviceSampleRow> device_rows(n);
                for(std::uint32_t r=0;r<n;++r) device_rows[r]={logits[r],first+r,r<drafts.size()?&drafts[r]:nullptr};
                std::vector<TokenDecision> all;
                if(n>1U && n<=spec::sampled_window_max_rows && drafts.size()==n-1U &&
                   eos.size()<=spec::sampled_window_max_stops && !sampler->coupled() &&
                   !sampler->rng_digest() && spec::deferred_bonus_enabled()) {
                    const DeviceSampleWindow batch{{sampler.get(),device_rows},eos};
                    spec::SampledWindowResult result{};
                    device_sampler->decide_windows({&batch,1U},{&result,1U},stream);
                    if(result.keep) {
                        for(std::uint32_t r=0;r+1U<result.keep;++r)
                            all.push_back({drafts[r].token,true,true,false});
                        all.push_back(result.last);
                    }
                }
                if(all.empty()) all=device_sampler->decide(*sampler,device_rows,stream);
                sampler->begin_window();
                for(std::uint32_t r=0;r<all.size();++r) {
                    sampler->force_rejection(all[r],r); // test-only switch; a no-op by default
                    decisions.push_back(all[r]);sampler->count(all[r]);
                    if(!device_rows[r].draft || !all[r].accepted || std::find(eos.begin(),eos.end(),all[r].token)!=eos.end()) break;
                }
            } else decisions=sampler->decide_rows(n,first,drafts,eos,[&](std::uint32_t r) {
                const auto t0=std::chrono::steady_clock::now();
                read_hip_logits_row(logits[r],static_cast<std::uint32_t>(vocabulary),stream,sampled_logits);
                if(timed) readback+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                return std::span<const float>(sampled_logits);});
            if(timed) record_sample_timing(SampleTimingKind::window,rows,readback,
                std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()-readback,
                static_cast<std::uint32_t>(decisions.size()));
            for(std::size_t r=0;r<decisions.size();++r) predictions[r]=decisions[r].token;
            sampled_decided=static_cast<std::uint32_t>(decisions.size());
        };
    }
    // Rows the last sampled selection decided; rows after them keep first-max tokens and are never accepted. The
    // accepted prefix stops there even when a decided row's token equals the next input (a forced rejection).
    std::uint32_t sampled_decided=UINT32_MAX;
    void limit_to_sampled_rows(const std::shared_ptr<TokenSampler>& sampler,std::vector<std::uint32_t>& selected) const {
        if(sampler && sampled_decided<selected.size()) selected.resize(sampled_decided);
    }
    Owner* last=nullptr; // owner of the last prefix window; its stream carries the PLE commit
    // Base session of the serial window being verified; reused so its lineage vector keeps capacity across cycles.
    SerialSessionContext window_base;
    // The previous owner's PLE commit runs on its own stream: wait for it before another owner's window runs.
    void fence_previous_owner(const Owner* next) const {
        if(last && last!=next && hipStreamSynchronize(static_cast<hipStream_t>(last->captures.front()->source_stream()))!=hipSuccess)
            throw std::runtime_error("MTP window owner switch could not complete the previous commit");
    }
    // Commits the accepted prefix of a verified window and rolls the session back past the dropped rows.
    // Legacy selection refusal consumes its row zero. Packed slot windows can also
    // discard the whole tentative suffix and keep the exact previous frontier.
    std::uint32_t commit_window_prefix(Owner* owner,SerialSessionContext& session,const SerialSessionContext& previous,
                                       std::uint32_t rows,std::uint32_t n_keep,bool allow_empty=false,
                                       const GdnRowSpanControl* planned=nullptr) {
        const auto committed=allow_empty?n_keep:std::max(1U,n_keep);
        owner->window->commit_prefix(committed,planned);last=owner;
        if(resources.qsa_committed_pool) resources.qsa_committed_pool->commit(false,previous.next_position+committed);
        if(committed==0U) {
            session=previous;
            write_position_word(resources,session.next_position-1U);
        } else if(committed<rows) {
            const auto dropped=rows-committed;
            session.next_position-=dropped;session.committed_tokens-=dropped;
            const auto& tail=std::as_const(session.arithmetic_lineage.intervals).back(); // read-only: keeps the COW certificate
            session.arithmetic_lineage=prepare_known_window_chunk_lineage(previous.arithmetic_lineage,tail.begin,
                tail.begin+committed,tail.numerical_plan_identity,tail.reduction_plan_identity,tail.state_update_identity);
            write_position_word(resources,session.next_position-1U);
        }
        return committed;
    }
    // Survival controller (STRIX_MTP_CONTROLLER=survival). An option is an owner and its active rows: with
    // STRIX_MTP_ACTIVE_ROWS=1 the R4 owner also verifies 3 active rows and the R8 owner 6 (the rest are
    // padding outside the expert union and acceptance). Costs are separated: per option the cycle time
    // minus the draft chain (verify, commit, reconcile and host work), per draft step, per serial row.
    struct Option {Owner* owner=nullptr;std::uint32_t active=0;std::uint64_t cycles=0,last_used=0,reprobe_after=0;double cost_ms_ema=0.0;bool probing=false;};
    bool survival=false;
    std::vector<Option> options; // ascending active rows
    SurvivalCalibrator calibrator;
    double explore=0.0; // one more draft after a first draft whose calibrated acceptance is below this
    double draft_ms_ema=0.0,serial_row_ms_ema=0.0;std::uint64_t draft_samples=0,serial_rows=0;
    double rho=0.0; // long-run tokens per ms (EMA over cycles): the price of a millisecond in survival_best
    // An option's cost is only sampled when it is chosen, so one slow sample (page faults, a stalled host) could
    // price it out for the rest of the run. An option whose estimate is implausible (above a larger option's, or
    // for the largest one, more than 1.25x the next smaller one scaled by rows) and unused for reprobe_cycles
    // cycles is chosen once more; that sample replaces a higher estimate. A probe that confirms the estimate
    // doubles the option's interval (STRIX_MTP_REPROBE=N cycles, 0 = never).
    std::uint64_t cycle_index=0,reprobe_cycles=64;
    bool price_draft_steps=false,seed_short_prompt_costs=false;
    std::optional<bool> short_prompt_request;
    double chain_ms=0.0;std::uint32_t chain_steps=0; // the current cycle's draft chain (note_draft)
    std::optional<std::chrono::steady_clock::time_point> last_end;
    // Persisted min-p controller costs (cost_table_directory_from_env plus the app's resolved cost_table_configuration; the
    // D-022 controller only; MtpCostTableSession). Controller input only: the costs choose which owner verifies;
    // the table is used only when every owner passes the policy-selection (serial-equivalence) guard.
    // The table is opened at the first decode cycle after the configuration is resolved (cold until then).
    bool cost_tables=false,cost_baseline=false;
    std::shared_ptr<const std::string> cost_configuration;
    std::vector<std::uint32_t> cost_rows; // 1 (serial) and every owner (all admitted), else table off
    std::unique_ptr<MtpCostTableSession> costs;
    // Before every draft decision and verify: resolve the session (greedy, context bucket) for the controller.
    void prepare_costs(const SerialSessionContext& session) {
        if(!cost_tables || minp->seeds_short_prompt_costs()) return;
        if(!costs) {
            if(!cost_configuration || cost_configuration->empty()) return;
            cost_tables=false; // one attempt
            const auto directory=cost_table_directory_resolve(cost_baseline).path;
            if(!directory) return;
            CostTableKey key;
            key.engine=hip_mtp_sidecar_head_spec().cost_engine;
            key.binary=cost_table_executable_identity();
            key.device=strix::device::hip_cost_device_identity();
            key.model=model_content_identity_hex(resources.model_weights->model_content_identity);
            std::string configuration=*cost_configuration+";owners=";
            for(const auto r:cost_rows) configuration+=std::to_string(r)+',';
            configuration+=";min-p="+std::to_string(min_probability)+";cost="+
                (minp->model()==MtpWindowCostEstimate::Model::legacy?"legacy":"robust");
            key.policy=cost_table_policy_identity(configuration);
            if(key.binary.empty() || key.device.empty()) return;
            costs=std::make_unique<MtpCostTableSession>(*directory,std::move(key),cost_table_options_from_env(),cost_rows);
            cost_tables=true;
        }
        costs->prepare(*minp,session.next_position,target->token_sampler()!=nullptr);
    }
    void flush_costs() noexcept {if(costs) costs->flush(*minp);}
    ~Impl() {flush_costs();}
    Impl(std::shared_ptr<HipMtpTargetHidden> t,std::vector<std::shared_ptr<HipKnownPrefixWindow>> w,
         const ExecutionRuntimeResources& r,std::shared_ptr<const void> owner,
         HipMtpWindowVerificationPolicy policy,AllocationGenerationSource& generations)
        :target(std::move(t)),resources(r),resource_owner(std::move(owner)),
         maximum_history_intervals(policy.capture.maximum_history_intervals),bounded(policy.bounded_window_rollback),
         require_width_identity(policy.require_width_identity),width_proof(std::move(policy.width_proof)),
         width_identities(std::move(policy.width_identities)),min_probability(policy.min_probability),
         depth1_min_probability(policy.depth1_min_probability.value_or(policy.min_probability)),
         timing_independent(policy.timing_independent_schedule),agree_window(std::move(policy.agree_window)) {
        require(target && resource_owner && resources.session_state_layout && !w.empty() &&
            resources.session_state_memory==&target->memory_owner()->state() &&
            resources.scratch==&target->memory_owner()->scratch() &&
            resources.model_weights==&target->weights_owner()->binding() &&
            min_probability>=0.0F && min_probability<=1.0F &&
            depth1_min_probability>=0.0F && depth1_min_probability<=1.0F,"MTP window verifier requires actual target owners");
        for(const auto& candidate:w) require(!!candidate,"MTP window verifier requires actual closed all-row target owners");
        std::sort(w.begin(),w.end(),[](const auto& a,const auto& b){return a->logical_rows()<b->logical_rows();});
        for(const auto& candidate:w) {
            require(candidate->output_policy()==KnownWindowOutputPolicy::all_rows &&
                (candidate->logical_rows()==2 || candidate->logical_rows()==4 || candidate->logical_rows()==8),
                "MTP window verifier requires actual closed all-row target owners");
            require(owners.empty() || (owners.back().rows<candidate->logical_rows() && candidate->defers_state() &&
                owners.front().window->defers_state()),"MTP window owners must have distinct rows and prefix acceptance");
            if(target->model().rotary_identity().descriptor().mode()==RotaryMode::yarn)
                require(candidate->policy_selection_admitted(),
                    "YaRN MTP verifier arithmetic is not serial equivalent; refused before mutation");
            if(target->model().rotary_identity().descriptor().mode()==RotaryMode::yarn)
                std::fprintf(stderr,"mtp-window-arms %s\n",candidate->arithmetic_witness().c_str());
            owners.push_back({candidate,{},candidate->logical_rows(),{},{},{},false,candidate->policy_selection_admitted()});
        }
        window=owners.back().window;
        prefix=window->defers_state();
        packed_slot_owners=std::ranges::all_of(owners,[](const auto& owner) {
            return owner.window->supports_empty_slot_commit() && owner.serial_equivalent;
        });
        const bool priced_admitted=prefix && owners.size()>1U && min_probability>0.0F &&
            std::ranges::all_of(owners,[this](const auto& entry){return width_admitted(entry.rows);}) &&
            !timing_independent && !hip_mtp_full_chain_diagnostic();
        price_draft_steps=policy.price_draft_steps && priced_admitted;
        seed_short_prompt_costs=policy.seed_short_prompt_costs && priced_admitted && mtp_request_reset() &&
            owners.front().rows==2U && owners.back().rows<=spec::MtpDraftSchedule::max_depth+1U;
        {
            // STRIX_MTP_WINDOW_COST=legacy: EMA cost estimates without re-probes (the D-022 behaviour before D-042).
            const char* cost=envcfg::lookup_unrecorded("STRIX_MTP_WINDOW_COST");
            const auto model=cost && std::string_view(cost)=="legacy"?MtpWindowCostEstimate::Model::legacy:MtpWindowCostEstimate::Model::robust;
            std::vector<std::uint32_t> rows;for(const auto& o:owners) rows.push_back(o.rows);
            minp=std::make_unique<MtpMinPWindowController>(std::move(rows),min_probability,model,64,timing_independent,price_draft_steps);
            minp->set_depth1_min_probability(depth1_min_probability);
        }
        if(prefix && mtp_depth_controller_enabled() && !timing_independent) {
            require(!target->token_sampler(),"depth MTP controller requires greedy selection");
            std::vector<std::uint32_t> rows;for(const auto& o:owners)rows.push_back(o.rows);
            depth=std::make_unique<MtpDepthWindowController>(std::move(rows),min_probability,mtp_depth_domain_prior());
            depth->set_depth1_min_probability(depth1_min_probability);
        }
        // The survival controller prices options by measured time: never with a timing-independent schedule.
        survival=prefix && hip_mtp_survival_controller() && !timing_independent;
        if(survival) {
            const bool active_rows=strix::env_number<double>("STRIX_MTP_ACTIVE_ROWS",0.0)!=0.0;
            for(auto& o:owners) {
                if(active_rows && (o.rows==4U || o.rows==8U)) options.push_back({&o,o.rows==4U?3U:6U});
                options.push_back({&o,o.rows});
            }
            explore=strix::env_number<double>("STRIX_MTP_EXPLORE",0.0);
            reprobe_cycles=static_cast<std::uint64_t>(std::max(0.0,strix::env_number<double>("STRIX_MTP_REPROBE",64.0)));
            if(strix::env_number<double>("STRIX_MTP_SURVIVAL_ADAPT",1.0)!=0.0) {calibrator.rate=0.01;calibrator.pull=0.01;}
        }
        // Persisted costs: the default min-p controller with measured costs only (no depth/survival controller,
        // no timing-independent schedule, no diagnostics), per-request resets (the default), and every owner admitted
        // as serial-equivalent by the policy-selection guard.
        cost_configuration=policy.cost_table_configuration;
        cost_baseline=policy.cost_table_baseline;
        cost_tables=cost_configuration && prefix && min_probability>0.0F && !timing_independent && !depth && !survival &&
            !price_draft_steps && !hip_mtp_full_chain_diagnostic() && mtp_request_reset();
        if(cost_tables) {
            const auto resolved=cost_table_directory_resolve(cost_baseline);
            static std::atomic<bool> reported{false};
            if(!reported.exchange(true))
                std::fprintf(stderr,"cost-table: directory source=%s%s%s\n",cost_table_source_name(resolved.source),
                    resolved.path?" dir=":"",resolved.path?resolved.path->string().c_str():"");
            cost_tables=resolved.path.has_value();
        }
        if(cost_tables) {
            // Every selectable owner must pass the policy-selection guard, or the verifier declines the table.
            std::vector<std::uint32_t> rows;std::vector<bool> admitted;
            for(const auto& o:owners) {rows.push_back(o.rows);admitted.push_back(o.window->policy_selection_admitted());}
            cost_rows=MtpCostTableSession::seedable_rows(rows,admitted);
            cost_tables=!cost_rows.empty();
        }
        for(std::size_t o=1;o<owners.size();++o) owners[o].window->share_deferred(*owners.front().window);
        // STRIX_WINDOW_ROUTE_LOG=1 (diagnostics, never timed): after each router step of a verify window, the
        // routed expert ids of every row ("route pos=P rows=R row=r layer=L ids=..." on stderr). Synchronizes.
        if(strix::env_number<double>("STRIX_WINDOW_ROUTE_LOG",0.0)!=0.0) for(auto& o:owners) {
            const auto top_k=static_cast<std::size_t>(moe::execution_top_k(target->compiled().moe_expansion,
                target->model().num_experts_per_token, target->model().num_experts));
            o.window->set_window_step_observer([rows=o.rows,top_k](std::size_t,const std::function<ExecutionDispatchContext(std::uint32_t)>& row) {
                const auto first=row(0);
                if(first.op!=SerialOp::moe_route) return;
                require(hipDeviceSynchronize()==hipSuccess,"route log fence");
                for(std::uint32_t r=0;r<rows;++r) {
                    const auto c=row(r);
                    const auto out=resolve_dispatch_write(c,0);
                    std::vector<std::uint32_t> ids(std::min<std::size_t>(top_k,static_cast<std::size_t>(out.bytes/4U)));
                    require(hipMemcpy(ids.data(),reinterpret_cast<const void*>(out.address),ids.size()*4U,hipMemcpyDeviceToHost)==hipSuccess,"route log copy");
                    std::fprintf(stderr,"route pos=%llu rows=%u row=%u layer=%u ids=",static_cast<unsigned long long>(c.position),
                        rows,r,c.layer.value_or(UINT32_MAX));
                    for(std::size_t k=0;k<ids.size();++k) std::fprintf(stderr,k?",%u":"%u",ids[k]);
                    std::fputs(" end\n",stderr);
                }
            });
        }
        const auto reservation=bounded?plan_hip_mtp_target_window_rollback(target->model(),*resources.session_state_layout,0,window->logical_rows(),true).reservation:
            plan_hip_mtp_target_checkpoint(target->model(),*resources.session_state_layout,policy.snapshot_policy);
        const auto checkpoint_payload=prefix?0U:reservation.retained_bytes;
        auto upper=checkpoint_payload;
        for(const auto& o:owners) upper=mtp_native::sum(upper,mtp_native::product(4U,
            mtp_payload::window_capture(target->model(),o.rows,policy.capture.maximum_history_intervals,resources.model_weights->tensors.size())));
        require(policy.total_retained_byte_budget && checkpoint_payload<=policy.checkpoint_retained_byte_budget &&
            upper<=policy.total_retained_byte_budget,"MTP window verification exceeds upfront combined retained reservation");
        // Every row's argmax runs on the window stream right after its head rows and lands in
        // host-mapped memory: one completion per window instead of a selector round trip per
        // row. STRIX_MTP_GREEDY_ROWS=0 keeps the per-row selectors; unset attaches them only to windows with the
        // multi-row head (spec::mtp_greedy_rows_mode), the others keep the per-row selectors (same tokens).
        const auto greedy_mode=strix::spec::mtp_greedy_rows_mode(envcfg::lookup_unrecorded("STRIX_MTP_GREEDY_ROWS"));
        for(auto& o:owners) {
            const bool head_rows=o.window->greedy_rows_available();
            require(!strix::spec::mtp_greedy_rows_refused(greedy_mode,head_rows),
                "MTP greedy window rows requested (STRIX_MTP_GREEDY_ROWS) without the multi-row head");
            if(!strix::spec::mtp_greedy_rows_attach(greedy_mode,head_rows)) {
                static bool announced=false;
                if(greedy_mode==strix::spec::MtpGreedyRows::automatic && !announced) {
                    announced=true;
                    std::fprintf(stderr,"mtp greedy window rows: per-row selectors (the target head has no multi-row form; "
                        "same tokens)\n");
                }
                continue;
            }
            const auto vocab=static_cast<std::uint32_t>(target->model().vocab_size);
            const auto bytes=hip_greedy_rows_scratch_bytes(o.rows,vocab);
            void* partials=nullptr;void* replies=nullptr;
            require(hipMalloc(&partials,bytes)==hipSuccess,"MTP greedy rows scratch");
            o.greedy_partials=std::shared_ptr<void>(partials,[](void* p){(void)hipFree(p);});
            require(hipHostMalloc(&replies,sizeof(HipGreedyRowsReply)*o.rows,hipHostMallocMapped|hipHostMallocCoherent)==hipSuccess,
                "MTP greedy rows replies");
            o.greedy_replies=std::shared_ptr<void>(replies,[](void* p){(void)hipHostFree(p);});
            ExecutionBufferAddress view{};view.address=reinterpret_cast<std::uintptr_t>(partials);view.bytes=bytes;
            o.window->attach_greedy_rows(view,static_cast<HipGreedyRowsReply*>(replies));
            // The positive receipt beside the per-row one above: the selector this process verifies with (CLI and every
            // served route print the same line once).
            static std::atomic<bool> attached_announced{false};
            if(!attached_announced.exchange(true)) {
                std::fprintf(stderr,"mtp greedy window rows: device multi-row argmax (host-mapped replies; "
                    "STRIX_MTP_GREEDY_ROWS=0 restores the per-row selectors, same tokens)\n");
            }
        }
        for(auto& o:owners) for(auto& capture:o.captures) {
            capture=o.window->prepare_mtp_target_capture(policy.capture);
            target->validate_window_capture(*capture);
            retained=mtp_native::sum(retained,capture->retained_payload_bytes());
        }
        // Completed serial metadata admits capture, but bounded rollback belongs
        // to the actual known-window producer queue and its retained owner.
        // Full snapshots retain the original serial-target queue contract.
        if(prefix) return; // deferred GDN + PLE snapshots replace the state checkpoint
        const auto& captures=owners.back().captures;
        const auto checkpoint_stream=bounded?captures.front()->source_stream():target->stream();
        const std::shared_ptr<const void> checkpoint_stream_owner=bounded?
            std::shared_ptr<const void>(window):std::shared_ptr<const void>(target);
        checkpoint=std::make_unique<HipMtpTargetCheckpoint>(target->model(),target->compiled(),*resources.session_state_layout,
            target->memory_owner(),target->weights_owner(),target->allocator(),static_cast<hipStream_t>(checkpoint_stream),
            checkpoint_stream_owner,target->guard(),policy.snapshot_policy,policy.checkpoint_retained_byte_budget,generations,
            bounded?captures.front():std::shared_ptr<const HipMtpTargetWindowCapture>{},resources.qsa_committed_pool);
        retained=mtp_native::sum(retained,checkpoint->reserved_bytes());
        require(retained<=policy.total_retained_byte_budget,"MTP actual verification pools exceed admitted reservation");
    }
    // Survival controller. Calibrated acceptance of each draft so far.
    std::vector<double> survival_acceptance(std::span<const float> p,std::span<const float> p2) const {
        std::vector<double> out(p.size());
        for(std::size_t k=0;k<p.size();++k)
            out[k]=k>=external_first && k-external_first<external.size() ? external[k-external_first] :
                calibrator.probability(k,p[k],k<p2.size()?p2[k]:0.0F);
        return out;
    }
    // Unmeasured options are priced just under the cheapest measured one, so each is tried.
    double option_cost(const Option& o) const {
        if(o.cycles) return o.cost_ms_ema;
        const Option* cheapest=nullptr;
        for(const auto& m:options) if(m.cycles && (!cheapest || m.cost_ms_ema<cheapest->cost_ms_ema)) cheapest=&m;
        return cheapest?0.9*cheapest->cost_ms_ema:1.0;
    }
    // Best option for drafts with acceptance P (n=P.size() drafts paid): E[N] = 1 + sum_j prod_{i<j} P_i over
    // the option's active rows against C = option cost + n draft steps. The value is E[N] - rho*C, rho the
    // long-run rate (a cycle is worth its tokens minus the tokens its time would earn at that rate), or
    // E[N]/C before the first cycle. Serial target steps earn one token per serial row cost.
    // Returns the option (nullptr = serial) and its value.
    template<class Fits> std::pair<Option*,double> survival_best(std::span<const double> P,Fits fits) {
        std::vector<double> expected(P.size()+1U,1.0);double run=1.0;
        for(std::size_t j=0;j<P.size();++j) {run*=P[j];expected[j+1U]=expected[j]+run;}
        const double drafts=draft_samples?draft_ms_ema*static_cast<double>(P.size()):0.0;
        const auto value=[&](double tokens,double ms){return rho>0.0?tokens-rho*ms:tokens/ms;};
        Option* best=nullptr;double best_value=serial_rows?value(expected.back(),serial_row_ms_ema*expected.back()+drafts):0.0;
        for(auto& o:options) {
            if(!fits(o)) continue;
            const auto v=value(expected[std::min<std::size_t>(o.active-1U,P.size())],option_cost(o)+drafts);
            if(v>best_value || (!best && !serial_rows)) {best=&o;best_value=v;}
        }
        return {best,best_value};
    }
    // Keep drafting while some longer chain (future drafts at the lookahead acceptance) has a better best
    // option than the drafts so far; after a weak first draft, one exploration step regardless.
    spec::MtpDraftSchedule draft_schedule(std::uint32_t max_draft_steps) const {
        if (depth) return {};
        if (!survival) return minp ? minp->draft_schedule(max_draft_steps) : spec::MtpDraftSchedule{};
        spec::MtpDraftSchedule plan;
        if (options.size() > plan.max_depth || owners.back().rows - 1U > plan.max_depth) return plan;
        plan.kind = spec::MtpDraftSchedule::Kind::survival;
        plan.horizon = owners.back().rows - 1U;
        plan.serial = serial_rows ? serial_row_ms_ema : 0.0;
        plan.draft = draft_samples ? draft_ms_ema : 0.0;
        plan.rho = rho;
        plan.explore = explore;
        plan.bias = calibrator.bias;
        for (const auto& option : options)
            plan.owners[plan.count++] = {option_cost(option), option.active, false};
        return plan;
    }
    bool survival_keep(std::span<const float> p,std::span<const float> p2) {
        if(p.empty()) return true;
        auto P=survival_acceptance(p,p2);
        const auto any=[](const Option&){return true;};
        const auto now=survival_best(P,any).second;
        const auto next=SurvivalCalibrator::next(p.size(),p.back());
        for(std::size_t m=p.size();m<owners.back().rows-1U;++m) {
            P.push_back(next);
            if(survival_best(P,any).second>now) return true;
        }
        return p.size()==1U && P.front()<explore;
    }
    bool implausible(const Option& o) const {
        const Option* smaller=nullptr;
        for(const auto& m:options) {
            if(!m.cycles || &m==&o) continue;
            if(m.active>o.active && m.cost_ms_ema<o.cost_ms_ema) return true;
            if(m.active<o.active && (!smaller || m.active>smaller->active)) smaller=&m;
        }
        const bool largest=std::none_of(options.begin(),options.end(),[&](const Option& m){return m.cycles && m.active>o.active;});
        return largest && smaller && o.cost_ms_ema>1.25*smaller->cost_ms_ema*o.active/smaller->active;
    }
    template<class Fits> Option* survival_choose(std::span<const float> p,std::span<const float> p2,std::size_t candidates,Fits fits) {
        ++cycle_index;
        const auto use=[&](Option* o){if(o) o->last_used=cycle_index;return o;};
        // Options never measured and holding the drafts are tried first, largest first.
        for(auto o=options.rbegin();o!=options.rend();++o) if(!o->cycles && o->active<=candidates+1U && fits(*o)) return use(&*o);
        if(reprobe_cycles) for(auto o=options.rbegin();o!=options.rend();++o)
            if(o->cycles && cycle_index-o->last_used>std::max(o->reprobe_after,reprobe_cycles) && implausible(*o) && fits(*o)) {
                o->probing=true;return use(&*o);}
        return use(survival_best(survival_acceptance(p,p2),fits).first);
    }
    void survival_calibrate(std::span<const float> p,std::span<const float> p2,std::size_t accepted_drafts,std::size_t verified_rows) {
        for(std::size_t j=0;j<p.size() && j<verified_rows && j<=accepted_drafts;++j)
            if(j<external_first || j-external_first>=external.size())
                calibrator.update(j,p[j],j<p2.size()?p2[j]:0.0F,j<accepted_drafts);
    }
    void survival_observe(Option* option,std::size_t emitted) {
        const auto now=std::chrono::steady_clock::now();
        if(last_end && emitted) {
            const auto ms=std::chrono::duration<double,std::milli>(now-*last_end).count();
            static const bool log_cycles=envcfg::lookup_unrecorded("STRIX_CYCLE_LOG")!=nullptr;
            if(log_cycles) std::fprintf(stderr,"cycle rows=%u emitted=%zu ms=%.2f draft_ms=%.2f drafts=%u\n",
                option?option->active:1U,emitted,ms,chain_ms,chain_steps);
            constexpr double alpha=0.25;
            auto update=[&](double& ema,std::uint64_t& count,double value){
                ema=count?ema+alpha*(std::min(value,2.0*ema)-ema):value;++count;};
            if(chain_steps) update(draft_ms_ema,draft_samples,chain_ms/chain_steps);
            const auto rate=static_cast<double>(emitted)/std::max(ms,1e-3);
            rho=rho>0.0?rho+0.1*(rate-rho):rate;
            const auto rest=std::max(ms-chain_ms,0.0);
            if(option) {
                // An owner's first window pays one-time admission and first touch: not a cost sample.
                if(option->owner->warmed) {
                    if(option->probing) {
                        option->reprobe_after=rest<0.9*option->cost_ms_ema?reprobe_cycles:2U*std::max(option->reprobe_after,reprobe_cycles);
                        option->cost_ms_ema=std::min(option->cost_ms_ema,rest);++option->cycles;
                    }
                    else update(option->cost_ms_ema,option->cycles,rest);
                }
                option->owner->warmed=true;option->probing=false;
            } else update(serial_row_ms_ema,serial_rows,rest/static_cast<double>(emitted));
        }
        last_end=now;chain_ms=0.0;chain_steps=0;
    }
    // nullptr = serial target steps.
    template<class Fits> Owner* choose(std::span<const float> p,std::size_t candidates,Fits fits) {
        std::array<std::uint8_t,8> mask{};
        for(std::size_t o=0;o<owners.size();++o) mask[o]=fits(owners[o])?1U:0U;
        const auto admitted=std::span<const std::uint8_t>(mask.data(),owners.size());
        const auto chosen=depth?depth->choose(p,candidates,admitted):minp->choose(p,candidates,admitted,chain_steps?chain_ms:0.0);
        return chosen==MtpMinPWindowController::serial?nullptr:&owners[chosen];
    }
    // A cohort cycle is not a sample of any owner's cost; the next cycle measures from here.
    void skip_sample() {
        last_end=std::chrono::steady_clock::now();
        if(price_draft_steps || minp->seeds_short_prompt_costs()) {chain_steps=0;chain_ms=0.0;}
    }
    Owner* owner_of(std::uint32_t rows) {for(auto& o:owners) if(o.rows==rows) return &o;return nullptr;}
    std::string_view width_identity(std::uint32_t rows) const noexcept {
        if(rows==4U) return width_identities[0];
        if(rows==8U) return width_identities[1];
        return {};
    }
    bool width_admitted(std::uint32_t rows) const noexcept {
        return !require_width_identity || spec::mtp_verify_width_admitted(rows,width_identity(rows),width_proof);
    }
    bool fits(const SerialSessionContext& session,const Owner& o,std::size_t candidates,std::uint32_t budget) const {
        return fits_rows(session,o,budget) && strix::mtp_window_candidates_fit(prefix,min_probability,candidates,o.rows);
    }
    // A cohort window is a prefix window whatever min_probability is (mtp_cohort_candidates_fit): forward_cohort pads
    // its inputs past the candidates and the prefix commit rewinds every unkept row.
    bool fits_cohort(const SerialSessionContext& session,const Owner& o,std::size_t candidates,std::uint32_t budget) const {
        return strix::mtp_cohort_candidates_fit(prefix,candidates) && fits_rows(session,o,budget);
    }
    // Width identity, budget, context room and lineage history of one owner (fits / fits_cohort).
    bool fits_rows(const SerialSessionContext& session,const Owner& o,std::uint32_t budget) const {
        if(!width_admitted(o.rows)) return false;
        const auto capacity=std::min(resources.session_state_layout->context_tokens,target->model().effective_max_positions());
        if(session.next_position>=capacity) return false;
        // Capture::begin needs a valid lineage: a window never starts an empty session.
        const bool history=!session.arithmetic_lineage.intervals.empty() && session.arithmetic_lineage.intervals.size()<maximum_history_intervals;
        return budget>=o.rows && capacity-session.next_position>=o.rows && history;
    }
    // Wall time between consecutive verified cycles, attributed to this cycle's choice.
    void observe(Owner* owner,std::size_t emitted) {
        const auto now=std::chrono::steady_clock::now();
        static const bool log_cycles=envcfg::lookup_unrecorded("STRIX_CYCLE_LOG")!=nullptr;
        if(log_cycles && emitted) {
            // Per window (diagnostics): rows, emitted tokens, wall ms (-1 = first cycle, untimed), draft steps, the
            // controller's cost in use for this option before this sample, its own samples, live table priors.
            const auto stats=minp->owner_stats();
            const auto& st=stats.at(owner?static_cast<std::size_t>(owner-owners.data())+1U:0U);
            std::fprintf(stderr,"cycle rows=%u emitted=%zu ms=%.2f draft=%u est=%.2f local=%llu priors=%zu\n",owner?owner->rows:1U,
                emitted,last_end?std::chrono::duration<double,std::milli>(now-*last_end).count():-1.0,chain_steps,st.cycle_ms,
                static_cast<unsigned long long>(st.cycles),minp->active_priors());
        }
        if(last_end && emitted) {
            const auto ms=std::chrono::duration<double,std::milli>(now-*last_end).count();
            minp->observe(owner?static_cast<std::size_t>(owner-owners.data()):MtpMinPWindowController::serial,emitted,ms,
                chain_steps,chain_steps?chain_ms:0.0);
            if(depth)depth->observe(owner?static_cast<std::size_t>(owner-owners.data()):MtpDepthWindowController::serial,emitted,ms);
        }
        last_end=now;
        if(price_draft_steps || minp->seeds_short_prompt_costs()) {chain_steps=0;chain_ms=0.0;}
    }
};
HipMtpWindowVerifier::HipMtpWindowVerifier(std::shared_ptr<HipMtpTargetHidden> target,
    std::shared_ptr<HipKnownPrefixWindow> window,const ExecutionRuntimeResources& resources,
    std::shared_ptr<const void> owner,HipMtpWindowVerificationPolicy policy,AllocationGenerationSource& generations)
    :HipMtpWindowVerifier(std::move(target),std::vector<std::shared_ptr<HipKnownPrefixWindow>>{std::move(window)},
        resources,std::move(owner),policy,generations){}
HipMtpWindowVerifier::HipMtpWindowVerifier(std::shared_ptr<HipMtpTargetHidden> target,
    std::vector<std::shared_ptr<HipKnownPrefixWindow>> windows,const ExecutionRuntimeResources& resources,
    std::shared_ptr<const void> owner,HipMtpWindowVerificationPolicy policy,AllocationGenerationSource& generations)
    :impl_(std::make_unique<Impl>(std::move(target),std::move(windows),resources,std::move(owner),policy,generations)){}
HipMtpWindowVerifier::~HipMtpWindowVerifier()=default;
std::shared_ptr<HipMtpTargetHidden> HipMtpWindowVerifier::target_owner() const noexcept {return impl_->target;}
std::shared_ptr<HipKnownPrefixWindow> HipMtpWindowVerifier::window_owner() const noexcept {return impl_->window;}
std::vector<std::shared_ptr<HipKnownPrefixWindow>> HipMtpWindowVerifier::window_owners() const {
    std::vector<std::shared_ptr<HipKnownPrefixWindow>> out;for(const auto& o:impl_->owners)out.push_back(o.window);return out;
}
std::vector<HipMtpWindowOwnerStats> HipMtpWindowVerifier::owner_stats() const {
    std::vector<HipMtpWindowOwnerStats> out;
    for(const auto& o:impl_->minp->owner_stats()) out.push_back({o.rows,o.cycles,o.cycle_ms,o.probes});
    return out;
}
bool HipMtpWindowVerifier::robust_cost_model() const noexcept {return impl_->depth || impl_->minp->model()==MtpWindowCostEstimate::Model::robust;}
std::uint32_t HipMtpWindowVerifier::logical_rows() const noexcept {return impl_->window->logical_rows();}
std::uint32_t HipMtpWindowVerifier::max_admitted_rows() const noexcept {
    for(auto o=impl_->owners.rbegin();o!=impl_->owners.rend();++o)
        if(impl_->width_admitted(o->rows)) return o->rows;
    return 1U;
}
bool HipMtpWindowVerifier::supports_chained_verify() const noexcept {
    return impl_->prefix && !impl_->window->requires_window_verification();
}
std::string_view HipMtpWindowVerifier::verify_width_identity(std::uint32_t rows) const noexcept {
    return impl_->width_identity(rows);
}
void HipMtpWindowVerifier::prepare_admission(const SerialSessionContext& session) {
    // STRIX_WINDOW_SETUP_PREFLIGHT=0 leaves each owner's admission to its first window.
    static const bool enabled=strix::envcfg::flag("STRIX_WINDOW_SETUP_PREFLIGHT", true);
    auto& i=*impl_;
    if(!enabled || i.busy || failed()) return;
    const auto capacity=std::min(i.resources.session_state_layout->context_tokens,i.target->model().effective_max_positions());
    for(auto& o:i.owners) {
        if(!i.width_admitted(o.rows) || session.next_position+o.rows>capacity) continue;
        const std::vector<std::uint32_t> tokens(o.rows,0U);
        o.window->preflight_admission(session,tokens);
    }
}
std::uint32_t HipMtpWindowVerifier::cohort_rows(const SerialSessionContext& session,std::span<const std::uint32_t> candidates,
    std::span<const float> probabilities,std::uint32_t budget) const {
    const auto& i=*impl_;
    if(!i.prefix || i.busy || failed() || candidates.empty()) return 0U;
    std::uint32_t want=2U;
    if(i.min_probability>0.0F && probabilities.size()==candidates.size()) {
        std::uint32_t lead=1U;
        while(lead-1U<probabilities.size() &&
              probabilities[lead-1U]>=(lead-1U==0U?i.depth1_min_probability:i.min_probability)) ++lead;
        want=std::max(want,lead);
    } else want=std::max<std::uint32_t>(want,static_cast<std::uint32_t>(candidates.size())+1U);
    for(const auto& o:i.owners) if(o.rows>=want && i.fits(session,o,candidates.size(),budget)) return o.rows;
    for(auto o=i.owners.rbegin();o!=i.owners.rend();++o) if(i.fits(session,*o,candidates.size(),budget)) return o->rows;
    return 0U;
}
bool HipMtpWindowVerifier::cohort_fits(const SerialSessionContext& session,std::uint32_t rows,std::size_t candidates,
    std::uint32_t budget) const {
    auto& i=*impl_;
    const auto* owner=i.owner_of(rows);
    return i.prefix && !i.busy && !failed() && owner && i.fits_cohort(session,*owner,candidates,budget);
}
bool HipMtpWindowVerifier::cohort_prefix_fits(const SerialSessionContext& session,std::uint32_t rows,std::uint32_t active,
    std::uint32_t budget) const {
    auto& i=*impl_;
    // Sampled lanes too: their rows are decided positionally (sampled_selection over the active prefix), so a
    // serial-equivalent owner gives every active row its serial logits whatever the padding rows hold.
    if(active==0U || active>rows) return false;
    const auto* owner=i.owner_of(rows);
    return i.prefix && !i.busy && !failed() && owner && owner->serial_equivalent && i.fits(session,*owner,rows-1U,budget);
}
bool HipMtpWindowVerifier::cohort_slot_fits(const SerialSessionContext& session,std::uint32_t rows,
    std::uint32_t budget) const {
    const auto& i=*impl_;
    return i.packed_slot_owners && !i.target->token_sampler() && rows!=0U &&
        cohort_fits(session,rows,rows-1U,budget);
}
std::shared_ptr<HipKnownPrefixWindow> HipMtpWindowVerifier::owner_with_rows(std::uint32_t rows) const {
    auto* owner=impl_->owner_of(rows);
    return owner && impl_->width_admitted(rows)?owner->window:nullptr;
}
std::vector<HipMtpVerifiedTargetRows> HipMtpWindowVerifier::verify_cohort(std::span<const HipMtpCohortVerifyRequest> requests,
    HipKnownPrefixWindow& primary) {
    HipKnownPrefixWindow* const primaries[]={&primary};
    const std::size_t chunks[]={requests.size()};
    return verify_cohort(requests,primaries,chunks);
}
// One cohort verification between its window and its commit (forward_cohort / commit_cohort).
class HipMtpWindowVerifier::CohortPass {
public:
    struct Prepared {
        Impl* impl=nullptr;Impl::Owner* owner=nullptr;
        std::vector<std::uint32_t> inputs;
        SerialSessionContext previous;
        std::shared_ptr<HipMtpTargetWindowCapture> capture;
        Impl::DeviceAccept accept;
        const spec::DeviceWindowAcceptPlan* plan=nullptr;
        std::uint32_t pending=0;
        bool greedy=false;
    };
    explicit CohortPass(std::span<const HipMtpCohortVerifyRequest> q):requests(q),prepared(q.size()) {}
    CohortPass(const CohortPass&)=delete;
    CohortPass& operator=(const CohortPass&)=delete;
    ~CohortPass() {
        if(cohort_accept) cohort_accept->cancel();
        if(pending) try {fail();} catch(...) {} // released before its commit
        // The selections borrow the requests' spans: never leave them attached past the pass.
        for(auto& x:prepared) if(x.capture) {
            x.capture->set_row_selection({});x.capture->set_transaction_selection({});x.capture->set_device_acceptance({});
        }
        for(const auto& q:requests) if(q.transaction) q.transaction->discard();
    }
    // Every member of a failed pass: as an exception inside verify_cohort.
    void fail() {
        pending=false;
        for(std::size_t a=0;a<requests.size();++a) {
            auto& i=*prepared[a].impl;i.failed=true;i.busy=false;
        if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->cancel();
            auto& session=*requests[a].session;
            if(attempted || session.health==SerialSessionHealth::poisoned){
                session.health=SerialSessionHealth::poisoned;session.arithmetic_lineage.tainted=true;
                i.target->guard()->recover_or_fail_stop();
            }
        }
    }
    std::span<const HipMtpCohortVerifyRequest> requests;
    std::shared_ptr<HipMtpCohortAccept> cohort_accept;
    std::vector<Prepared> prepared;
    std::vector<HipMtpTargetWindowExecution> natives;
    std::vector<std::shared_ptr<const HipMtpTargetWindowBatch>> provisional;
    std::vector<std::vector<std::uint32_t>> selected;
    bool attempted=false,pending=false;
};
std::vector<HipMtpVerifiedTargetRows> HipMtpWindowVerifier::verify_cohort(std::span<const HipMtpCohortVerifyRequest> requests,
    std::span<HipKnownPrefixWindow* const> primaries,std::span<const std::size_t> chunks) {
    require(requests.size()>=2U,"MTP cohort verification requires two or more sessions");
    auto pass=forward_cohort(requests,primaries,chunks);
    std::vector<std::uint32_t> keep(requests.size());
    for(std::size_t a=0;a<requests.size();++a) {
        const auto& q=requests[a];
        keep[a] = q.transaction ? static_cast<std::uint32_t>(pass->provisional[a]->selection_prefix()->decided_rows)
            : pass->prepared[a].plan ? pass->prepared[a].plan->commit.pending_rows
            : std::max(1U, static_cast<std::uint32_t>(spec::greedy_verified_rows(
                q.candidates, pass->selected[a], std::min(q.rows, q.budget), q.eos)));
    }
    return commit_cohort(std::move(pass),keep);
}
std::span<const std::uint32_t> HipMtpWindowVerifier::selected(const CohortPass& pass,std::size_t request) {
    require(pass.pending && request<pass.selected.size(),"MTP cohort selection outside a pending pass");
    return pass.selected[request];
}
std::optional<std::string> HipMtpWindowVerifier::selection_failure(const CohortPass& pass,std::size_t request) {
    require(pass.pending && request<pass.provisional.size(),"MTP cohort selection outside a pending pass");
    const auto* prefix=pass.provisional[request]?pass.provisional[request]->selection_prefix():nullptr;
    return prefix?prefix->selection_failure:std::nullopt;
}
std::shared_ptr<HipMtpWindowVerifier::CohortPass> HipMtpWindowVerifier::forward_cohort(
    std::span<const HipMtpCohortVerifyRequest> requests,std::span<HipKnownPrefixWindow* const> primaries,
    std::span<const std::size_t> chunks,std::span<const std::size_t> chunks_per_pass,bool tiled_wide) {
    require(!requests.empty(),"MTP cohort verification requires a session");
    require(primaries.size()==chunks.size(),"MTP cohort verification needs one primary entry per chunk");
    const auto passes=chunks_per_pass.empty()?std::vector<serve::CohortChunkPass>{}
        :serve::plan_cohort_chunk_passes(chunks,chunks_per_pass,requests.size());
    auto pass=std::make_shared<CohortPass>(requests);
    auto& prepared=pass->prepared;
    const auto active_rows=[](const auto& q) {
        return q.active_rows?q.active_rows:(q.slot_rows?q.slot_rows:q.rows);
    };
    // A partitioned pass finishes each subset before later heads run.
    const bool batch_candidate=hip_mtp_cohort_accept_enabled() && hip_mtp_continuation_enabled() &&
        passes.size()<=1U && HipMtpCohortAccept::fits(requests.size());
    std::vector<HipKnownPrefixCohortMember> members(requests.size());
    if(std::any_of(requests.begin(),requests.end(),[](const auto& q){return q.transaction!=nullptr;}))
        for(const auto* primary:primaries)require(!primary || primary->policy_selection_admitted(),"MTP cohort primary arithmetic is not serial equivalent");
    for(std::size_t a=0;a<requests.size();++a) {
        const auto& q=requests[a];
        require(q.verifier && q.session && q.initial,"MTP cohort verification request is incomplete");
        auto& i=*q.verifier->impl_;
        for(std::size_t b=0;b<a;++b)require(requests[b].verifier!=q.verifier && requests[b].session!=q.session,
            "MTP cohort verification requires distinct sessions");
        const auto& session=*q.session;const auto& initial=*q.initial;
        require(i.prefix && !i.busy && !q.verifier->failed() && q.budget && initial.valid() &&
            initial.source_position()+1==session.next_position && session_equal(initial.committed_session(),session),
            "MTP cohort verifier requires exact idle committed prefix-owner frontiers");
        const auto vocabulary=i.target->model().vocab_size;
        for(auto token:q.candidates)require(token<vocabulary,"MTP target candidate outside vocabulary");
        for(auto token:q.eos)require(token<vocabulary,"MTP target EOS outside vocabulary");
        require(q.candidates.size()<i.window->logical_rows(),"MTP verifier admits only one closed window per cycle");
        const auto sampler=i.target->token_sampler();
        auto* owner=i.owner_of(q.rows);
        // A sampled or policy-selected lane trims its expert union only to two or more active rows of a serial-
        // equivalent owner (cohort_prefix_fits); a plain greedy row (cohort_plain_lane_shares_pass) may keep one.
        require(strix::mtp_cohort_active_rows_admitted(q.active_rows,q.rows,sampler || q.transaction,
            owner && owner->serial_equivalent),
            "MTP cohort active row prefix of a sampled or policy-selected lane requires a serial-equivalent owner");
        require(sampler?q.drafts.size()==q.candidates.size():q.drafts.empty(),"MTP sampled verification needs one draft distribution per candidate");
        for(std::size_t k=0;k<q.drafts.size();++k)
            require(q.drafts[k].token==q.candidates[k] && q.drafts[k].position==session.next_position+1U+k,
                "MTP sampled draft does not match its candidate");
        const auto pending=initial.predicted_token();
        require(std::find(q.eos.begin(),q.eos.end(),pending)==q.eos.end(),"MTP cohort session has an EOS pending token");
        // An empty joint draft uses R2 as one real target row plus padding.
        // Nothing after row zero is accepted; the normal prefix commit restores
        // the complete request state exactly as for any rejected draft.
        const bool fits=q.slot_rows!=0U
            ? !q.transaction && q.slot_rows==q.candidates.size()+1U && q.slot_rows<=q.rows &&
                q.verifier->cohort_slot_fits(session,q.rows,q.budget)
            : q.active_rows && tiled_wide
                ? q.active_rows==q.candidates.size()+1U && q.verifier->cohort_prefix_fits(session,q.rows,q.active_rows,q.budget)
                : owner && i.fits_cohort(session,*owner,std::max<std::size_t>(1U,q.candidates.size()),q.budget);
        require(fits,"MTP cohort session owner does not fit");
        auto& p=prepared[a];p.impl=&i;p.owner=owner;
        for(const auto& pool:owner->captures)if(pool->ready_for_reuse()){p.capture=pool;break;}
        require(!!p.capture,"MTP window capture pools are retained by previous batch readers");
        i.target->validate_window_capture(*p.capture);
        p.inputs.reserve(q.rows);p.inputs.push_back(pending);
        for(std::uint32_t r=1;r<q.rows;++r) p.inputs.push_back(q.candidates.empty()?pending:
            q.candidates[std::min<std::size_t>(r-1U,q.candidates.size()-1U)]);
        members[a]={owner->window.get(),q.session,p.inputs,p.capture,q.active_rows};
        if(q.transaction) {
            require(!sampler && q.verifier->policy_selection_admitted(),"MTP cohort policy route is not serial equivalent");
            q.transaction->reset();q.transaction->expect(q.candidates);
            p.capture->set_transaction_selection(i.transaction_selection(*q.transaction,p.capture->source_stream(),q.candidates,q.rows,
                q.selection_rows?std::min(q.selection_rows,q.budget):q.budget,q.eos),q.transaction->supports_known_argmax());
        }
        // Rows past the active prefix are padding (outside the expert union) and never decided; the decisions are
        // positional (first + row), as the single-request verify's.
        const auto active=active_rows(q);
        const bool fixed_sample=i.block_bound && sampler && !sampler->coupled() && i.prefix;
        if(sampler) p.capture->set_row_selection(i.sampled_selection(sampler,session.next_position+1U,p.capture->source_stream(),
            active,fixed_sample?std::min({active,q.budget,static_cast<std::uint32_t>(q.drafts.size()+1U)}):std::min(active,q.budget),
            fixed_sample?q.drafts.first(std::min<std::size_t>(active-1U,q.drafts.size())):q.drafts,q.eos));
        p.greedy=!sampler && !q.transaction;
        p.pending=pending;
        if(p.greedy && !batch_candidate)
            p.accept=i.arm_device_accept(*owner,*p.capture,session.next_position,pending,q.candidates,
                active,q.budget,q.eos);
    }
    bool batch_accept=batch_candidate;
    if(batch_accept) {
        for(std::size_t a=0;a<requests.size();++a) {
            const auto& q=requests[a];const auto& p=prepared[a];
            batch_accept &= p.greedy && p.owner->greedy_replies && active_rows(q)<=hip_greedy_rows_max &&
                HipMtpDeviceAccept::fits(q.candidates.size(),q.eos.size()) &&
                p.capture->source_stream()==prepared.front().capture->source_stream();
        }
    }
    if(batch_accept) {
        auto& banks=prepared.front().impl->cohort_accept_banks;
        const auto free=std::find_if(banks.begin(),banks.end(),[](const auto& bank) {
            return bank.use_count()<=1;
        });
        batch_accept=free!=banks.end();
        if(batch_accept) {
            if(!*free) *free=std::make_shared<HipMtpCohortAccept>();
            (*free)->begin(requests.size(),prepared.front().capture->source_stream());
            pass->cohort_accept=*free;
        }
    }
    for(std::size_t a=0;batch_candidate && a<requests.size();++a) {
        auto& p=prepared[a];const auto& q=requests[a];
        if(!p.greedy) continue;
        const auto position=q.session->next_position;
        const auto pending=p.pending;
        const auto rows=active_rows(q);
        if(batch_accept) {
            p.capture->set_device_acceptance([batch=pass->cohort_accept.get(),a,position,pending,rows,
                drafts=q.candidates,budget=q.budget,stops=q.eos](const auto* replies,const auto* control,void* stream) {
                batch->enqueue_lane(a,replies,control,stream,position,pending,drafts,rows,budget,stops);
            });
        } else {
            p.accept=p.impl->arm_device_accept(*p.owner,*p.capture,position,pending,q.candidates,rows,q.budget,q.eos);
        }
    }
    for(const auto& p:prepared) p.impl->fence_previous_owner(p.owner);
    for(std::size_t a=0;a<requests.size();++a){prepared[a].previous=*requests[a].session;prepared[a].impl->busy=true;}
    pass->pending=true;
    try {
        host_phase_mark("4 cohort verify prologue");
        if(passes.empty()) {
            pass->natives=HipKnownPrefixWindow::execute_mtp_cohort_chunks(primaries,chunks,members,tiled_wide);
            pass->attempted=true;
        } else {
            pass->natives.reserve(members.size());
            for(const auto& p:passes) {
                auto native=HipKnownPrefixWindow::execute_mtp_cohort_chunks(
                    primaries.subspan(p.first_chunk,p.chunks),chunks.subspan(p.first_chunk,p.chunks),
                    std::span(members).subspan(p.first_member,p.members),tiled_wide);
                pass->attempted=true; // a later failed pass must retire the already executed lanes too
                std::move(native.begin(),native.end(),std::back_inserter(pass->natives));
            }
        }
        host_phase_mark("7 cohort window launch+wait");
        if(pass->cohort_accept) {
            const auto plans=pass->cohort_accept->completed();
            for(std::size_t a=0;a<requests.size();++a) prepared[a].plan=&plans[a];
        }
        pass->provisional.resize(requests.size());pass->selected.resize(requests.size());
        for(std::size_t a=0;a<requests.size();++a) {
            auto& i=*prepared[a].impl;
            const auto& q=requests[a];
            const auto rows=q.active_rows?q.active_rows:(q.slot_rows?q.slot_rows:q.rows);
            auto provisional=std::make_shared<const HipMtpTargetWindowBatch>(std::move(pass->natives[a].batch));
            auto& selected=pass->selected[a];selected.reserve(rows);
            for(std::uint32_t row=0;row<(provisional->selection_prefix()?provisional->selection_prefix()->decided_rows:rows);++row)selected.push_back(provisional->predicted_token(row));
            i.limit_to_sampled_rows(i.target->token_sampler(),selected);
            auto& p=prepared[a];
            if(p.accept.owner && !p.accept.epoch) {
                p.plan=&p.accept.owner->collect();
            }
            if(p.plan) {
                Impl::validate_device_accept(*p.plan,p.previous.next_position,selected,q.budget,q.eos);
            }
            pass->provisional[a]=std::move(provisional);
        }
    } catch(...) {
        pass->fail();
        throw;
    }
    return pass;
}
std::vector<HipMtpVerifiedTargetRows> HipMtpWindowVerifier::commit_cohort(std::shared_ptr<CohortPass> pass,
    std::span<const std::uint32_t> keep) {
    require(pass && pass->pending && keep.size()==pass->requests.size(),"MTP cohort commit needs its pending pass and one row count per request");
    const auto requests=pass->requests;
    auto& prepared=pass->prepared;
    auto& natives=pass->natives;
    try {
        std::vector<HipMtpVerifiedTargetRows> out(requests.size());
        serve::check_slot_keeps("MTP cohort commit",requests.size(),keep,[&](std::size_t a) {
            const auto& q=requests[a];
            const auto capacity=pass->selected[a].size();
            require((q.transaction || q.slot_rows!=0U || keep[a]>=1U) && (!q.transaction || keep[a]==capacity),
                "MTP cohort commit must keep the decided selection");
            return capacity;
        });
        for(std::size_t a=0;a<requests.size();++a) {
            const auto n_keep=keep[a];
            const auto& q=requests[a];auto& p=prepared[a];auto& i=*p.impl;auto& session=*q.session;
            const auto rows=q.rows;
            auto& result=out[a];result.chosen_rows=rows;result.attempted_window=true;
            const auto active=q.active_rows?q.active_rows:(q.slot_rows?q.slot_rows:rows);
            result.verified_candidates=static_cast<std::uint32_t>(std::min<std::size_t>(q.candidates.size(),active-1U));
            result.r2_dispatches=natives[a].execution.r2_dispatches;
            result.projection_launches_saved=natives[a].execution.projection_launches_saved;
            auto provisional=std::move(pass->provisional[a]);
            const auto& selected=pass->selected[a];
            result.discarded_slot=q.slot_rows!=0U && n_keep==0U;
            const auto k = q.transaction ? static_cast<std::uint32_t>(provisional->selection_prefix()->accepted_draft_inputs)
                : n_keep - static_cast<std::uint32_t>(n_keep != 0U);
            log_verification_rows(q.initial->source_position(),rows,active,q.candidates,selected,q.probabilities,k,q.eos,q.budget);
            // Never promote a ticket or emit an ID for an undecided row-zero failure (n_keep 0).
            if(q.transaction)result.selection_failure=provisional->selection_prefix()->selection_failure;
            const auto* plan=p.plan && n_keep==p.plan->commit.pending_rows?&p.plan->commit:nullptr;
            // The outer scheduler's keep is authoritative, including a zero
            // keep on a cancelled lane. Authorize a handoff only on equality.
            if(p.accept.epoch) result.device_seed=Impl::continue_device_accept(p.accept,*p.owner,
                p.previous.next_position,q.candidates,selected,active,q.budget,q.eos,n_keep);
            i.commit_window_prefix(p.owner,session,p.previous,rows,n_keep,q.slot_rows!=0U,plan);
            if(n_keep)result.committed_rows=i.target->accept_verified_prefix(provisional,*q.initial,session,n_keep);
            result.emitted_tokens.assign(selected.begin(),selected.begin()+n_keep);
            result.accepted_candidates=k;result.accepted_window=n_keep==rows;
            if(plan && p.accept.owner) result.device_seed=p.accept.owner->seed(n_keep);
            if(plan && pass->cohort_accept) result.device_seed=pass->cohort_accept->seed(a,n_keep);
            if(q.transaction) {result.selection_receipt=q.transaction->seal();
                require(result.selection_receipt->size()==n_keep && result.committed_rows.size()==n_keep,"MTP cohort receipt lengths differ");}
            // A policy-selected window calibrates too unless its selection refused a row.
            if((!q.transaction || !result.selection_failure) && !result.discarded_slot &&
                q.probabilities.size()==q.candidates.size())
                i.minp->calibrate(q.probabilities,k,active-1U);
            i.skip_sample();
            // A cohort session's cycle times include the other members: never persisted.
            if(i.costs) i.costs->exclude();
            provisional.reset();
            natives[a]={};
            p.capture->set_row_selection({});p.capture->set_transaction_selection({});p.capture->set_device_acceptance({});
            p.capture.reset();
            i.busy=false;
        }
        host_phase_mark("7e cohort accept");
        if(pass->cohort_accept) pass->cohort_accept->release();
        pass->pending=false;
        return out;
    } catch(...) {
        pass->fail();
        throw;
    }
}
std::vector<HipMtpTargetHiddenTicket> HipMtpWindowVerifier::prompt_rows(SerialSessionContext& session,
    std::span<const std::uint32_t> tokens) {
    auto& i=*impl_;
    require(!i.busy && !failed(),"MTP prompt rows require an idle healthy window verifier");
    const auto rows=static_cast<std::uint32_t>(tokens.size());
    auto* owner=i.prefix && !i.target->token_sampler()?i.owner_of(rows):nullptr;
    if(!owner || !i.fits(session,*owner,rows-1U,rows)) return {};
    const auto vocabulary=i.target->model().vocab_size;
    for(auto token:tokens)require(token<vocabulary,"MTP prompt row token outside vocabulary");
    std::shared_ptr<HipMtpTargetWindowCapture> capture;
    for(const auto& pool:owner->captures)if(pool->ready_for_reuse()){capture=pool;break;}
    if(!capture) return {};
    i.target->validate_window_capture(*capture);
    capture->set_row_selection({});
    i.busy=true;bool attempted=false;
    try {
        i.fence_previous_owner(owner);
        const std::vector<std::uint32_t> inputs(tokens.begin(),tokens.end());
        auto native=owner->window->execute_mtp_captured(session,inputs,capture,{},rows);
        attempted=true;
        auto provisional=std::make_shared<const HipMtpTargetWindowBatch>(std::move(native.batch));
        owner->window->commit_prefix(rows);i.last=owner;
        if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->commit(false,session.next_position);
        auto tickets=i.target->accept_known_rows(provisional,session);
        // Prompt rows are no decode cycle: keep them out of the next cycle's measured time.
        i.skip_sample();
        provisional.reset();
        {auto done=std::move(native);}
        capture.reset();
        i.busy=false;return tickets;
    } catch(...) {
        i.failed=true;i.busy=false;
        if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->cancel();
        if(attempted || session.health==SerialSessionHealth::poisoned){
            session.health=SerialSessionHealth::poisoned;session.arithmetic_lineage.tainted=true;
            i.target->guard()->recover_or_fail_stop();
        }
        throw;
    }
}
std::vector<std::vector<HipMtpTargetHiddenTicket>> HipMtpWindowVerifier::prompt_rows_cohort(std::span<const PromptRowsRequest> requests) {
    std::vector<std::vector<HipMtpTargetHiddenTicket>> out(requests.size());
    struct Item {std::size_t request;Impl* impl;Impl::Owner* owner;std::uint32_t rows;std::shared_ptr<HipMtpTargetWindowCapture> capture;};
    std::vector<Item> items;
    for(std::size_t a=0;a<requests.size();++a) {
        const auto& q=requests[a];
        require(q.verifier && q.session,"MTP prompt rows cohort request is incomplete");
        auto& i=*q.verifier->impl_;
        for(std::size_t b=0;b<a;++b)require(requests[b].verifier!=q.verifier && requests[b].session!=q.session,
            "MTP prompt rows cohort requires distinct sessions");
        require(!i.busy && !q.verifier->failed(),"MTP prompt rows require an idle healthy window verifier");
        const auto rows=static_cast<std::uint32_t>(q.tokens.size());
        auto* owner=i.prefix && !i.target->token_sampler()?i.owner_of(rows):nullptr;
        // The cohort reads each member's argmax from its window's greedy rows (spec::mtp_cohort_verify_admitted); an
        // owner with per-row selectors keeps its own prompt rows outside the cohort.
        if(!owner || !owner->greedy_replies || !i.fits(*q.session,*owner,rows-1U,rows)) continue;
        const auto vocabulary=i.target->model().vocab_size;
        for(auto token:q.tokens)require(token<vocabulary,"MTP prompt row token outside vocabulary");
        std::shared_ptr<HipMtpTargetWindowCapture> capture;
        for(const auto& pool:owner->captures)if(pool->ready_for_reuse()){capture=pool;break;}
        if(!capture) continue;
        i.target->validate_window_capture(*capture);
        capture->set_row_selection({});
        items.push_back({a,&i,owner,rows,std::move(capture)});
    }
    if(items.empty()) return out;
    if(items.size()==1U) {
        const auto a=items.front().request;items.clear();
        out[a]=requests[a].verifier->prompt_rows(*requests[a].session,requests[a].tokens);
        return out;
    }
    // Chunks: first fit of the (descending) windows into bins of eight rows; a bin of two or more windows whose
    // rows are 4 or 8 runs on an idle owner of that many rows no window of this call uses, else each of its
    // windows runs alone in the stream of steps.
    std::stable_sort(items.begin(),items.end(),[](const Item& x,const Item& y){return x.rows>y.rows;});
    std::vector<std::vector<std::size_t>> bins;std::vector<std::uint32_t> sums;
    for(std::size_t k=0;k<items.size();++k) {
        bool placed=false;
        for(std::size_t b=0;b<bins.size() && !placed;++b) if(sums[b]+items[k].rows<=8U){bins[b].push_back(k);sums[b]+=items[k].rows;placed=true;}
        if(!placed){bins.push_back({k});sums.push_back(items[k].rows);}
    }
    std::vector<const HipKnownPrefixWindow*> used;
    for(const auto& x:items) used.push_back(x.owner->window.get());
    std::vector<HipKnownPrefixWindow*> primaries;std::vector<std::size_t> chunks;std::vector<std::size_t> order;
    std::vector<std::shared_ptr<HipKnownPrefixWindow>> keep;
    for(std::size_t b=0;b<bins.size();++b) {
        if(bins[b].size()>=2U && (sums[b]==4U || sums[b]==8U)) {
            std::shared_ptr<HipKnownPrefixWindow> primary;
            for(const auto& x:items) {
                auto* o=x.impl->owner_of(sums[b]);
                if(o && std::find(used.begin(),used.end(),o->window.get())==used.end()){primary=o->window;break;}
            }
            if(primary) {
                used.push_back(primary.get());primaries.push_back(primary.get());keep.push_back(std::move(primary));
                chunks.push_back(bins[b].size());order.insert(order.end(),bins[b].begin(),bins[b].end());
                continue;
            }
        }
        for(const auto k:bins[b]){primaries.push_back(nullptr);chunks.push_back(1U);order.push_back(k);}
    }
    std::vector<HipKnownPrefixCohortMember> members;std::vector<std::vector<std::uint32_t>> inputs(order.size());
    for(std::size_t m=0;m<order.size();++m) {
        auto& x=items[order[m]];const auto& q=requests[x.request];
        inputs[m].assign(q.tokens.begin(),q.tokens.end());
        members.push_back({x.owner->window.get(),q.session,inputs[m],x.capture});
    }
    for(const auto& x:items) x.impl->fence_previous_owner(x.owner);
    for(auto& x:items) x.impl->busy=true;
    bool attempted=false;
    try {
        auto natives=HipKnownPrefixWindow::execute_mtp_cohort_chunks(primaries,chunks,members);
        attempted=true;
        for(std::size_t m=0;m<order.size();++m) {
            auto& x=items[order[m]];auto& i=*x.impl;const auto& q=requests[x.request];
            auto provisional=std::make_shared<const HipMtpTargetWindowBatch>(std::move(natives[m].batch));
            x.owner->window->commit_prefix(x.rows);i.last=x.owner;
            if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->commit(false,q.session->next_position);
            out[x.request]=i.target->accept_known_rows(provisional,*q.session);
            i.skip_sample();
            provisional.reset();natives[m]={};
            x.capture->set_row_selection({});x.capture.reset();
            i.busy=false;
        }
        return out;
    } catch(...) {
        for(auto& x:items) {
            auto& i=*x.impl;i.failed=true;i.busy=false;
        if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->cancel();
            auto& session=*requests[x.request].session;
            if(attempted || session.health==SerialSessionHealth::poisoned) {
                session.health=SerialSessionHealth::poisoned;session.arithmetic_lineage.tainted=true;
                i.target->guard()->recover_or_fail_stop();
            }
        }
        throw;
    }
}
void HipMtpWindowVerifier::begin_session() {
    auto& i=*impl_;
    require(!i.busy && !failed(),"MTP window verifier session restarts only while idle and healthy");
    for(auto& o:i.owners) o.window->discard_deferred();
    i.last=nullptr;i.last_end.reset();
    i.short_prompt_request.reset();
    // The owners and their device pools are reusable; their workload estimates
    // are not. In particular, multi-stream cycle wall times include scheduler
    // work that must not price deeper windows out of a later single-stream run.
    i.flush_costs();
    if(mtp_request_reset()) {
        i.minp->begin_session();
        if(i.depth) {
            std::vector<std::uint32_t> rows;for(const auto& o:i.owners)rows.push_back(o.rows);
            i.depth=std::make_unique<MtpDepthWindowController>(std::move(rows),i.min_probability,mtp_depth_domain_prior());
            i.depth->set_depth1_min_probability(i.depth1_min_probability);
        }
        for(auto& o:i.owners)o.warmed=false;
        for(auto& option:i.options)option=Impl::Option{option.owner,option.active};
        i.calibrator.bias=SurvivalCalibrator::prior[0];
        i.draft_ms_ema=i.serial_row_ms_ema=i.rho=i.chain_ms=0.0;
        i.draft_samples=i.serial_rows=i.cycle_index=0;
        i.chain_steps=0;i.external_first=SIZE_MAX;i.external.clear();
    }
}
bool HipMtpWindowVerifier::pending_window() const noexcept {
    const auto& i=*impl_;
    return i.prefix && i.last && i.last->window->deferred_pending();
}
void HipMtpWindowVerifier::flush_pending_window() {
    auto& i=*impl_;
    require(!i.busy && !failed(),"MTP window verifier flushes only while idle and healthy");
    if(i.last) {
        if(i.prefix) i.last->window->flush_deferred();
        if(hipStreamSynchronize(static_cast<hipStream_t>(i.last->captures.front()->source_stream()))!=hipSuccess)
            throw std::runtime_error("MTP window owner could not complete its pending commit");
    }
    // Nothing is pending now: this only invalidates the persistent QSA pools of every owner.
    for(auto& o:i.owners) o.window->discard_deferred();
}
void HipMtpWindowVerifier::skip_cycle_sample() {
    auto& i=*impl_;require(!i.busy,"MTP window verifier sample skip requires an idle verifier");
    i.last_end=std::chrono::steady_clock::now();
}
bool HipMtpWindowVerifier::failed() const noexcept {return impl_->failed || (impl_->checkpoint && impl_->checkpoint->failed());}
std::uint64_t HipMtpWindowVerifier::retained_payload_bytes() const noexcept {return impl_->retained;}
void HipMtpWindowVerifier::set_external_rows(std::size_t first,std::span<const double> acceptance,bool block_pass) {
    auto& i=*impl_;
    require(!i.busy && i.minp,"MTP window verifier external rows are set between prefix cycles");
    i.external_first=first;
    i.external.assign(acceptance.begin(),acceptance.end());
    i.external_block_pass=block_pass;
    i.minp->set_external_rows(first,acceptance,block_pass);
    if(i.depth)i.depth->set_external_rows(first,acceptance);
}
void HipMtpWindowVerifier::clear_external_rows() noexcept {
    auto& i=*impl_;
    i.external_first=SIZE_MAX;
    i.external.clear();
    i.external_block_pass=false;
    if(i.minp)i.minp->clear_external_rows();
    if(i.depth)i.depth->clear_external_rows();
}
void HipMtpWindowVerifier::set_external_width_adapt(bool enabled) noexcept {
    impl_->block_bound=true;
    if(impl_->minp)impl_->minp->set_external_adaptive(enabled);
}
bool HipMtpWindowVerifier::worth_drafting(std::span<const float> probabilities,std::span<const float> runner_ups,
    std::uint32_t max_draft_steps) const {
    if(impl_->depth)return impl_->depth->worth_drafting(probabilities);
    return impl_->survival?impl_->survival_keep(probabilities,runner_ups):impl_->minp->worth_drafting(probabilities,max_draft_steps);
}
spec::MtpDraftSchedule HipMtpWindowVerifier::draft_schedule(std::uint32_t max_draft_steps) const {
    return impl_->draft_schedule(max_draft_steps);
}
bool HipMtpWindowVerifier::prices_draft_steps() const noexcept {
    return (impl_->price_draft_steps || seeds_short_prompt_costs()) && !impl_->target->token_sampler();
}
bool HipMtpWindowVerifier::seeds_short_prompt_costs() const noexcept {
    return impl_->minp->seeds_short_prompt_costs();
}
bool HipMtpWindowVerifier::draft_pricing_requested() const noexcept {return impl_->price_draft_steps;}
bool HipMtpWindowVerifier::survival_controller() const noexcept {return impl_->survival;}
bool HipMtpWindowVerifier::depth_controller() const noexcept {return static_cast<bool>(impl_->depth);}
std::vector<MtpDepthWindowController::CostStats> HipMtpWindowVerifier::depth_cost_stats() const {
    return impl_->depth?impl_->depth->cost_stats():std::vector<MtpDepthWindowController::CostStats>{};
}
std::vector<MtpDepthWindowController::CostStats> HipMtpWindowVerifier::draft_depth_stats() const {
    return impl_->depth?impl_->depth->draft_stats():std::vector<MtpDepthWindowController::CostStats>{};
}
MtpDepthWindowController::AcceptanceStats HipMtpWindowVerifier::depth_acceptance(std::size_t depth_index) const {
    return impl_->depth ? impl_->depth->depth_acceptance(depth_index) : MtpDepthWindowController::AcceptanceStats{};
}
void HipMtpWindowVerifier::prepare_cycle(const SerialSessionContext& session) {
    auto& i=*impl_;
    if(i.price_draft_steps || i.seed_short_prompt_costs) {
        if(i.seed_short_prompt_costs && !i.short_prompt_request)
            i.short_prompt_request=session.next_position<512U;
        const bool greedy=!i.target->token_sampler();
        const bool seeded=i.short_prompt_request.value_or(false) && greedy;
        if(i.minp->set_price_draft_steps((i.price_draft_steps && greedy) || seeded,seeded)) {
            i.last_end.reset();
            if(seeded && envcfg::lookup_unrecorded("STRIX_CYCLE_LOG"))
                std::fprintf(stderr,"mtp seeded-minp-v2 active at position=%llu\n",
                    static_cast<unsigned long long>(session.next_position));
        }
    }
    i.prepare_costs(session);
}
void HipMtpWindowVerifier::note_draft(std::uint32_t steps,double ms) noexcept {
    impl_->chain_steps=steps;impl_->chain_ms=ms;
    if(impl_->depth) {
        if(steps<=7U && std::isfinite(ms) && ms>=0)impl_->depth->note_draft(steps,ms);
        else impl_->depth->note_draft(0,0);
    }
}
std::vector<HipMtpWindowOptionStats> HipMtpWindowVerifier::option_stats() const {
    std::vector<HipMtpWindowOptionStats> out;
    if(!impl_->survival) return out;
    out.push_back({1U,1U,impl_->serial_rows,impl_->serial_row_ms_ema});
    for(const auto& o:impl_->options) out.push_back({o.owner->rows,o.active,o.cycles,o.cost_ms_ema});
    out.push_back({0U,0U,impl_->draft_samples,impl_->draft_ms_ema});
    return out;
}
bool HipMtpWindowVerifier::policy_selection_admitted() const noexcept {
    return std::all_of(impl_->owners.begin(),impl_->owners.end(),[](const auto& o){return o.window->policy_selection_admitted();});
}
std::uint32_t HipMtpWindowVerifier::resident_rows(const SerialSessionContext& session,std::uint32_t drafts,
    std::uint32_t budget) const noexcept {
    const auto& i=*impl_;
    if(!i.prefix || i.target->token_sampler() || hip_mtp_full_chain_diagnostic() || i.survival) return 0U;
    const auto capacity=std::min(i.resources.session_state_layout->context_tokens,i.target->model().effective_max_positions());
    const spec::MtpResidentWindowLimits limits{drafts,budget,session.next_position,capacity,
        session.arithmetic_lineage.intervals.size()<i.maximum_history_intervals};
    for(auto at=i.owners.rbegin();at!=i.owners.rend();++at)
        if(spec::mtp_resident_window_fits(at->rows,limits) && i.width_admitted(at->rows) &&
            at->window->supports_mtp_resident_inputs() && std::any_of(at->captures.begin(),at->captures.end(),
                [](const auto& capture){return capture->ready_for_reuse();}))
            return at->rows;
    return 0U;
}

HipMtpVerifiedTargetRows HipMtpWindowVerifier::verify(SerialSessionContext& session,DirectLaunchDispatcher& dispatcher,
    const HipMtpTargetHiddenTicket& initial,std::span<const std::uint32_t> candidates,
    std::uint32_t budget,std::span<const std::uint32_t> eos,std::span<const float> probabilities,
    std::span<const TokenDraft> drafts,std::span<const float> runner_ups,MtpSelectionTransaction* transaction,
    const HipMtpResidentDraft* resident) {
    auto& i=*impl_;
    struct DiscardAttempt {MtpSelectionTransaction* t;~DiscardAttempt(){if(t)t->discard();}} discard_attempt{transaction};
    // Matched-position diagnostics: execute a physical owner, but commit only one
    // exact target row. Every arm therefore visits the same target frontiers.
    const bool diagnostic=hip_mtp_full_chain_diagnostic();
    const auto diagnostic_rows=diagnostic?static_cast<std::uint32_t>(strix::env_number<double>("STRIX_MTP_DIAG_ROWS",1.0)):0U;
    require(!diagnostic || diagnostic_rows==1U || diagnostic_rows==2U || diagnostic_rows==4U || diagnostic_rows==8U,
        "MTP diagnostic rows must be 1, 2, 4 or 8");
    if(diagnostic && diagnostic_rows==1U) budget=std::min(budget,1U);
    struct ClearExternal{HipMtpWindowVerifier& verifier;~ClearExternal(){
        verifier.clear_external_rows();
    }} clear_external{*this};
    const auto sampler=i.target->token_sampler();
    require(sampler?drafts.size()==candidates.size():drafts.empty(),"MTP sampled verification needs one draft distribution per candidate");
    for(std::size_t k=0;k<drafts.size();++k)
        require(drafts[k].token==candidates[k] && drafts[k].position==session.next_position+1U+k,"MTP sampled draft does not match its candidate");
    require(!i.busy && !failed() && budget && initial.valid() &&
        initial.source_position()+1==session.next_position && session_equal(initial.committed_session(),session),
        "MTP window verifier requires exact idle committed target frontier");
    const auto vocabulary=i.target->model().vocab_size;
    for(auto token:candidates)require(token<vocabulary,"MTP target candidate outside vocabulary");
    for(auto token:eos)require(token<vocabulary,"MTP target EOS outside vocabulary");
    auto is_eos=[&](std::uint32_t token){return std::find(eos.begin(),eos.end(),token)!=eos.end();};
    const bool chained_candidate = candidates.size() >= i.window->logical_rows();
    require(!chained_candidate || (supports_chained_verify() && !resident && !diagnostic && !transaction &&
        candidates.size() <= spec::kSpecMaxDrafts),
        "MTP verifier admits only one closed window per cycle");
    auto pending=initial.predicted_token();
    if(chained_candidate) {
        HipMtpVerifiedTargetRows empty;
        if(is_eos(pending)) return empty;
        const auto capacity=std::min(i.resources.session_state_layout->context_tokens,i.target->model().effective_max_positions());
        require(session.next_position<capacity,"MTP verifier target context is full");
        const auto saved_ext_first=i.external_first;
        const auto saved_ext=i.external;
        const bool saved_ext_pass=i.external_block_pass;
        const std::size_t first_limit=static_cast<std::size_t>(i.window->logical_rows()-1U);
        const auto first_cands=candidates.first(first_limit);
        const auto first_probs=probabilities.size()==candidates.size()?probabilities.first(first_limit):std::span<const float>{};
        const auto first_drafts=drafts.empty()?std::span<const TokenDraft>{}:drafts.first(first_limit);
        const auto first_rups=runner_ups.size()==candidates.size()?runner_ups.first(first_limit):std::span<const float>{};
        if(saved_ext_first<first_limit && !saved_ext.empty()) {
            const auto take=std::min(saved_ext.size(),first_limit-saved_ext_first);
            set_external_rows(saved_ext_first,std::span<const double>(saved_ext).first(take),saved_ext_pass);
        } else {
            clear_external_rows();
        }
        auto out=verify(session,dispatcher,initial,first_cands,budget,eos,first_probs,first_drafts,first_rups,nullptr,nullptr);
        if(out.emitted_tokens.empty() || out.accepted_candidates!=first_limit ||
           out.emitted_tokens.size()>=budget || is_eos(out.emitted_tokens.back()) ||
           session.next_position>=capacity)
            return out;
        // Window 1's bonus token evaluates candidates[first_limit].
        ++out.verified_candidates;
        if(out.emitted_tokens.back()!=candidates[first_limit]) return out;
        ++out.accepted_candidates;
        std::exchange(out.device_seed,{}).collect_feedback();
        const std::size_t next_off=first_limit+1U;
        const auto tail_cands=candidates.subspan(next_off);
        const auto tail_probs=probabilities.size()==candidates.size()?probabilities.subspan(next_off):std::span<const float>{};
        const auto tail_drafts=drafts.empty()?std::span<const TokenDraft>{}:drafts.subspan(next_off);
        const auto tail_rups=runner_ups.size()==candidates.size()?runner_ups.subspan(next_off):std::span<const float>{};
        const auto tail_budget=budget-static_cast<std::uint32_t>(out.emitted_tokens.size());
        if(saved_ext_first!=SIZE_MAX && !saved_ext.empty()) {
            if(saved_ext_first<=next_off) {
                const auto skip=next_off-saved_ext_first;
                if(skip<saved_ext.size())
                    set_external_rows(0U,std::span<const double>(saved_ext).subspan(skip),saved_ext_pass);
            } else {
                set_external_rows(saved_ext_first-next_off,saved_ext,saved_ext_pass);
            }
        }
        auto tail=verify(session,dispatcher,out.committed_rows.back(),tail_cands,tail_budget,eos,
            tail_probs,tail_drafts,tail_rups,nullptr,nullptr);
        out.committed_rows.reserve(out.committed_rows.size()+tail.committed_rows.size());
        for(auto& ticket:tail.committed_rows) out.committed_rows.push_back(std::move(ticket));
        out.emitted_tokens.insert(out.emitted_tokens.end(),tail.emitted_tokens.begin(),tail.emitted_tokens.end());
        out.accepted_candidates+=tail.accepted_candidates;
        out.verified_candidates+=tail.verified_candidates;
        out.target_forwards+=tail.target_forwards;
        out.r2_dispatches+=tail.r2_dispatches;
        out.projection_launches_saved+=tail.projection_launches_saved;
        out.physical_rows+=tail.physical_rows;
        out.chosen_rows+=tail.chosen_rows;
        out.accepted_window=out.accepted_window && tail.accepted_window;
        out.restored_checkpoint=out.restored_checkpoint || tail.restored_checkpoint;
        out.device_seed=std::move(tail.device_seed);
        out.target_completion=std::move(tail.target_completion);
        return out;
    }
    HipMtpVerifiedTargetRows out;out.committed_rows.reserve(candidates.size()+1);out.emitted_tokens.reserve(candidates.size()+1);
    if(is_eos(pending))return out;
    const auto capacity=std::min(i.resources.session_state_layout->context_tokens,i.target->model().effective_max_positions());
    require(session.next_position<capacity,"MTP verifier target context is full");
    // Capture::begin needs room for one actual known-window chunk. Capacity
    // exhaustion is an ordinary serial fallback, before pool/checkpoint work.
    // Adaptive prefix windows may pad unconfident rows: they are never accepted.
    const bool pad=i.prefix && (i.min_probability>0.0F || i.survival);
    const auto room=capacity-session.next_position;
    const bool history=session.arithmetic_lineage.intervals.size()<i.maximum_history_intervals;
    const bool fixed_sample=i.block_bound && sampler && !sampler->coupled() && i.prefix;
    const bool survival=i.survival && !fixed_sample && probabilities.size()==candidates.size();
    Impl::Option* option=nullptr;Impl::Owner* owner=nullptr;
    if(resident) {
        require(!transaction && candidates.empty() && resident->position==session.next_position,
            "MTP resident verify requires the fixed greedy frontier");
        owner=i.owner_of(resident_rows(session,resident->count,budget));
        require(owner,"MTP resident window lost admission");
    } else if(fixed_sample && !candidates.empty()) {
        // The conditional-law planner already admitted the prefix. Cover it without
        // a second timing-based cut or a choice based on the sampled suffix.
        for(auto& o:i.owners) {
            if(!history || !i.width_admitted(o.rows) || o.rows>room || o.rows>budget ||
               (!pad && o.rows>candidates.size()+1U)) continue;
            owner=&o;
            if(o.rows>=candidates.size()+1U) break;
        }
    } else if(survival) {
        option=i.survival_choose(probabilities,runner_ups,candidates.size(),[&](const Impl::Option& o){
            return i.width_admitted(o.owner->rows) && budget>=o.active && room>=o.owner->rows && history && !candidates.empty();});
        owner=option?option->owner:nullptr;
    } else {
        i.prepare_costs(session);
        owner=i.choose(probabilities,candidates.size(),[&](const Impl::Owner& o){
            return i.width_admitted(o.rows) && budget>=o.rows && room>=o.rows && history && (pad?!candidates.empty():candidates.size()+1>=o.rows);});
    }
    if(diagnostic) {
        owner=diagnostic_rows>1U?i.owner_of(diagnostic_rows):nullptr;
        require(diagnostic_rows==1U || (owner && i.width_admitted(owner->rows)),"MTP diagnostic owner is not admitted");
        if(owner && (budget<owner->rows || room<owner->rows || !history || candidates.empty())) owner=nullptr;
        option=nullptr;
    }
    // A rank with a head partition does not own a full serial state. Keep
    // short proposal sets (including the last token) on a physical owner
    // and commit only actual proposals. Padding is inside context and never
    // eligible for acceptance, predictor feedback or token emission.
    // The full-logit diagnostic pins the same tail on its local control.
    const bool partitioned=i.window->requires_window_verification();
    if(partitioned) {
        require(i.prefix && !diagnostic && !sampler && !transaction && history,
            "partitioned verification requires a closed greedy prefix window");
        if(!owner) for(auto& o:i.owners) {
            if(i.width_admitted(o.rows) && o.rows<=room && o.rows>=candidates.size()+1U) {
                owner=&o;
                break;
            }
        }
        require(owner && owner->window->requires_window_verification(),
            "partitioned verification requires a retained owner within context");
    }
    const bool use_window=owner!=nullptr;
    const auto rows=use_window?owner->rows:1U;
    // Rows whose drafts can be accepted; the owner's later rows are padding (outside the expert union
    // when fewer than its physical rows).
    const auto requested=option?option->active:use_window && !transaction && !resident && seeds_short_prompt_costs()
        ? std::min(rows,static_cast<std::uint32_t>(candidates.size()+1U)):rows;
    const auto active=partitioned && !resident
        ? std::min({requested, budget, static_cast<std::uint32_t>(candidates.size()+1U)}) : requested;
    out.physical_rows=rows;
    out.chosen_rows=active;
    if(partitioned && i.agree_window) i.agree_window(session.next_position,rows,active);
    const auto calibrate=[&](std::size_t accepted,std::size_t verified) {
        // A policy-selected window calibrates too unless its selection refused a row.
        if((transaction && out.selection_failure) || probabilities.size()!=candidates.size()) return;
        if(survival) i.survival_calibrate(probabilities,runner_ups,accepted,verified);
        else {
            i.minp->calibrate(probabilities,accepted,verified);
            if(i.depth)i.depth->calibrate(probabilities,accepted,verified);
        }
    };
    const auto observe=[&](bool window,std::size_t emitted) {
        if(survival) i.survival_observe(window?option:nullptr,emitted);
        else i.observe(window?owner:nullptr,emitted);
    };
    std::shared_ptr<HipMtpTargetWindowCapture> capture;
    struct ClearSelection {std::shared_ptr<HipMtpTargetWindowCapture>& c;~ClearSelection(){if(c){
        c->set_row_selection({});c->set_transaction_selection({});c->set_device_acceptance({});
    }}} clear_selection{capture};
    if(transaction) {require(!sampler && policy_selection_admitted(),"MTP policy route is not serial equivalent");transaction->reset();transaction->expect(candidates);}
    if(use_window) {
        for(const auto& pool:owner->captures)if(pool->ready_for_reuse()){capture=pool;break;}
        require(!!capture,"MTP window capture pools are retained by previous batch readers");
        i.target->validate_window_capture(*capture);
        // Sampled rows: decided in order from row 0 (the token at next_position + 1) until the first
        // row without a draft, a rejection, EOS or the budget; later rows are never accepted.
        if(sampler) capture->set_row_selection(i.sampled_selection(sampler,session.next_position+1U,capture->source_stream(),
            active,fixed_sample?std::min({active,budget,static_cast<std::uint32_t>(drafts.size()+1U)}):std::min(active,budget),
            fixed_sample?drafts.first(std::min<std::size_t>(active-1U,drafts.size())):drafts,eos)); // padding rows are never decided
        else capture->set_row_selection({});
        if(transaction) capture->set_transaction_selection(i.transaction_selection(*transaction,capture->source_stream(),
            candidates,diagnostic?1U:active,budget,eos),transaction->supports_known_argmax());
    }
    // The selection borrows this call's locals: never leave it attached past the call.

    const auto seal=[&] {if(transaction) {out.accepted_candidates=static_cast<std::uint32_t>(out.emitted_tokens.empty()?0:out.emitted_tokens.size()-1U);
        out.selection_receipt=transaction->seal();
        require(out.selection_receipt->size()==out.emitted_tokens.size() && out.committed_rows.size()==out.emitted_tokens.size(),
            "MTP transaction retained rows, IDs and records differ");}};
    i.busy=true;bool attempted_target=false;
    try {
        if(use_window && i.prefix) {
            // Resident admission includes PLE windows (eager resident only; the
            // resident graph excludes them). The previous window completed
            // before commit and its deferred GDN bank is shared by the owners.
            if(!resident) i.fence_previous_owner(owner);
            auto& previous=i.window_base;previous=session;
            const auto accept=!transaction && !sampler && !diagnostic && (!partitioned || active>1U)
                ? i.arm_device_accept(*owner,*capture,previous.next_position,pending,candidates,active,budget,eos,resident) : Impl::DeviceAccept{};
            host_phase_mark("4 verify prologue");
            ++out.target_forwards;
            std::array<std::uint32_t,spec::kSpecMaxVerifyRows> completed_inputs{};
            auto native=[&] {
                if(resident) return owner->window->execute_mtp_resident(session,pending,*resident,capture);
                std::vector<std::uint32_t> inputs;inputs.reserve(rows);inputs.push_back(pending);
                for(std::uint32_t r=1;r<rows;++r)
                    inputs.push_back(candidates.empty()?pending:candidates[std::min<std::size_t>(r-1U,candidates.size()-1U)]);
                return owner->window->execute_mtp_captured(session,inputs,capture,{},partitioned?0U:active);
            }();
            if(resident) {
                for(std::uint32_t r=1;r<rows;++r) completed_inputs[r-1U]=native.batch.input_token(r);
                candidates=std::span<const std::uint32_t>(completed_inputs).first(rows-1U);
            }
            host_phase_mark("7 window launch+wait");
            attempted_target=true;out.attempted_window=true;
            out.verified_candidates=static_cast<std::uint32_t>(std::min<std::size_t>(candidates.size(),active-1U));
            out.r2_dispatches=native.execution.r2_dispatches;
            out.projection_launches_saved=native.execution.projection_launches_saved;
            auto provisional=std::make_shared<const HipMtpTargetWindowBatch>(std::move(native.batch));
            std::vector<std::uint32_t> selected;selected.reserve(rows);
            for(std::uint32_t row=0;row<(provisional->selection_prefix()?provisional->selection_prefix()->decided_rows:rows);++row)selected.push_back(provisional->predicted_token(row));
            i.limit_to_sampled_rows(i.target->token_sampler(),selected);
            const auto* plan=accept.owner && !accept.epoch?&accept.owner->collect():nullptr;
            if(plan) Impl::validate_device_accept(*plan,previous.next_position,selected,budget,eos);
            const auto n_keep = transaction ? static_cast<std::uint32_t>(provisional->selection_prefix()->decided_rows)
                : plan ? plan->commit.pending_rows : diagnostic ? 1U : std::max(1U, static_cast<std::uint32_t>(spec::greedy_verified_rows(
                    candidates, selected, std::min(active, budget), eos)));
            const auto a = transaction ? static_cast<std::uint32_t>(provisional->selection_prefix()->accepted_draft_inputs)
                : n_keep - 1U;
            log_verification_rows(initial.source_position(),rows,active,candidates,selected,probabilities,a,eos,budget,diagnostic);
            host_phase_mark("7a select/accept");
            // Never promote a ticket or emit an ID for an undecided row-zero failure (n_keep 0).
            if(transaction)out.selection_failure=provisional->selection_prefix()->selection_failure;
            if(accept.epoch) out.device_seed=Impl::continue_device_accept(accept,*owner,
                previous.next_position,candidates,selected,active,budget,eos,n_keep);
            i.commit_window_prefix(owner,session,previous,rows,n_keep,false,plan?&plan->commit:nullptr);
            host_phase_mark("7b commit prefix+lineage");
            if(n_keep)out.committed_rows=i.target->accept_verified_prefix(provisional,initial,session,n_keep);
            if(resident) out.target_completion=HipMtpTargetWindowCompletion{
                *provisional,previous.next_position,std::move(native.completion_event)};
            host_phase_mark("7d accept prefix");
            out.emitted_tokens.assign(selected.begin(),selected.begin()+n_keep);
            out.accepted_candidates=a;out.accepted_window=n_keep==active;
            if(plan) out.device_seed=accept.owner->seed(n_keep);
            calibrate(a,active-1U);
            observe(true,n_keep);
            host_phase_mark("7e calibrate/observe");
            provisional.reset();
            host_phase_mark("7f release provisional");
            {auto done=std::move(native);}
            host_phase_mark("7g release native");
            capture->set_transaction_selection({});capture->set_row_selection({});capture->set_device_acceptance({});capture.reset();
            host_phase_mark("7h release capture");
            seal();i.busy=false;return out;
        }
        if(i.prefix && i.last) i.last->window->flush_deferred();
        if(use_window) {
            std::vector<std::uint32_t> inputs;inputs.reserve(rows);inputs.push_back(pending);
            inputs.insert(inputs.end(),candidates.begin(),candidates.begin()+static_cast<std::ptrdiff_t>(rows-1));
            if(i.bounded)i.checkpoint->capture_window(session);else i.checkpoint->capture(session);
            ++out.target_forwards;
            auto native=owner->window->execute_mtp_captured(session,inputs,capture);
            // Successful return proves actual target consumption. Rejected
            // admission leaves the original ready session untouched; dispatch
            // failures are already poisoned/drained by the native producer.
            attempted_target=true;out.attempted_window=true;
            out.verified_candidates=rows-1U;
            out.r2_dispatches=native.execution.r2_dispatches;
            out.projection_launches_saved=native.execution.projection_launches_saved;
            auto provisional=std::make_shared<const HipMtpTargetWindowBatch>(std::move(native.batch));
            std::vector<std::uint32_t> selected;selected.reserve(rows);
            for(std::uint32_t row=0;row<(provisional->selection_prefix()?provisional->selection_prefix()->decided_rows:rows);++row)selected.push_back(provisional->predicted_token(row));
            i.limit_to_sampled_rows(i.target->token_sampler(),selected);
            const bool complete=transaction?(selected.size()==rows && provisional->selection_prefix()->accepted_draft_inputs==rows-1U &&
                std::none_of(inputs.begin(),inputs.end(),is_eos)):
                selected.size()==rows && assess_mtp_target_window(inputs,selected,pending,budget,eos,vocabulary).accepts_complete_chunk();
            log_verification_rows(initial.source_position(),rows,active,candidates,selected,probabilities,complete?rows-1U:0U,eos,budget,diagnostic);
            if(complete) {
                if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->commit(false,session.next_position);
                out.committed_rows=i.target->accept_verified_window(provisional,initial,session,eos,budget);
                out.emitted_tokens=std::move(selected);out.accepted_candidates=rows-1;out.accepted_window=true;
                i.checkpoint->discard();i.observe(owner,rows);seal();i.busy=false;return out;
            }
            // No provisional row has been promoted. Restore the exact actual
            // checkpoint, then select/reverify the serial greedy continuation.
            if(i.bounded)i.checkpoint->restore_window(session,*provisional);else i.checkpoint->restore(session);
            if(transaction)out.selection_failure=provisional->selection_prefix()->selection_failure;
            if(out.selection_failure.has_value())out.emitted_tokens=std::move(selected);
            provisional.reset();out.restored_checkpoint=true;
            require(session_equal(initial.committed_session(),session),"MTP rejected window did not restore exact target frontier");
            if(out.selection_failure.has_value()) {
                // The request ends: retain its decided selection records while
                // leaving this checkpoint owner at the restored model frontier.
                out.selection_receipt=transaction->seal();i.busy=false;return out;
            }
            if(transaction){transaction->discard();transaction->reset();}
        }
        for(std::size_t index=0;out.emitted_tokens.size()<budget && session.next_position<capacity;++index) {
            ++out.target_forwards;
            auto ticket=i.target->execute_serial(session,i.resources,dispatcher,pending,
                index<drafts.size()?&drafts[index]:nullptr,
                transaction?HipMtpHostRowSelector{[&](auto row){
                    try{return transaction->select(row);}catch(const MtpSelectionError& e){out.selection_failure=e.what();return 0U;}
                }}:HipMtpHostRowSelector{},
                transaction && transaction->supports_known_argmax()?HipMtpKnownRowSelector{[&](std::uint32_t tok,std::uint32_t status) -> std::optional<std::uint32_t> {
                    try{return transaction->select_known(tok,status);}catch(const MtpSelectionError& e){out.selection_failure=e.what();return 0U;}
                }}:HipMtpKnownRowSelector{});
            attempted_target=true;
            if(out.selection_failure.has_value())break;
            pending=ticket.predicted_token();out.committed_rows.push_back(std::move(ticket));out.emitted_tokens.push_back(pending);
            if(index<candidates.size()) out.verified_candidates=std::max(out.verified_candidates,static_cast<std::uint32_t>(index+1U));
            const bool accepted=index<candidates.size() && candidates[index]==pending;
            // Full-chain diagnostics force a one-row commit even when a draft
            // matches. It is agreement, not an accepted extra emission.
            if(accepted && !diagnostic)++out.accepted_candidates;
            if(diagnostic || is_eos(pending) || !accepted)break;
        }
        log_verification_rows(initial.source_position(),1U,1U,candidates,out.emitted_tokens,probabilities,out.accepted_candidates,eos,budget,diagnostic);
        calibrate(out.accepted_candidates,out.emitted_tokens.size());
        observe(use_window,out.emitted_tokens.size());
        seal();i.busy=false;return out;
    } catch(...) {
        if(transaction)transaction->discard();
        i.failed=true;i.busy=false;
        if(i.resources.qsa_committed_pool) i.resources.qsa_committed_pool->cancel();
        // Producers/checkpoint own cleanup for their submitted operations.
        // Do not synchronize or poison a purely rejected predispatch scope.
        // A failure after any successful target consumption still cannot
        // publish a reusable partially completed verification transaction.
        if(attempted_target || session.health==SerialSessionHealth::poisoned){
            session.health=SerialSessionHealth::poisoned;session.arithmetic_lineage.tainted=true;
            i.target->guard()->recover_or_fail_stop();
        }
        throw;
    }
}
} // namespace strix
