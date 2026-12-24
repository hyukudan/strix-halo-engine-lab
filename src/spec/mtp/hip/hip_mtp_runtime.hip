#include "strix/spec/verify/block_proposer.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/mtp/resident_causal.hpp"
#include "strix/spec/verify/chained_verify.hpp"
#include "strix/spec/mtp/selector_exchange.hpp"
#include "strix/spec/mtp/mtp_draft_projections.hpp"
#include "strix/hip_check.hpp"
#include "strix/host_phase_timing.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/spec/mtp/hip_mtp_runtime.hpp"
#include "strix/spec/mtp/hip_mtp_target_window.hpp"
#include "strix/spec/mtp/mtp_frontier_ring.hpp"
#include "hip_mtp_window_graph.hpp"
#include "strix/spec/mtp/hip_mtp_head_spec.hpp"
#include "strix/hip_indexed_attention_launcher.hpp"
#include "strix/hip_token_sampling.hpp"
#include "strix/hip_token_sampling_device.hpp"
#include <chrono>
#include "strix/spec/mtp/hip_mtp_attention.hpp"
#include "strix/spec/mtp/hip_mtp_projection.hpp"
#include "strix/spec/mtp/hip_mtp_native_validation.hpp"
#include "strix/spec/mtp/hip_mtp_shared_expert.hpp"
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include "strix/spec/mtp/cohort_round_draft_batch.hpp"
#include "strix/spec/mtp/hip_mtp_prime_rows.hpp"
#include "strix/hip_shared_expert_launcher.hpp"
#include "strix/core/mtp_draft_launchers.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/hip_ple_launcher.hpp"
#include "strix/spec/mtp/mtp_sidecar_binding.hpp"
#include <cstring>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <array>
#include <utility>
#include <functional>
#include <bit>
#include <string>
#include <limits>
#include <optional>
#include <stdexcept>

namespace strix {
namespace {
void require(bool ok,const char* message) {if(!ok) throw std::invalid_argument(message);}
using strix::hip_check_message;
bool same_session(const SerialSessionContext& a,const SerialSessionContext& b) {
    return a.execution_identity==b.execution_identity && a.runtime_compatibility_identity==b.runtime_compatibility_identity &&
        a.state_layout_identity==b.state_layout_identity && a.next_position==b.next_position && a.committed_tokens==b.committed_tokens &&
        a.health==SerialSessionHealth::ready && b.health==SerialSessionHealth::ready && a.state.valid==b.state.valid &&
        a.state.generations==b.state.generations && arithmetic_lineage_matches(a.arithmetic_lineage,b.arithmetic_lineage,a.next_position);
}
bool same_input(const MtpDraftCycleInput& a,const MtpDraftCycleInput& b) {
    return a.proposal_identity==b.proposal_identity && a.activation_identity==b.activation_identity &&
        a.target_runtime_compatibility_identity==b.target_runtime_compatibility_identity && a.seed_token_id==b.seed_token_id &&
        a.seed_position==b.seed_position && a.hidden_source_position==b.hidden_source_position && a.hidden_address==b.hidden_address &&
        a.hidden_elements==b.hidden_elements && a.hidden_element_bytes==b.hidden_element_bytes &&
        a.hidden_allocation_generation==b.hidden_allocation_generation;
}
void require_chain(const HipMtpTargetHiddenTicket& a,const HipMtpTargetHiddenTicket& b) {
    require(a.valid() && b.valid() && a.same_producer(b) && a.source_position()!=UINT64_MAX &&
        b.source_position()==a.source_position()+1U,"MTP target tickets are not one actual consecutive producer");
    const auto& previous=a.committed_session();const auto& next=b.committed_session();
    if(a.same_commit(b)) {
        // Both snapshots belong to the same real whole-window commit. There is
        // deliberately no invented SessionContext for an intermediate row.
        require(a.is_window() && b.is_window() && a.chunk_begin()==b.chunk_begin() &&
            a.chunk_end()==b.chunk_end() && same_session(previous,next),
            "MTP adjacent rows do not retain the same actual whole-window commit");
        return;
    }
    // Consecutive rows keep one executor, except across the producer's admitted prompt handoff
    // (split prefill profile), where the lineage below still proves the exact continuation.
    const bool same_executor=previous.execution_identity==next.execution_identity &&
        previous.runtime_compatibility_identity==next.runtime_compatibility_identity;
    require(a.source_position()+1U==a.chunk_end() && b.source_position()==b.chunk_begin() &&
        (same_executor || a.admits_executor_change(b)) &&
        previous.state_layout_identity==next.state_layout_identity && previous.next_position==b.chunk_begin() &&
        b.chunk_end()>b.chunk_begin() && next.next_position==b.chunk_end() &&
        b.chunk_end()-b.chunk_begin()<=UINT64_MAX-previous.committed_tokens &&
        next.committed_tokens==previous.committed_tokens+(b.chunk_end()-b.chunk_begin()) &&
        !next.arithmetic_lineage.intervals.empty(),"MTP target ticket chunk frontier changed");
    const auto& actual=next.arithmetic_lineage.intervals.back();
    ArithmeticLineage history;
    if(b.is_window()) {
        require(actual.producer==ArithmeticProducer::known_window_chunk && actual.begin==b.chunk_begin() &&
            actual.end==b.chunk_end(),"MTP target window lacks its actual whole-chunk producer receipt");
        history=prepare_known_window_chunk_lineage(previous.arithmetic_lineage,b.chunk_begin(),b.chunk_end(),
            actual.numerical_plan_identity,actual.reduction_plan_identity,actual.state_update_identity);
    } else {
        require(b.chunk_end()==b.chunk_begin()+1U && actual.producer==ArithmeticProducer::serial_row,
            "MTP target serial ticket is not one actual serial row");
        const auto producer=b.producer_execution_identity();
        require(producer==next.execution_identity || (!same_executor && a.admits_executor_change(b)),
            "MTP target serial ticket producer differs from its session executor");
        history=prepare_serial_row_lineage(previous.arithmetic_lineage,b.source_position(),producer,
            actual.reduction_plan_identity);
    }
    require(arithmetic_lineage_matches(history,next.arithmetic_lineage,next.next_position),
        "MTP target ticket arithmetic history is not the actual producer continuation");
}
}
namespace {
enum class DraftCacheProfile {mixed,fast,teacher};
DraftCacheProfile configured_draft_cache_profile() {
    const char* v=envcfg::lookup_unrecorded("STRIX_MTP_DRAFT_CACHE");
    if(!v || !*v || std::strcmp(v,"mixed")==0)return DraftCacheProfile::mixed;
    if(std::strcmp(v,"fast")==0)return DraftCacheProfile::fast;
    if(std::strcmp(v,"teacher")==0)return DraftCacheProfile::teacher;
    throw std::invalid_argument("MTP draft cache must be mixed, fast or teacher");
}
__global__ void mtp_resolve_frontier_kernel(spec::MtpFrontierRing* ring) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) return;
    const std::uint64_t seq = ring->device_cursor;
    ring->device_cursor = seq + 1U;
    const auto idx = spec::mtp_frontier_ring_slot_index(seq);
    // System-scope acquire orders host writes to coherent mapped UMA ring slots before payload reads.
    const auto depth = __hip_atomic_load(
        &ring->slots[idx].depth, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    spec::MtpFrontierRingSlot slot = ring->slots[idx];
    slot.depth = depth;
    spec::resolve_mtp_frontier_slot(slot, ring->active);
}
}
struct HipMtpRuntime::Impl {
    std::shared_ptr<HipMtpResources> owner;
    const HipMtpHeadSpec& head_spec=hip_mtp_sidecar_head_spec();
    const std::span<const MtpDraftPlanStep,11U> native_steps=head_spec.steps;
    std::unique_ptr<HipGreedyOutput> selector;
    std::unique_ptr<HipMtpDraftHead> draft;
    spec::MtpSelectorExchange* draft_trunk = nullptr;
    std::unique_ptr<float,void(*)(float*)> fast_workspace{nullptr,[](float* p){(void)hipFree(p);}};
    // F32 copies of the attention/MLP HC injection matrices for the split-K draft mix.
    std::unique_ptr<float,void(*)(float*)> hc_inject{nullptr,[](float* p){(void)hipFree(p);}};
    bool draft_exact=false;  // no fast family runs (exact requested or none admitted)
    HipMtpDraftForms forms{};
    std::string partial_cache_profile;
    DraftCacheProfile cache_profile=configured_draft_cache_profile();
    std::optional<HipMtpResources::NativeValidationScope> validation;
    std::optional<HipMtpTargetHiddenTicket> last_target;
    std::optional<std::uint32_t> last_teacher_next_input;
    spec::ResidentDraftCheckpoint<HipMtpTargetHiddenTicket, HipMtpReplayRow> checkpoint;
    std::vector<std::uint32_t> candidates;
    std::vector<float> probabilities,runner_ups; // runner_ups: draft head runner-up probabilities (0 unless enabled)
    // Sampled drafts (null: greedy drafts): one distribution per proposed draft of the last chain.
    std::shared_ptr<TokenSampler> sampler;
    std::vector<TokenDraft> sampled;
    std::vector<float> draft_logits;
    // Drafts sampled on the device (device_draft_sampling_enabled): no per-step wait or readback.
    std::unique_ptr<HipTokenDraftSamplerDevice> draft_device;
    MtpDraftCycleInput current;
    HipMtpExecutionStats stats;
    std::uint64_t next_source=0,epoch=0,profile=0;
    // Rows [0, ticketless_frontier) were primed without target tickets (tiled prompt or restore):
    // the first ticketed teacher row may start there instead of at source zero.
    std::uint64_t ticketless_frontier=0;
    std::uint32_t step=0;
    bool active=false,broken=false,cache_only_active=false;
    // STRIX_MTP_DEVICE_HANDOFF: the next reconciliation leaves its teacher cache rows queued (owner->defer_completion).
    bool defer_reconcile=false;
    HipMtpDeviceSeed device_seed;
    // Rows of a submitted, not yet completed prime_hidden_rows_submit (STRIX_PREFILL_PIPE).
    std::size_t primed_rows=0;
    // STRIX_MTP_PRIME_ROWS (default on; "0" restores one row at a time): per-row scratch of the batched prompt priming.
    std::unique_ptr<unsigned char,void(*)(unsigned char*)> prime_scratch{nullptr,[](unsigned char* p){(void)hipFree(p);}};
    std::uint64_t prime_slot=0;
    std::uint32_t prime_capacity=0;
    std::uint64_t prime_batched_rows=0,prime_single_rows=0;
    bool prime_unavailable=false;
    // Multi-session draft batch: the batch stream carrying this chain's steps (null outside a batch) and the
    // entry/exit events ordering it with the owner stream.
    hipStream_t batch_stream=nullptr;
    hipEvent_t batch_entry=nullptr,batch_exit=nullptr;
    struct BatchReference {
        std::uint32_t depth=0,steps=0;std::uint64_t first=0;
        std::vector<std::uint32_t> tokens;std::vector<float> probabilities,runner_ups;
        // Per step and stage: every step buffer, attention workspace, status words, fast-MoE workspace, head logits, slots.
        std::vector<std::vector<std::vector<std::vector<std::uint8_t>>>> stages;
        std::vector<std::uint8_t> kv,index;std::uint64_t prefix_hash=0,guard_rows=0;
        std::string mismatch;
    };
    std::optional<BatchReference> batch_reference;
    // STRIX_MTP_DRAFT_BATCH_VERIFY only: called after each of the 12 stages of a one-token draft step (null otherwise).
    std::function<void(unsigned)> stage_hook;
    void stage_mark(unsigned stage) {if(stage_hook) stage_hook(stage);}
    void batch_verify_poison(std::uint64_t first,std::uint64_t rows,std::uint64_t guard);
    std::uint64_t verify_previous_first=0;std::uint32_t verify_previous_steps=0;
    explicit Impl(std::shared_ptr<HipMtpResources> actual):owner(std::move(actual)) {
        require(owner && !owner.owner_before(owner->weak_from_this().lock()) &&
            !owner->weak_from_this().lock().owner_before(owner),"MTP runtime requires its actual retained native owner");
        owner->require_idle();
        require(owner->plan().steps.size()==native_steps.size() &&
            std::equal(native_steps.begin(),native_steps.end(),owner->plan().steps.begin()),"MTP native step order is unsupported");
        candidates.reserve(owner->budget().maximum_candidate_depth);checkpoint.replay.reserve(owner->budget().maximum_candidate_depth+1U);
        const auto pool=owner->view(HipMtpBuffer::wide_current);
        selector=std::make_unique<HipGreedyOutput>(static_cast<std::uint32_t>(owner->model().vocab_size),
            ExecutionMemoryBinding{owner->physical_identity(),pool.address,owner->reservation().device_pool_bytes,pool.allocation_generation},owner,owner->guard());
        const auto input=fusion();profile=hip_mtp_input_fusion_profile_identity(input);
        for(const auto word:{owner->plan().forward_semantics.contract_identity,owner->plan().plan_identity,
            hip_mtp_lm_head_profile_identity(owner->model(),owner->tensors().lm_head),
            std::uint64_t{0x4d54504341535431ULL}, // durable cache BF16-cast contract v1
            std::uint64_t{0x4d545052415731ULL}})
            for(unsigned shift=0;shift<64;shift+=8) profile=(profile^((word>>shift)&255U))*1099511628211ULL;
        if(!profile) profile=1U;
    }
    HipMtpInputFusionRequest fusion() const {
        const auto device=[](MtpDeviceView v) {return HipMtpInputFusionView{v.address,v.bytes,v.allocation_generation};};
        const auto tensor=[](MtpTensorView v) {return HipMtpInputFusionView{v.runtime->address,v.runtime->bytes,v.runtime->allocation_generation};};
        HipMtpInputFusionRequest r;const auto& m=owner->model();const auto& t=owner->tensors();
        r.hidden_size=static_cast<std::uint32_t>(m.hidden_size);r.hc_count=static_cast<std::uint32_t>(m.hc_count);r.epsilon=m.rms_norm_epsilon;
        r.embedding_storage=r.hidden_storage=r.output_storage=HipMtpInputStorage::bf16;
        r.normalized_rounding=owner->budget().normalized_rounding;r.projection_rounding=owner->budget().projection_rounding;
        r.norm_weight_encoding=owner->shared_target().source.norm_weight_encoding;r.norm_encoding_admitted=true;
        r.arithmetic=owner->plan().forward_semantics.input_arithmetic;
        r.embedding=device(owner->view(HipMtpBuffer::embedding));r.wide_hidden=device(owner->view(HipMtpBuffer::wide_current));
        r.embedding_norm=tensor(t.enorm);r.hidden_norm=tensor(t.hnorm);r.packed_projection=tensor(t.eh_projection);
        r.projection_row_stride_bytes=(m.hidden_size*2U/32U)*34U;
        r.normalized_scratch=device(owner->view(HipMtpBuffer::normalized_input));r.projection_scratch=device(owner->view(HipMtpBuffer::projected_input));
        r.output=device(owner->view(HipMtpBuffer::fused_wide));return r;
    }
    MtpNativeContext context(std::uint64_t position) const {return {&owner->model(),&owner->plan(),&owner->tensors(),owner.get(),position};}
    // Stage gate of the current chain step: the head's cut word while this chain armed a device cut, else nullptr.
    // Only chain steps carry it (verify, prime and cache rows of the same session stay ungated).
    const std::uint32_t* step_halt() const {return cs.device_cut && draft?draft->armed_halt():nullptr;}
    void preflight(std::uint64_t position,std::uint32_t token,bool already_admitted=false,bool cache_only=false) const {
        require(!broken && !active && !current_hip_launch_context(),"MTP native input requires one healthy idle host protocol");
        std::optional<HipMtpResources::NativeValidationScope> local_validation;
        if(!already_admitted && !validation) local_validation.emplace(owner->admit_native_entry());
        const auto c=context(position);mtp_native::context(c);
        hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
        hip_check_message(hipStreamIsCapturing(static_cast<hipStream_t>(owner->stream()),&capture),"MTP capture query failed");
        require(capture==hipStreamCaptureStatusNone,"MTP native runtime is eager only");
        preflight_hip_mtp_embedding(c,token);preflight_hip_mtp_input_fusion(fusion());
        preflight_hip_mtp_hyper_mix(c,MtpHyperRole::attention);
        if(cache_only){preflight_hip_mtp_cache_rows(c);return;}
        preflight_hip_mtp_attention(c);
        preflight_hip_mtp_inject(c,MtpInjectRole::attention);preflight_hip_mtp_hyper_mix(c,MtpHyperRole::mlp);
        preflight_hip_mtp_route(c);preflight_hip_mtp_shared_expert(c);preflight_hip_mtp_routed_experts(c);
        preflight_hip_mtp_moe_combine(c);preflight_hip_mtp_inject(c,MtpInjectRole::mlp);
        preflight_hip_mtp_hyper_mix(c,MtpHyperRole::head);preflight_hip_mtp_lm_head(c);
    }
    void validate_ticket(const HipMtpTargetHiddenTicket& ticket) const {
        require(ticket.valid() && ticket.target_content_identity()==owner->shared_target().target_model_content_identity,
            "MTP target hidden is not an actual compatible committed ticket");
        ticket.admit_rotary_reader(owner->model().rotary_identity());
        const auto v=ticket.view();const auto& session=ticket.committed_session();
        require(v.bytes==owner->view(HipMtpBuffer::wide_current).bytes && v.address && v.allocation_generation &&
            ticket.source_position()<owner->context_capacity() && ticket.source_position()!=UINT64_MAX &&
            ticket.chunk_begin()<=ticket.source_position() && ticket.source_position()<ticket.chunk_end() &&
            session.next_position==ticket.chunk_end() && session.health==SerialSessionHealth::ready &&
            arithmetic_lineage_valid(session.arithmetic_lineage,session.next_position),"MTP target hidden width/frontier/history is invalid");
        const auto& actual=session.arithmetic_lineage.intervals.back();
        if(ticket.is_window()) {
            require(actual.producer==ArithmeticProducer::known_window_chunk && actual.begin==ticket.chunk_begin() &&
                actual.end==ticket.chunk_end(),"MTP target window ticket lacks its actual chunk history");
        } else if(ticket.is_prefill_block()) {
            require((actual.producer==ArithmeticProducer::prefill_chunk || actual.producer==ArithmeticProducer::known_window_chunk) &&
                actual.begin==ticket.chunk_begin() && actual.end==ticket.chunk_end() && ticket.source_position()+1U==ticket.chunk_end(),
                "MTP target prefill-block ticket lacks its actual block history");
        } else {
            require(ticket.chunk_begin()==ticket.source_position() && ticket.chunk_end()==ticket.source_position()+1U &&
                actual.producer==ArithmeticProducer::serial_row,"MTP target serial ticket frontier differs from its actual row");
        }
    }
    void copy(MtpDeviceView destination,MtpDeviceView source) {
        require(destination.bytes==source.bytes,"MTP copy extents differ");
        hip_check_message(hipMemcpyAsync(reinterpret_cast<void*>(destination.address),reinterpret_cast<const void*>(source.address),
            static_cast<std::size_t>(source.bytes),hipMemcpyDeviceToDevice,static_cast<hipStream_t>(owner->stream())),"MTP owned copy enqueue failed");
    }
    void failure() noexcept {
        if(owner->qsa_pool()) owner->qsa_pool()->cancel();
        if(batch_stream) {(void)hipStreamSynchronize(batch_stream);batch_stream=nullptr;}
        frontier_ring.reset(owner ? static_cast<hipStream_t>(owner->stream()) : nullptr);
        broken=true;active=false;cache_only_active=false;checkpoint.first_cache_reusable=false;primed_rows=0;owner->fail();validation.reset();
        device_seed={};
    }
    // The owner stream waits for every batch step enqueued for this chain (before completion or reuse).
    void batch_leave() {
        if(!batch_stream) return;
        if(!batch_exit) hip_check_message(hipEventCreateWithFlags(&batch_exit,hipEventDisableTiming),"MTP draft batch exit event");
        hip_check_message(hipEventRecord(batch_exit,batch_stream),"MTP draft batch exit record");
        hip_check_message(hipStreamWaitEvent(static_cast<hipStream_t>(owner->stream()),batch_exit,0),"MTP draft batch exit wait");
        batch_stream=nullptr;
    }
    ~Impl() {
        if(batch_stream) (void)hipStreamSynchronize(batch_stream);
        if(owner && owner->completion_deferred()) {try {owner->settle_deferred();} catch(...) {}}
        if(batch_entry) (void)hipEventDestroy(batch_entry);
        if(batch_exit) (void)hipEventDestroy(batch_exit);
    }
    void stage(const MtpForwardStepContext& call) {
        const auto& input=*call.cycle_input;
        require(active && !cache_only_active && step<native_steps.size() && call.step_index==step && call.step==native_steps[step] &&
            call.input_token==current.seed_token_id && call.target_position==current.seed_position &&
            call.predictor_position==current.hidden_source_position && call.plan_identity==owner->plan().plan_identity &&
            call.proposal_identity==owner->plan().proposal_identity && same_input(input,current),"MTP native dispatch order/input changed");
        require(current.hidden_source_position!=UINT64_MAX &&
            current.seed_position==current.hidden_source_position+1U &&
            call.predictor_position+1U==call.target_position,
            "MTP hidden source/cache position i requires logical seed i+1");
        const auto c=context(current.hidden_source_position);void* stream=owner->stream();
        switch(call.step) {
        case MtpDraftPlanStep::input_fusion:launch_hip_mtp_embedding(c,current.seed_token_id,stream);launch_hip_mtp_input_fusion(fusion(),stream);break;
        case MtpDraftPlanStep::attention_hyper_mix:launch_hip_mtp_hyper_mix(c,MtpHyperRole::attention,stream);break;
        case MtpDraftPlanStep::sparse_index_projection:launch_hip_mtp_indexer(c,stream);break;
        case MtpDraftPlanStep::sparse_attention:launch_hip_mtp_sparse_attention(c,stream);break;
        case MtpDraftPlanStep::attention_combine:launch_hip_mtp_inject(c,MtpInjectRole::attention,stream);break;
        case MtpDraftPlanStep::mlp_hyper_mix:launch_hip_mtp_hyper_mix(c,MtpHyperRole::mlp,stream);break;
        case MtpDraftPlanStep::routed_and_shared_moe:
            launch_hip_mtp_route(c,stream);launch_hip_mtp_shared_expert(c,stream);launch_hip_mtp_routed_experts(c,stream);
            launch_hip_mtp_moe_combine(c,stream);break;
        case MtpDraftPlanStep::mlp_combine:launch_hip_mtp_inject(c,MtpInjectRole::mlp,stream);break;
        case MtpDraftPlanStep::publish_next_state:copy(owner->view(HipMtpBuffer::wide_current),owner->view(HipMtpBuffer::wide_next));break;
        case MtpDraftPlanStep::output_head_mix:launch_hip_mtp_hyper_mix(c,MtpHyperRole::head,stream);break;
        case MtpDraftPlanStep::lm_head:launch_hip_mtp_lm_head(c,stream);break;
        }
        ++step;
    }
    void start(MtpDraftCycleInput input,const HipMtpTargetHiddenTicket* source,bool cache_only=false) {
        require(input.hidden_source_position==next_source && input.seed_position==next_source+1U &&
            input.seed_token_id<owner->model().vocab_size,"MTP source position/seed is not the next native row");
        require(!active && !validation,"MTP input cannot replace an active native admission");
        if(source) validate_ticket(*source);
        validation.emplace(owner->admit_native_entry());
        try {
            preflight(next_source,input.seed_token_id,false,cache_only);
            require(cache_only?stats.cache_only_rows!=UINT64_MAX:stats.full_forward_rows!=UINT64_MAX,
                "MTP completed row counter exhausted");
            if(source) validate_ticket(*source);
            require(epoch!=UINT64_MAX,"MTP native epoch exhausted");
            owner->mark_submitted();
        } catch(...) {validation.reset();throw;}
        ++epoch;
        active=true;cache_only_active=cache_only;step=0;current=input;
        try {if(source) copy(owner->view(HipMtpBuffer::wide_current),source->view());} catch(...) {failure();throw;}
    }
    std::uint32_t finish() {
        require(active && !cache_only_active && step==native_steps.size(),"MTP native output requested before all admitted steps");
        try {
            owner->complete();const auto logits=owner->view(HipMtpBuffer::logits);
            const auto token=selector->select(ExecutionBufferAddress{{},logits.address,logits.bytes,logits.allocation_generation},
                static_cast<std::uint32_t>(owner->model().vocab_size),current.hidden_source_position,epoch);
            active=false;++next_source;++stats.full_forward_rows;validation.reset();return token;
        } catch(...) {failure();throw;}
    }
    std::uint32_t run_current() {
        for(std::size_t i=0;i<native_steps.size();++i) {
            MtpForwardStepContext call;call.step=native_steps[i];call.step_index=static_cast<std::uint32_t>(i);
            call.input_token=current.seed_token_id;call.target_position=current.seed_position;call.predictor_position=current.hidden_source_position;
            call.proposal_identity=current.proposal_identity;call.plan_identity=owner->plan().plan_identity;call.cycle_input=&current;stage(call);
        }
        return finish();
    }
    HipMtpNativeRowResult teacher(const HipMtpTargetHiddenTicket& ticket,std::uint32_t token) {
        validate_ticket(ticket);require(ticket.source_position()==next_source,"MTP teacher row is not contiguous");
        if(last_target) {
            require_chain(*last_target,ticket);
            require(last_teacher_next_input && *last_teacher_next_input==ticket.input_token(),"MTP prior teacher pair differs from the actual next target input");
        } else require(next_source==ticketless_frontier,"MTP initial history must start at source zero");
        const auto v=owner->view(HipMtpBuffer::wide_current);
        MtpDraftCycleInput input{owner->plan().proposal_identity,0U,ticket.committed_session().runtime_compatibility_identity,
            token,next_source+1U,next_source,v.address,owner->plan().state.state_width,2U,v.allocation_generation};
        start(input,&ticket);
        try {
            const auto selected=run_current();last_target=ticket;last_teacher_next_input=token;
            if(owner->qsa_pool()) owner->qsa_pool()->commit(true,next_source);
            return {input.hidden_source_position,input.seed_position,profile,selected,static_cast<std::uint32_t>(native_steps.size()),
                owner->view(HipMtpBuffer::wide_current),owner->view(HipMtpBuffer::logits),true};
        } catch(...) {failure();throw;}
    }
    void teacher_cache(const HipMtpTargetHiddenTicket& ticket,std::uint32_t token) {
        validate_ticket(ticket);require(ticket.source_position()==next_source,"MTP teacher cache row is not contiguous");
        if(last_target) {
            require_chain(*last_target,ticket);
            require(last_teacher_next_input && *last_teacher_next_input==ticket.input_token(),
                "MTP prior cache teacher pair differs from the actual next target input");
        } else require(next_source==ticketless_frontier,"MTP initial cache history must start at source zero");
        const auto v=owner->view(HipMtpBuffer::wide_current);
        MtpDraftCycleInput input{owner->plan().proposal_identity,0U,ticket.committed_session().runtime_compatibility_identity,
            token,next_source+1U,next_source,v.address,owner->plan().state.state_width,2U,v.allocation_generation};
        // Copy the authoritative wide source on every teacher row. No previous
        // predictor-wide result, logits or scratch payload is a cache input.
        start(input,&ticket,true);
        try {
            require(current.hidden_source_position!=UINT64_MAX &&
                current.seed_position==current.hidden_source_position+1U,
                "MTP cache-only source i requires logical seed i+1");
            const auto c=context(current.hidden_source_position);void* stream=owner->stream();
            launch_hip_mtp_embedding(c,current.seed_token_id,stream);
            cache_row_front(c,stream);
            launch_hip_mtp_cache_rows(c,stream);
            owner->complete();
            active=false;cache_only_active=false;++next_source;++stats.cache_only_rows;validation.reset();
            if(owner->qsa_pool()) owner->qsa_pool()->commit(true,next_source);
            last_target=ticket;last_teacher_next_input=token;
        } catch(...) {failure();throw;}
    }
    void reuse_first_teacher_cache(const HipMtpReplayRow& row) {
        // The only caller is reconciliation after its full metadata admission.
        // The proof is private and minted after the first full proposal row's
        // native completion and finite selector, never by predicted-token match.
        require(!broken && !active && !validation && next_source==checkpoint.position &&
            spec::resident_first_cache_matches(checkpoint,row.hidden,row.next_input_token),
            "MTP first cache reuse lacks its actual completed proposal source proof");
        validate_ticket(row.hidden);
        if(last_target) {
            require_chain(*last_target,row.hidden);
            require(last_teacher_next_input && *last_teacher_next_input==row.hidden.input_token(),
                "MTP reused cache teacher pair differs from the actual preceding input");
        } else require(next_source==ticketless_frontier,"MTP reused initial cache history must start at source zero");
        owner->require_idle();
        require(stats.cache_reused_rows!=UINT64_MAX,"MTP reused cache row counter exhausted");
        ++next_source;++stats.cache_reused_rows;
        if(owner->qsa_pool()) owner->qsa_pool()->commit(true,next_source);
        last_target=row.hidden;last_teacher_next_input=row.next_input_token;
    }
    // Batched teacher cache rows: same per-row launches as teacher_cache, one
    // admission and one completion for the whole contiguous run.
    // defer: the rows stay queued; the next chain on this stream (or any other owner entry) completes them.
    void teacher_cache_rows(std::span<const HipMtpReplayRow> rows,bool fast_cache=false,bool defer=false) {
        if(rows.empty()) return;
        require(!active && !validation && stats.cache_only_rows<=UINT64_MAX-rows.size(),"MTP batched cache rows require an idle owner");
        for(const auto& row:rows) row.hidden.admit_rotary_reader(owner->model().rotary_identity());
        validation.emplace(owner->admit_native_entry());
        try {
            for(std::size_t i=0;i<rows.size();++i) {
                const auto& row=rows[i];validate_ticket(row.hidden);
                require(row.hidden.source_position()==next_source+i,"MTP teacher cache row is not contiguous");
                if(i) {
                    require_chain(rows[i-1U].hidden,row.hidden);
                    require(rows[i-1U].next_input_token==row.hidden.input_token(),"MTP prior cache teacher pair differs from the actual next target input");
                } else if(last_target) {
                    require_chain(*last_target,row.hidden);
                    require(last_teacher_next_input && *last_teacher_next_input==row.hidden.input_token(),
                        "MTP prior cache teacher pair differs from the actual next target input");
                } else require(next_source==ticketless_frontier,"MTP initial cache history must start at source zero");
                preflight(row.hidden.source_position(),row.next_input_token,true,true);
            }
            owner->mark_submitted();
        } catch(...) {validation.reset();throw;}
        active=true;cache_only_active=true;
        try {
            void* stream=owner->stream();
            for(const auto& row:rows) {
                const auto c=context(row.hidden.source_position());
                copy(owner->view(HipMtpBuffer::wide_current),row.hidden.view());
                launch_hip_mtp_embedding(c,row.next_input_token,stream);cache_row_front(c,stream);
                launch_hip_mtp_cache_rows(c,stream,fast_cache);
            }
            if(defer) owner->defer_completion(); else owner->complete();
            active=false;cache_only_active=false;next_source+=rows.size();stats.cache_only_rows+=rows.size();validation.reset();
            if(owner->qsa_pool()) owner->qsa_pool()->commit(true,next_source);
            last_target=rows.back().hidden;last_teacher_next_input=rows.back().next_input_token;
        } catch(...) {failure();throw;}
    }
    // The device feeds each selected token into the next proposal. Supported cuts
    // run in the selector; a host-only keep callback still needs each reply.
    // The draft chain in phases (chain() runs them in order; a cohort interleaves the phases of several
    // sessions, each on its own stream): begin, then per step launch and decide, then finish.
    // requested, depth, k, stop and policy: spec::MtpDraftChainSteps (include/strix/spec/mtp/mtp_depth_policy.hpp).
    std::function<void(std::uint32_t, std::uint32_t)> draft_token_hint;
    struct ChainState : spec::MtpDraftChainSteps {
        float min_probability=0.0F;
        std::function<bool(std::span<const float>)> keep;
        std::span<const std::uint32_t> lookup_prefix;
        spec::MtpConfidenceDepth confidence_depth;
        bool device_draft=false;
        // The confidence cut runs in the draft head (arm_cut): no host wait per step, one read at chain_finish.
        bool device_cut=false;
        spec::MtpDraftCut cut{};
        spec::MtpDraftSchedule schedule{};
        // Steps launched past the last one whose cut the host has checked (device cut only).
        std::uint32_t cut_ahead=0;
        const std::uint16_t* hidden=nullptr;
    } cs;
    std::vector<std::uint32_t> chain(std::uint32_t depth,float min_probability,
        const std::function<bool(std::span<const float>)>& keep_drafting) {
        if(!chain_begin(depth,min_probability,keep_drafting)) return {};
        spec::run_resident_draft_chain_steps([&] { return chain_launch_step(); }, [&] { return chain_after_step(); });
        return chain_finish();
    }
    // False: nothing to draft (depth 0).
    bool chain_begin(std::uint32_t depth,float min_probability,const std::function<bool(std::span<const float>)>& keep_drafting,
        std::span<const std::uint32_t> lookup_prefix={},spec::MtpConfidenceDepth confidence_depth={},spec::MtpDepthPolicy policy={},
        const spec::MtpDraftSchedule& schedule={}) {
        require(draft && checkpoint.live() && !active && !validation && candidates.empty() &&
            depth<=owner->budget().maximum_candidate_depth,"MTP draft chain requires a fresh bounded proposal");
        require(lookup_prefix.empty() || (lookup_prefix.size()<depth && (!sampler || !sampler->coupled())),
            "MTP lookup prefix needs a remaining head step under greedy or rejection sampling");
        require(!confidence_depth.enabled() || (!sampler && depth<=confidence_depth.limit(depth)),
            "MTP confidence depth requires a bounded greedy head chain");
        sampled.clear();
        if(!depth) {owner->settle_deferred();return false;}
        if(policy.fixed()) {
            require(!sampler && !draft->records_runner_up() && depth<=policy.fixed_depth,
                "fixed MTP depth requires greedy device-fed drafting without draft readback diagnostics");
        }
        require(stats.full_forward_rows<=UINT64_MAX-depth && epoch!=UINT64_MAX,"MTP draft chain counters exhausted");
        checkpoint.anchor->admit_rotary_reader(owner->model().rotary_identity());
        // Deferred teacher cache rows of the last reconciliation run first on this stream; the chain's
        // completion reads their first-error status with its own.
        validation.emplace(owner->admit_native_entry(true));
        try {
            for(std::uint32_t k=0;k<depth;++k) {
                const auto input=k==0U?checkpoint.pending:k<=lookup_prefix.size()?lookup_prefix[k-1U]:0U;
                preflight(next_source+k,input,true);
            }
            validate_ticket(*checkpoint.anchor);owner->mark_submitted();
        } catch(...) {validation.reset();throw;}
        ++epoch;active=true;
        try {
            void* stream=owner->stream();
            if(device_seed.packet) device_seed.feedback->wait_for_packet(stream,device_seed.target_event.get());
            cs=ChainState{};cs.requested=cs.depth=depth;cs.min_probability=min_probability;cs.keep=keep_drafting;cs.policy=policy;
            cs.lookup_prefix=lookup_prefix;cs.confidence_depth=confidence_depth;
            cs.hidden=reinterpret_cast<const std::uint16_t*>(owner->view(HipMtpBuffer::hidden0).address);
            copy(owner->view(HipMtpBuffer::wide_current),checkpoint.anchor->view());
            draft->begin_chain();
            // The greedy head consumes the confidence threshold and frozen estimator: the head decides the
            // cut on the device (same rule and order as chain_after_step's host branch, MtpDraftCut).
            // STRIX_MTP_DEVICE_CUT=0 keeps the host wait per step. Every stage of the steps after a cut exits at entry
            // on the cut word (step_halt), so queued steps past a cut cost only their launches.
            // STRIX_MTP_DEVICE_CUT_AHEAD: after launching step k the host waits for step k - ahead (or a cut) only.
            // Default (0): the chain depth, i.e. no wait inside the chain and one read at chain_finish; 1..16 keeps a
            // bounded lookahead.
            // An unset switch arms the cut only with the confidence cut: an armed member leaves the shared Q8 draft
            // head rows of a multi-session draft batch (draft_q8_shared_members), which costs served Q4_K FAST C4
            // 159.6 -> 143.1 tok/s (same binary, quiet node). Setting the switch (1 or 0) decides it everywhere.
            static const bool device_cut=envcfg::flag("STRIX_MTP_DEVICE_CUT",true);
            static const bool explicit_cut=envcfg::lookup_unrecorded("STRIX_MTP_DEVICE_CUT")!=nullptr;
            static const auto cut_ahead_setting=envcfg::integer("STRIX_MTP_DEVICE_CUT_AHEAD",0);
            const bool cost_cut=schedule.kind!=spec::MtpDraftSchedule::Kind::off && lookup_prefix.empty() &&
                depth<=spec::MtpDraftSchedule::max_depth;
            cs.cut=spec::make_mtp_draft_cut(confidence_depth.enabled(),confidence_depth.threshold(),min_probability,depth);
            if(cost_cut) cs.cut.flags|=spec::MtpDraftCut::schedule;
            // The paired chain must issue exactly the same number of transfers on both
            // ranks. Use the existing host decision on the merged probability, never
            // speculative submissions past a device cut with timing-dependent lookahead.
            cs.device_cut=!draft->paired_selector() && device_cut && (confidence_depth.enabled() || explicit_cut) &&
                cs.cut.armed() && !sampler && !policy.fixed() &&
                !draft->records_runner_up() && (!keep_drafting || cost_cut);
            cs.cut_ahead=spec::mtp_device_cut_ahead(cut_ahead_setting,depth);
            if(cs.device_cut) {
                cs.schedule=schedule;
                draft->arm_cut(cs.cut,stream,cs.schedule);
            }
            cs.device_draft=sampler && device_draft_sampling_enabled(sampler->policy());
            if(cs.device_draft) {
                if(!draft_device) draft_device=std::make_unique<HipTokenDraftSamplerDevice>(draft->capacity(),
                    std::max<std::uint32_t>(owner->budget().maximum_candidate_depth,1U));
                draft_device->set_vocabulary(draft->host_ids(),draft->stats().rows,stream);
            }
            ple_window_warm::begin(checkpoint.pending); // STRIX_PLE_WINDOW_WARM: verify row 0
            return true;
        } catch(...) {failure();throw;}
    }
    // Enqueues step k; false when the chain has no step left.
    bool chain_launch_step(bool recording=false, bool use_frontier_ring=false, bool use_device_frontier=false) {
        if(cs.stop || cs.k>=cs.requested) return false;
        try {
            void* stream=owner->stream();
            const auto* hidden=cs.hidden;
            const bool device_draft=cs.device_draft;
            const auto k=cs.k;
            const bool ring_frontier=recording && use_frontier_ring && frontier_ring.device!=nullptr;
            const bool device_frontier=recording && !ring_frontier && use_device_frontier && fixed_frontier_device!=nullptr;
            {
                auto c=context(next_source+k);c.halt=step_halt();
                if(ring_frontier) {
                    require(k<spec::kMtpFrontierMaxPositions,
                        "MTP frontier ring position index out of range");
                    if(k==0U) {
                        hipLaunchKernelGGL(mtp_resolve_frontier_kernel,dim3(1),dim3(1),0,
                            static_cast<hipStream_t>(stream),frontier_ring.device);
                        hip_check_message(hipGetLastError(),"MTP frontier ring resolve kernel launch failed");
                    }
                    c.device_position=&frontier_ring.device->active.positions[k];
                } else if(device_frontier) {
                    require(k<FixedChainFrontier::kMaxPositions,
                        "MTP fixed-chain frontier position index out of range");
                    c.device_position=&fixed_frontier_device->positions[k];
                }
                if(k && k<=cs.lookup_prefix.size()) launch_hip_mtp_embedding(c,cs.lookup_prefix[k-1U],stream);
                else if(k) launch_hip_mtp_embedding_device(c,draft->device_token(k-1U),stream);
                else if(ring_frontier) launch_hip_mtp_embedding_device(c,&frontier_ring.device->active.token0,stream);
                else if(device_seed.packet) {
                    c.continuation=device_seed.continuation();
                    const std::uint32_t* token=nullptr;
                    launch_hip_mtp_embedding_rows({&c,1U},{&token,1U},{&checkpoint.pending,1U},stream);
                } else if(device_seed.input) launch_hip_mtp_embedding_device(c,device_seed.input.get(),stream);
                else if(device_frontier) launch_hip_mtp_embedding_device(c,&fixed_frontier_device->token0,stream);
                else launch_hip_mtp_embedding(c,checkpoint.pending,stream);
                auto input=fusion();input.halt=c.halt;
                if(!forms.fusion) launch_hip_mtp_input_fusion(input,stream);
                else launch_hip_mtp_input_fusion_draft(input,stream);
                stage_mark(0);
                hyper(c,MtpHyperRole::attention,stream);stage_mark(1);
                launch_hip_mtp_indexer(c,stream);stage_mark(2);
                if(!forms.attention) launch_hip_mtp_sparse_attention(c,stream);
                else launch_hip_mtp_sparse_attention_draft(c,stream,
                    draft_trunk && draft_trunk->trunk()==spec::DraftTrunk::all ? draft_trunk : nullptr);
                stage_mark(3);
                launch_hip_mtp_inject(c,MtpInjectRole::attention,stream);stage_mark(4);
                hyper(c,MtpHyperRole::mlp,stream);stage_mark(5);
                launch_hip_mtp_route(c,stream);stage_mark(6);
                if(!forms.moe) {
                    launch_hip_mtp_shared_expert(c,stream);launch_hip_mtp_routed_experts(c,stream);launch_hip_mtp_moe_combine(c,stream);
                } else {auto moe=fast_moe();moe.halt=c.halt;launch_hip_mtp_fast_moe(moe,stream,draft_trunk);}
                stage_mark(7);
                const std::span<const MtpNativeContext> row(&c,1);
                if(c.halt && !stage_hook) {
                    launch_hip_mtp_inject_rows(row,MtpInjectRole::mlp,stream,true);
                } else {
                    launch_hip_mtp_inject(c,MtpInjectRole::mlp,stream);stage_mark(8);
                    if(c.halt) launch_hip_mtp_publish_next_rows(row,stream);
                    else copy(owner->view(HipMtpBuffer::wide_current),owner->view(HipMtpBuffer::wide_next));
                }
                stage_mark(9);
                if(k<cs.lookup_prefix.size()) {
                    // This step only builds the causal state for the next input.
                    draft->record_token(k,cs.lookup_prefix[k]);
                    return true;
                }
                hyper(c,MtpHyperRole::head,stream);stage_mark(10);
                draft->launch(hidden,k,stream);stage_mark(11);
                if(device_draft) {
                    // The sampled token overwrites the argmax in the step's slot before the next step reads it.
                    const auto t0=std::chrono::steady_clock::now();
                    draft_device->step(*sampler,k-static_cast<std::uint32_t>(cs.lookup_prefix.size()),
                        draft->logits(),next_source+k+2U,draft->device_token_slot(k),stream);
                    if(sample_timing_enabled()) record_sample_timing(SampleTimingKind::draft,1U,0.0,
                        std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(),1U);
                } else if(sampler) {
                    // Draft k proposes the token at next_source + k + 2 (row k's seed sits at next_source + k + 1).
                    const auto t0=std::chrono::steady_clock::now();
                    draft->read_logits(draft_logits);
                    const auto t1=std::chrono::steady_clock::now();
                    sampled.push_back(sampler->draft(draft_logits,draft->host_ids(),next_source+k+2U));
                    if(sample_timing_enabled()) record_sample_timing(SampleTimingKind::draft,1U,
                        std::chrono::duration<double>(t1-t0).count(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now()-t1).count(),1U);
                    draft->set_token(k,sampled.back().token,stream);
                }
            }
            host_phase_mark("2l draft step launch");
            return true;
        } catch(...) {if(!recording) failure();throw;}
    }
    // After step k: the minimum-probability / keep test (waits for the step when one applies); false stops.
    bool chain_after_step() {
        try {
            const auto k=cs.k;
            if(k<cs.lookup_prefix.size()) {++cs.k;return true;}
            if(cs.device_cut) {
                ++cs.k;
                // A cut published by the head stops further launches; launched steps past it exit on the device
                // word. With steps 0..k launched, the host waits for step k - ahead (a head step) or a cut before
                // launching step k + 1, while steps up to k stay queued. chain_finish folds the final depth in.
                if(spec::mtp_device_cut_waits(cs.cut_ahead,cs.k,cs.requested)) {
                    const auto checked=cs.k-1U-cs.cut_ahead;
                    if(checked>=cs.lookup_prefix.size()) {
                        draft->wait_step_or_cut(checked,batch_stream?static_cast<void*>(batch_stream):owner->stream());
                        host_phase_mark("2w draft step wait");
                    }
                }
                if(cs.cut_ahead<cs.requested && draft->cut()) {cs.stop=true;return false;}
                return cs.k<cs.requested;
            }
            if(cs.confidence_depth.enabled()) {
                draft->wait_step(k,batch_stream?static_cast<void*>(batch_stream):owner->stream());
                if(!cs.confidence_depth.accepts(draft->probability(k))) {
                    ++cs.k;cs.depth=k;cs.stop=true;return false;
                }
            }
            // The wait placement is spec::mtp_draft_chain_after_step's (driven by the host fixture too).
            return spec::mtp_draft_chain_after_step(cs,cs.min_probability>0.0F || bool(cs.keep),[&](std::uint32_t k) {
                if(!sampler || cs.device_draft) draft->wait_step(k,batch_stream?static_cast<void*>(batch_stream):owner->stream());
                host_phase_mark("2w draft step wait");
                if(ple_window_warm::enabled()) ple_window_warm::draft(k,draft->step_token(k)); // verify row k + 1
                if (draft_token_hint && !sampler) draft_token_hint(k, draft->step_token(k));
            },[&](std::uint32_t k) {
                if(cs.min_probability>0.0F && draft->probability(k)<cs.min_probability) return false;
                if(cs.keep) {
                    probabilities.resize(k+1U);runner_ups.resize(k+1U);
                    for(std::uint32_t j=0;j<=k;++j) {probabilities[j]=draft->probability(j);runner_ups[j]=draft->runner_up_probability(j);}
                    if(!cs.keep(probabilities)) return false;
                }
                return true;
            });
        } catch(...) {failure();throw;}
    }
    struct FrontierRingOwner {
        std::unique_ptr<spec::MtpFrontierRing,void(*)(spec::MtpFrontierRing*)> host{
            nullptr,[](spec::MtpFrontierRing* p){ if(p) (void)hipHostFree(p); }};
        std::unique_ptr<spec::MtpFrontierRing,void(*)(spec::MtpFrontierRing*)> device_alloc{
            nullptr,[](spec::MtpFrontierRing* p){ if(p) (void)hipFree(p); }};
        spec::MtpFrontierRing* device=nullptr;
        std::array<hipEvent_t,spec::kMtpFrontierRingDepth> slot_done{};
        std::array<bool,spec::kMtpFrontierRingDepth> slot_used{};
        std::uint64_t host_cursor=0U;
        std::uint64_t generation=0U;
        bool uma=false;

        ~FrontierRingOwner() {
            for(std::size_t i=0;i<slot_done.size();++i) {
                if(slot_used[i] && slot_done[i]) (void)hipEventSynchronize(slot_done[i]);
                if(slot_done[i]) (void)hipEventDestroy(slot_done[i]);
            }
        }
        void ensure(hipStream_t stream) {
            if(device) return;
            for(auto& ev:slot_done) {
                if(!ev) hip_check_message(hipEventCreateWithFlags(&ev,hipEventDisableTiming),
                    "MTP frontier ring retirement event failed");
            }
            int dev_id=0,integrated=0;
            if(hipGetDevice(&dev_id)==hipSuccess &&
               hipDeviceGetAttribute(&integrated,hipDeviceAttributeIntegrated,dev_id)==hipSuccess) {
                uma=(integrated!=0);
            } else {
                (void)hipGetLastError();
                uma=false;
            }
            if(uma) {
                void* raw_host=nullptr;
                hip_check_message(hipHostMalloc(&raw_host,sizeof(spec::MtpFrontierRing),
                    hipHostMallocMapped|hipHostMallocCoherent),"MTP frontier ring UMA allocation failed");
                std::memset(raw_host,0,sizeof(spec::MtpFrontierRing));
                host.reset(static_cast<spec::MtpFrontierRing*>(raw_host));
                void* raw_dev=nullptr;
                hip_check_message(hipHostGetDevicePointer(&raw_dev,raw_host,0),
                    "MTP frontier ring UMA device view failed");
                device=static_cast<spec::MtpFrontierRing*>(raw_dev);
            } else {
                void* raw_host=nullptr;
                hip_check_message(hipHostMalloc(&raw_host,sizeof(spec::MtpFrontierRing),hipHostMallocDefault),
                    "MTP frontier ring staging allocation failed");
                std::memset(raw_host,0,sizeof(spec::MtpFrontierRing));
                host.reset(static_cast<spec::MtpFrontierRing*>(raw_host));
                void* raw_dev=nullptr;
                hip_check_message(hipMalloc(&raw_dev,sizeof(spec::MtpFrontierRing)),
                    "MTP frontier ring device allocation failed");
                device_alloc.reset(static_cast<spec::MtpFrontierRing*>(raw_dev));
                hip_check_message(hipMemsetAsync(raw_dev,0,sizeof(spec::MtpFrontierRing),stream),
                    "MTP frontier ring device clear failed");
                device=device_alloc.get();
            }
            static std::atomic<std::uint64_t> next_gen{1U};
            generation=next_gen.fetch_add(1U,std::memory_order_relaxed);
        }
        std::uint32_t stage(const spec::MtpFrontierRingSlot& slot,hipStream_t stream) {
            const auto idx=spec::mtp_frontier_ring_slot_index(host_cursor);
            if(slot_used[idx]) {
                hip_check_message(hipEventSynchronize(slot_done[idx]),
                    "MTP frontier ring slot retirement wait failed");
            }
            auto& dst=host->slots[idx];
            dst.expected_pos0=slot.expected_pos0;
            dst.device_token0=slot.device_token0;
            dst.fallback_token0=slot.fallback_token0;
            dst.continuation=slot.continuation;
            __atomic_store_n(&dst.depth,slot.depth,__ATOMIC_RELEASE);
            if(!uma) {
                hip_check_message(hipMemcpyAsync(&device->slots[idx],&host->slots[idx],
                    sizeof(spec::MtpFrontierRingSlot),hipMemcpyHostToDevice,stream),
                    "MTP frontier ring slot upload failed");
            }
            return idx;
        }
        void commit_launch(std::uint32_t idx,hipStream_t stream) {
            hip_check_message(hipEventRecord(slot_done[idx],stream),
                "MTP frontier ring slot event record failed");
            slot_used[idx]=true;
            ++host_cursor;
        }
        void reset(hipStream_t stream) noexcept {
            if(!device) return;
            if(stream) (void)hipStreamSynchronize(stream);
            else for(std::size_t i=0;i<slot_done.size();++i)
                if(slot_used[i] && slot_done[i]) (void)hipEventSynchronize(slot_done[i]);
            slot_used.fill(false);
            host_cursor=0U;
            if(host) host->device_cursor=0U;
            if(!uma) (void)hipMemset(device,0,sizeof(std::uint64_t));
        }
    } frontier_ring;
    struct FixedChainFrontier {
        static constexpr std::size_t kMaxPositions = 16U;
        std::uint64_t positions[kMaxPositions];
        std::uint32_t token0;
        std::uint32_t reserved;
    };
    std::unique_ptr<FixedChainFrontier,void(*)(FixedChainFrontier*)> fixed_frontier_host{
        nullptr,[](FixedChainFrontier* p){ if(p) (void)hipHostFree(p); }};
    const FixedChainFrontier* fixed_frontier_device=nullptr;
    std::uint64_t fixed_frontier_generation=0U;
    HipMtpWindowGraph fixed_graph;
    void ensure_fixed_frontier() {
        if(fixed_frontier_host) return;
        void* host=nullptr;
        hip_check_message(hipHostMalloc(&host,sizeof(FixedChainFrontier),hipHostMallocMapped|hipHostMallocCoherent),
            "MTP fixed-chain frontier allocation failed");
        fixed_frontier_host.reset(static_cast<FixedChainFrontier*>(host));
        *fixed_frontier_host={};
        void* dev=nullptr;
        hip_check_message(hipHostGetDevicePointer(&dev,host,0),"MTP fixed-chain frontier device view failed");
        fixed_frontier_device=static_cast<const FixedChainFrontier*>(dev);
        static std::atomic<std::uint64_t> next_gen{1U};
        fixed_frontier_generation=next_gen.fetch_add(1U,std::memory_order_relaxed);
    }
    void enqueue_resident_fixed_chain() {
        require(active && cs.policy.fixed() && !batch_stream && cs.k==0U,
            "MTP fixed-chain graph requires an unlaunched resident draft");
        const auto work=[&](bool recording, bool ring_frontier, bool device_frontier) {
            while(chain_launch_step(recording, ring_frontier, device_frontier) && chain_after_step()) {}
        };
        // A paired selector owns a separate four-phase replay. Its exchange
        // is submitted from the host once per actual proposal, never nested.
        if(!spec::mtp_window_graph_enabled() || owner->qsa_pool() || draft->paired_selector()) {
            work(false, false, false);
            return;
        }
        const auto view=owner->view(HipMtpBuffer::wide_current);
        const auto stream=static_cast<hipStream_t>(owner->stream());
        const bool use_frontier_ring=spec::mtp_frontier_ring_enabled() && cs.lookup_prefix.empty() &&
            cs.depth>0U && cs.depth<=spec::kMtpFrontierMaxPositions;
        const bool use_device_frontier=!use_frontier_ring && !device_seed.packet && cs.lookup_prefix.empty() &&
            cs.depth<=FixedChainFrontier::kMaxPositions;
        if(use_frontier_ring) {
            frontier_ring.ensure(stream);
        } else if(use_device_frontier) {
            ensure_fixed_frontier();
            for(std::uint32_t k=0;k<cs.depth;++k) fixed_frontier_host->positions[k]=next_source+k;
            fixed_frontier_host->token0=checkpoint.pending;
            std::atomic_thread_fence(std::memory_order_release);
        }
        const spec::MtpWindowGraphKey key{cs.depth,draft->stats().rows,owner->context_capacity(),
            owner->physical_identity(),owner->plan().plan_identity,view.allocation_generation,
            {view.address,reinterpret_cast<std::uintptr_t>(draft->device_token(0)),
                use_frontier_ring?reinterpret_cast<std::uintptr_t>(&frontier_ring.device->active.token0):
                device_seed.packet?reinterpret_cast<std::uintptr_t>(device_seed.packet.get()):
                device_seed.input?reinterpret_cast<std::uintptr_t>(device_seed.input.get()):
                use_device_frontier?reinterpret_cast<std::uintptr_t>(&fixed_frontier_device->token0):0U},
            use_frontier_ring?spec::MtpWindowFrontierSource::continuation_packet:
            use_device_frontier?spec::MtpWindowFrontierSource::device_frontier:
                spec::MtpWindowFrontierSource::host_scalars,
            use_frontier_ring?reinterpret_cast<std::uintptr_t>(frontier_ring.device):
            use_device_frontier?reinterpret_cast<std::uintptr_t>(fixed_frontier_device):0U,
            use_frontier_ring?frontier_ring.generation:
            use_device_frontier?fixed_frontier_generation:0U};
        const spec::MtpWindowFrontier frontier{next_source,device_seed.input?0U:checkpoint.pending,
            device_seed.expected.epoch};
        const auto launch_graph=[&] {
            if(use_frontier_ring) {
                const auto slot=spec::make_mtp_frontier_ring_slot(next_source,checkpoint.pending,cs.depth,
                    device_seed.packet?device_seed.continuation():spec::MtpContinuationRead{},
                    device_seed.packet?nullptr:device_seed.input.get());
                const auto idx=frontier_ring.stage(slot,stream);
                fixed_graph.launch(stream);
                frontier_ring.commit_launch(idx,stream);
            } else {
                fixed_graph.launch(stream);
            }
        };
        switch(fixed_graph.action(key,frontier)) {
        case spec::MtpWindowGraphAction::replay:
            launch_graph();
            cs.k=cs.depth;
            return;
        case spec::MtpWindowGraphAction::capture:
            if(fixed_graph.record(key,frontier,stream,[&]{work(true, use_frontier_ring, use_device_frontier);})) {
                launch_graph();
                return;
            }
            cs.k=0U;
            break;
        case spec::MtpWindowGraphAction::eager:
            break;
        }
        work(false, false, false);
    }

    std::shared_ptr<std::uint32_t> joined_status;
    std::shared_ptr<void> joined_event;
    bool joined_pending=false;

    HipMtpResidentDraft chain_resident() {
        require(active && cs.policy.fixed() && !batch_stream && cs.depth && cs.k==cs.depth && !joined_pending,
            "MTP resident handoff requires a complete fixed-chain submission");
        if(!joined_status) {
            void* status=nullptr;
            hip_check_message(hipHostMalloc(&status,2U*sizeof(std::uint32_t),hipHostMallocDefault),
                "MTP joined status allocation failed");
            joined_status={static_cast<std::uint32_t*>(status),[](auto* p){(void)hipHostFree(p);}};
        }
        if(!joined_event) {
            hipEvent_t event=nullptr;
            hip_check_message(hipEventCreateWithFlags(&event,hipEventDisableTiming),"MTP draft readiness event failed");
            joined_event={event,[](void* p){(void)hipEventDestroy(static_cast<hipEvent_t>(p));}};
        }
        owner->enqueue_joined_status(joined_status.get());
        const auto event=static_cast<hipEvent_t>(joined_event.get());
        hip_check_message(hipEventRecord(event,static_cast<hipStream_t>(owner->stream())),"MTP draft readiness record failed");
        joined_pending=true;
        return {draft->device_token(0),cs.depth,next_source+1U,event,{}};
    }
    std::vector<std::uint32_t> chain_finish(bool joined=false) {
        try {
            batch_leave();
            auto depth=cs.depth;
            const bool device_draft=cs.device_draft;
            require(joined==joined_pending,"MTP chain completion does not match its submission");
            if(joined) owner->complete_joined(joined_status.get()); else owner->complete();
            joined_pending=false;
            // The one host read of the device cut (chain depth plus one; 0: the chain ran to its requested depth).
            if(cs.device_cut) if(const auto cut=draft->cut()) {
                require(cut-1U<=cs.k,"MTP device cut exceeds the launched chain");
                depth=cs.depth=cut-1U;
            }
            if(device_draft) {
                const auto prefix=static_cast<std::uint32_t>(cs.lookup_prefix.size());
                draft_device->finish(*sampler,depth-prefix,sampled);
                for(std::uint32_t k=prefix;k<depth;++k) draft->record_token(k,sampled[k-prefix].token);
            }
            const auto executed=cs.device_cut ? draft->completed_steps() : cs.k;
            require(executed>=depth && executed<=cs.k,"MTP chain completion count differs from the accepted draft depth");
            auto tokens=draft->read(executed);
            tokens.resize(depth);
            for(std::uint32_t k=0;k<depth;++k) {
                ple_window_warm::draft(k,tokens[k]); // rows not warmed per step
                if (draft_token_hint) draft_token_hint(k, tokens[k]);
            }
            probabilities.resize(depth);runner_ups.resize(depth);
            for(std::uint32_t k=0;k<depth;++k) {probabilities[k]=draft->probability(k);runner_ups[k]=draft->runner_up_probability(k);}
            // STRIX_MTP_DRAFT_LOG=1: every proposal (chain start position, step, token, probability bits and
            // runner-up probability bits, zero unless the head reduces runner-ups) on stderr.
            static const bool log_drafts=envcfg::lookup_unrecorded("STRIX_MTP_DRAFT_LOG")!=nullptr;
            // With STRIX_MTP_DRAFT_TOP2=1 each line also carries the step's runner-up token and probability.
            if(log_drafts && cs.device_cut)
                std::fprintf(stderr,"strix-mtp-device-cut/v1 at=%llu requested=%u submitted=%u executed=%u depth=%u flags=%u\n",
                    static_cast<unsigned long long>(next_source),cs.requested,cs.k,executed,depth,cs.cut.flags);
            if(log_drafts) for(std::uint32_t k=0;k<depth;++k) {
                std::uint32_t bits=0,bits2=0;std::memcpy(&bits,&probabilities[k],sizeof(bits));std::memcpy(&bits2,&runner_ups[k],sizeof(bits2));
                std::uint32_t second=0;float q=0.0F;
                if(draft->runner_up(k,second,q)) std::fprintf(stderr,"draft at=%llu k=%u token=%u p=%08x p2=%08x t2=%u q2=%.6f p1=%.6f\n",
                    static_cast<unsigned long long>(next_source),k,tokens[k],bits,bits2,second,q,probabilities[k]);
                else std::fprintf(stderr,"draft at=%llu k=%u token=%u p=%08x p2=%08x\n",static_cast<unsigned long long>(next_source),k,tokens[k],bits,bits2);
            }
            active=false;next_source+=executed;stats.full_forward_rows+=executed;validation.reset();
            // Row zero is the pending cycle input at base_source, as in read_greedy_token.
            checkpoint.first_cache_reusable=true;candidates=tokens;return tokens;
        } catch(...) {failure();throw;}
    }
    // Batched prompt priming (STRIX_MTP_PRIME_ROWS): up to STRIX_MTP_PRIME_BATCH rows per launch on the production draft branch, each row
    // with the one-row kernels' arithmetic (embedding row load, draft input fusion, draft attention HC mix, exact
    // cache rows), row t in its own scratch slot and reading its target hidden in place. Only the owner's KV/raw-index
    // rows, pool frontier and status word are shared with the one-row path; its staging buffers are not written.
    bool prime_rows_admitted() const {
        static const bool on=[]{const char* v=envcfg::text("STRIX_MTP_PRIME_ROWS");return !v || (v[0]=='1' && !v[1]);}();
        if(!on || !draft || !forms.all() || !hc_inject || owner->model().hc_count!=4U || !hip_mtp_hyper_mix_draft_rows_supported() ||
           owner->view(HipMtpBuffer::hyper_workspace).address%16U)return false;
        return hip_mtp_draft_q4(reinterpret_cast<const void*>(owner->tensors().eh_projection.runtime->address))!=nullptr;
    }
    // The draft HC geometry of the owner's model (an entry of the core HC geometry list once forms.all() holds).
    HipMtpHyperGeometry hyper_geometry() const {
        const auto& m=owner->model();
        return {static_cast<std::uint32_t>(m.hidden_size),static_cast<std::uint32_t>(m.hc_count),static_cast<std::uint32_t>(m.hc_lowrank)};
    }
    struct PrimeSlot {std::uint64_t embedding,normalized,fused,hyper,hidden,injection,index_key,key,value,bytes;};
    PrimeSlot prime_layout() const {
        const auto align=[](std::uint64_t v){return (v+255U)&~std::uint64_t{255U};};
        const auto& m=owner->model();PrimeSlot l{};std::uint64_t at=0;
        const auto take=[&](std::uint64_t bytes){const auto o=at;at=align(at+bytes);return o;};
        l.embedding=take(owner->view(HipMtpBuffer::embedding).bytes);l.normalized=take(owner->view(HipMtpBuffer::normalized_input).bytes);
        l.fused=take(owner->view(HipMtpBuffer::fused_wide).bytes);l.hyper=take(owner->view(HipMtpBuffer::hyper_workspace).bytes);
        l.hidden=take(owner->view(HipMtpBuffer::hidden0).bytes);l.injection=take(owner->view(HipMtpBuffer::injection).bytes);
        l.index_key=take(m.indexer_head_dim*4U);l.key=take(m.kv_heads*m.head_dim*4U);l.value=take(m.kv_heads*m.head_dim*4U);
        l.bytes=at;return l;
    }
    // Scratch bytes = P * prime_layout().bytes (each field and slot is 256-byte aligned).
    // H2560/HC4/rank320/index128/KV512: 129024 bytes/slot; P64 = 8257536 bytes.
    // Allocate once; retry eight slots on pressure, then retain the one-row fallback.
    bool prime_rows_ready() {
        if(prime_scratch) return true;
        if(prime_unavailable) return false;
        static const auto batch=static_cast<std::uint32_t>(std::clamp(envcfg::integer("STRIX_MTP_PRIME_BATCH",128),8,128));
        const auto l=prime_layout();unsigned char* raw=nullptr;
        auto capacity=batch;
        if(hipMalloc(reinterpret_cast<void**>(&raw),capacity*l.bytes)!=hipSuccess || !raw) {
            (void)hipGetLastError();raw=nullptr;capacity=8U;
            if(batch==8U || hipMalloc(reinterpret_cast<void**>(&raw),capacity*l.bytes)!=hipSuccess || !raw) {
                (void)hipGetLastError();prime_unavailable=true;return false;
            }
        }
        prime_scratch.reset(raw);prime_slot=l.bytes;prime_capacity=capacity;return true;
    }
    void prime_rows(std::uint64_t position,std::span<const MtpDeviceView> hidden,std::span<const std::uint32_t> tokens,void* stream) {
        const auto n=hidden.size();const auto l=prime_layout();
        require(prime_scratch && prime_slot==l.bytes && n && n<=prime_capacity,"MTP batched priming scratch/rows are invalid");
        const auto base=reinterpret_cast<std::uintptr_t>(prime_scratch.get());
        const auto at=[&](std::size_t t,std::uint64_t offset){return base+t*prime_slot+offset;};
        const auto c=context(position);
        if(n<=8U) {
            std::array<std::uint16_t*,8> embedding{};
            for(std::size_t t=0;t<n;++t) embedding[t]=reinterpret_cast<std::uint16_t*>(at(t,l.embedding));
            launch_hip_mtp_embedding_rows_to(c,tokens,std::span<std::uint16_t* const>(embedding.data(),n),stream);
        } else launch_hip_mtp_embedding_prime_rows(c,tokens,{at(0,l.embedding),prime_slot},stream);
        std::array<HipMtpInputFusionRequest,hip_mtp_prime_rows_max> requests{};const auto one=fusion();
        for(std::size_t t=0;t<n;++t) {
            auto& r=requests[t];r=one;
            r.embedding={at(t,l.embedding),one.embedding.bytes,1U};
            r.wide_hidden={hidden[t].address,hidden[t].bytes,hidden[t].allocation_generation};
            r.normalized_scratch={at(t,l.normalized),one.normalized_scratch.bytes,1U};
            r.output={at(t,l.fused),one.output.bytes,1U};
        }
        const auto input=std::span<const HipMtpInputFusionRequest>(requests.data(),n);
        if(n<=8U) launch_hip_mtp_input_fusion_draft_rows(input,stream);
        else {
            launch_hip_mtp_input_fusion_prime_rows(input,stream);
            const auto& t=owner->tensors();
            const HipMtpHyperPrimeRows mix{{at(0,l.fused),prime_slot},{at(0,l.hidden),prime_slot},
                {at(0,l.hyper),prime_slot},{at(0,l.injection),prime_slot}};
            enqueue_hip_mtp_hyper_mix_q8_prime_rows(hyper_geometry(),mix,static_cast<std::uint32_t>(n),
                reinterpret_cast<const float*>(t.attention_hc_norm.runtime->address),
                reinterpret_cast<const void*>(t.attention_hc_down.runtime->address),hc_inject.get(),
                reinterpret_cast<const void*>(t.attention_hc_up.runtime->address),owner->model().rms_norm_epsilon,stream);
            const HipMtpCachePrimeRows cache{{at(0,l.hidden),prime_slot},{at(0,l.index_key),prime_slot},
                {at(0,l.key),prime_slot},{at(0,l.value),prime_slot}};
            launch_hip_mtp_cache_prime_rows(c,cache,static_cast<std::uint32_t>(n),stream);return;
        }
        HipMtpHyperDraftRows mix{};
        for(std::size_t t=0;t<n;++t) {
            mix.input[t]=reinterpret_cast<const std::uint16_t*>(at(t,l.fused));mix.output[t]=reinterpret_cast<std::uint16_t*>(at(t,l.hidden));
            mix.workspace[t]=reinterpret_cast<float*>(at(t,l.hyper));mix.injection[t]=reinterpret_cast<float*>(at(t,l.injection));
        }
        const auto& t=owner->tensors();
        enqueue_hip_mtp_hyper_mix_q8_rows(hyper_geometry(),mix,static_cast<std::uint32_t>(n),reinterpret_cast<const float*>(t.attention_hc_norm.runtime->address),
            reinterpret_cast<const void*>(t.attention_hc_down.runtime->address),hc_inject.get(),
            reinterpret_cast<const void*>(t.attention_hc_up.runtime->address),owner->model().rms_norm_epsilon,stream);
        HipMtpCacheRowsBatch cache{};
        for(std::size_t r=0;r<n;++r) {
            cache.input[r]=reinterpret_cast<const std::uint16_t*>(at(r,l.hidden));cache.index_key[r]=reinterpret_cast<float*>(at(r,l.index_key));
            cache.key[r]=reinterpret_cast<float*>(at(r,l.key));cache.value[r]=reinterpret_cast<float*>(at(r,l.value));
        }
        launch_hip_mtp_cache_rows_batch(c,cache,static_cast<std::uint32_t>(n),stream);
    }
    // Teacher cache rows only feed the predictor's own attention cache, so a
    // draft-only chain builds them with the same fast kernels as its proposals.
    // Projection form of the predictor cache rows the draft kernels build: q4 (every launcher reads the Q4_0 copies),
    // q8 (no copies), or q8-prime-q4 (the one-token chain reads Q8_0, the batched prompt priming rows read the copies).
    std::string draft_cache_form() const {
        const auto* key=reinterpret_cast<const void*>(owner->tensors().key.runtime->address);
        return hip_mtp_draft_q4_one_token(key)?"q4":hip_mtp_draft_q4(key)?"q8-prime-q4":"q8";
    }
    void cache_row_front(const MtpNativeContext& c,void* stream) const {
        if(draft && forms.fusion) launch_hip_mtp_input_fusion_draft(fusion(),stream); else launch_hip_mtp_input_fusion(fusion(),stream);
        hyper(c,MtpHyperRole::attention,stream);
    }
    void hyper(const MtpNativeContext& c,MtpHyperRole role,void* stream) const {
        if(!draft || !forms.hyper) {launch_hip_mtp_hyper_mix(c,role,stream);return;}
        const auto inject=hyper_injection_elements();
        launch_hip_mtp_hyper_mix_draft(c,role,role==MtpHyperRole::attention?hc_inject.get():
            role==MtpHyperRole::mlp?hc_inject.get()+inject:nullptr,stream);
    }
    std::uint64_t hyper_injection_elements() const noexcept {
        const auto& m=owner->model();
        return m.hc_count*m.hc_count*m.hidden_size;
    }
    HipMtpFfnGeometry fast_moe_geometry() const noexcept {
        const auto& m=owner->model();
        return {static_cast<std::uint32_t>(m.hidden_size),static_cast<std::uint32_t>(m.moe_intermediate_size),
            static_cast<std::uint32_t>(m.num_experts),static_cast<std::uint32_t>(m.num_experts_per_token)};
    }
    HipMtpFastMoeViews fast_moe() const {
        const auto& t=owner->tensors();const auto address=[](MtpTensorView v){return reinterpret_cast<const void*>(v.runtime->address);};
        HipMtpFastMoeViews v;
        v.input=reinterpret_cast<const std::uint16_t*>(owner->view(HipMtpBuffer::hidden0).address);
        v.routes=reinterpret_cast<const std::uint32_t*>(owner->view(HipMtpBuffer::routes).address);
        v.route_weights=reinterpret_cast<const float*>(owner->view(HipMtpBuffer::route_weights).address);
        v.gate=address(t.expert_gate);v.up=address(t.expert_up);v.down=address(t.expert_down);
        v.shared_gate=address(t.shared_gate);v.shared_up=address(t.shared_up);v.shared_down=address(t.shared_down);
        v.shared_scalar=static_cast<const float*>(address(t.shared_scalar_gate));v.workspace=fast_workspace.get();
        v.output=reinterpret_cast<std::uint16_t*>(owner->view(HipMtpBuffer::hidden0).address);
        v.status=reinterpret_cast<std::uint32_t*>(owner->view(HipMtpBuffer::status).address);
        v.geometry=fast_moe_geometry();
        return v;
    }
    void qualification(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated) const {
        require_qualified_mtp_draft_plan(plan);
        require(plan.base.plan_identity==owner->plan().plan_identity && plan.base.proposal_identity==owner->plan().proposal_identity &&
            plan.native_arithmetic_profile_identity==profile && activated.native_arithmetic_profile_identity==profile &&
            activated.semantics_qualified && activated.structural_plan_identity==plan.base.plan_identity &&
            activated.proposal_identity==plan.base.proposal_identity && activated.activation_identity,
            "MTP native qualified entry does not match its actual source/profile plan");
    }
};
HipMtpRuntime::HipMtpRuntime(std::shared_ptr<HipMtpResources> owner):impl_(std::make_unique<Impl>(std::move(owner))) {}
HipMtpRuntime::~HipMtpRuntime()=default;
const HipMtpResources& HipMtpRuntime::resources() const noexcept {return *impl_->owner;}
std::uint64_t HipMtpRuntime::next_source_position() const noexcept {return impl_->next_source;}
bool HipMtpRuntime::failed() const noexcept {return impl_->broken || impl_->owner->failed();}
void HipMtpRuntime::cancel() noexcept {impl_->failure();}
std::uint64_t HipMtpRuntime::numerical_profile_identity() const noexcept {return impl_->profile;}
HipMtpExecutionStats HipMtpRuntime::execution_stats() const noexcept {return impl_->stats;}
const char* HipMtpRuntime::draft_cache_profile() const noexcept {
    const auto& p=*impl_;
    if(!p.draft || p.draft_exact)return "native-teacher-q8-v1";
    if(!p.forms.all())return p.partial_cache_profile.c_str();
    if(p.cache_profile==DraftCacheProfile::teacher)return "generation-teacher-q8-v1";
    const auto form=p.draft_cache_form();
    if(p.cache_profile==DraftCacheProfile::fast)
        return form=="q4"?"generation-fast-q4-v1":form=="q8"?"generation-fast-q8-v1":"generation-fast-q8-prime-q4-v1";
    return form=="q4"?"mixed-fast-q4-teacher-q8-v1":form=="q8"?"mixed-fast-q8-teacher-q8-v1":"mixed-fast-q8-prime-q4-teacher-q8-v1";
}
HipMtpCacheStateView HipMtpRuntime::cache_state() const {
    const auto& p=*impl_;
    require(!p.broken && !p.active && !p.checkpoint.live() && !p.validation,
        "MTP durable cache view requires an idle completed producer outside any proposal");
    p.owner->require_idle();
    const auto kv_stride=mtp_native::product(mtp_native::product(p.owner->model().kv_heads,p.owner->model().head_dim),4U);
    const auto index_stride=mtp_native::product(p.owner->model().indexer_head_dim,2U);
    auto kv=p.owner->view(HipMtpBuffer::kv),index=p.owner->view(HipMtpBuffer::raw_index);
    const auto kv_bytes=mtp_native::product(p.next_source,kv_stride),index_bytes=mtp_native::product(p.next_source,index_stride);
    require(p.next_source<=p.owner->context_capacity() && kv_bytes<=kv.bytes && index_bytes<=index.bytes,
        "MTP durable cache prefix exceeds actual retained backing");
    kv.bytes=kv_bytes;index.bytes=index_bytes;
    return {kv,index,p.next_source,kv_stride,index_stride};
}
HipMtpNativeRowResult HipMtpRuntime::execute_diagnostic(const HipMtpTargetHiddenTicket& ticket,std::uint32_t token) {
    require(!impl_->checkpoint.live(),"MTP diagnostic cannot interleave a live production proposal");return impl_->teacher(ticket,token);
}
void HipMtpRuntime::prime_committed_rows(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,std::span<const HipMtpReplayRow> rows) {
    auto& p=*impl_;p.qualification(plan,activated);require(!p.checkpoint.live() && !p.active,"MTP priming cannot interleave a proposal");
    for(const auto& row:rows) row.hidden.admit_rotary_reader(p.owner->model().rotary_identity());
    {
    const auto admission=p.owner->admit_native_entry();
    for(std::size_t i=0;i<rows.size();++i) {
        p.validate_ticket(rows[i].hidden);require(rows[i].hidden.source_position()==p.next_source+i &&
            rows[i].next_input_token<p.owner->model().vocab_size,"MTP priming rows are invalid");
        if(i) {require_chain(rows[i-1U].hidden,rows[i].hidden);require(rows[i-1U].next_input_token==rows[i].hidden.input_token(),"MTP teacher priming token pair changed");}
        p.preflight(rows[i].hidden.source_position(),rows[i].next_input_token,true,true);
    }
    }
    if(p.draft) p.teacher_cache_rows(rows);
    else for(const auto& row:rows) p.teacher_cache(row.hidden,row.next_input_token);
}
void HipMtpRuntime::prime_hidden_rows(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,
    std::span<const MtpDeviceView> hidden,std::span<const std::uint32_t> next_tokens,
    const RotaryIdentity& producer_rotary) {
    if(prime_hidden_rows_submit(plan,activated,hidden,next_tokens,producer_rotary)) prime_hidden_rows_complete();
}
bool HipMtpRuntime::prime_hidden_rows_submit(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,
    std::span<const MtpDeviceView> hidden,std::span<const std::uint32_t> next_tokens,
    const RotaryIdentity& producer_rotary) {
    auto& p=*impl_;
    require_rotary_producer_identity(producer_rotary,p.owner->model().rotary_identity());
    p.qualification(plan,activated);
    require(!p.checkpoint.live() && !p.active && !p.validation && !p.broken && hidden.size()==next_tokens.size() &&
        p.stats.cache_only_rows<=UINT64_MAX-hidden.size(),"MTP hidden-row priming requires an idle owner and one token per row");
    if(hidden.empty()) return false;
    const auto wide=p.owner->view(HipMtpBuffer::wide_current);
    p.validation.emplace(p.owner->admit_native_entry());
    try {
        // Boundary preflight: the invariant conditions (stream state, buffer geometry, tensor validity)
        // are identical for every row; only position and token vary, and those are bounds-checked below.
        // A full preflight at the first and last positions validates the entire position range.
        // STRIX_MTP_PRIME_VALIDATE=full restores per-row preflight for diagnostics.
        static const bool full_validate=[]{const char* v=envcfg::text("STRIX_MTP_PRIME_VALIDATE");return v && std::strcmp(v,"full")==0;}();
        p.preflight(p.next_source,next_tokens[0],true,true);
        if(hidden.size()>1U && !full_validate) p.preflight(p.next_source+hidden.size()-1U,next_tokens[hidden.size()-1U],true,true);
        for(std::size_t i=0;i<hidden.size();++i) {
            require(hidden[i].address && hidden[i].bytes==wide.bytes && next_tokens[i]<p.owner->model().vocab_size &&
                p.next_source+i+1U<p.owner->context_capacity(),"MTP hidden priming row is invalid");
            if(full_validate && i>0U) p.preflight(p.next_source+i,next_tokens[i],true,true);
        }
        p.owner->mark_submitted();
    } catch(...) {p.validation.reset();throw;}
    p.active=true;p.cache_only_active=true;
    try {
        void* stream=p.owner->stream();
        std::size_t i=0;
        // STRIX_MTP_PRIME_ROWS: rows in batches of up to prime_capacity; the last row stays on the one-row path below so the
        // owner's staging buffers end holding it, as before.
        if(hidden.size()>1U && p.prime_rows_admitted() && p.prime_rows_ready())
            for(;i+1U<hidden.size();) {
                const auto n=std::min<std::size_t>(hidden.size()-1U-i,p.prime_capacity);
                p.prime_rows(p.next_source+i,hidden.subspan(i,n),next_tokens.subspan(i,n),stream);i+=n;p.prime_batched_rows+=n;
            }
        for(;i<hidden.size();++i) {
            const auto c=p.context(p.next_source+i);
            p.copy(wide,hidden[i]);
            launch_hip_mtp_embedding(c,next_tokens[i],stream);p.cache_row_front(c,stream);
            launch_hip_mtp_cache_rows(c,stream);++p.prime_single_rows;
        }
    } catch(...) {p.failure();throw;}
    p.primed_rows=hidden.size();
    return true;
}
bool HipMtpRuntime::prime_hidden_rows_pending() const noexcept {return impl_->primed_rows!=0U;}
std::pair<std::uint64_t,std::uint64_t> HipMtpRuntime::prime_row_counts() const noexcept {return {impl_->prime_batched_rows,impl_->prime_single_rows};}
void HipMtpRuntime::prime_hidden_rows_complete() {
    auto& p=*impl_;
    require(p.primed_rows && p.active && p.cache_only_active && !p.checkpoint.live(),"MTP hidden-row completion requires submitted priming rows");
    const auto rows=p.primed_rows;p.primed_rows=0;
    try {
        p.owner->complete();
        p.active=false;p.cache_only_active=false;p.next_source+=rows;p.stats.cache_only_rows+=rows;p.validation.reset();
        if(p.owner->qsa_pool()) p.owner->qsa_pool()->commit(true,p.next_source);
        p.last_target.reset();p.last_teacher_next_input.reset();p.checkpoint.first_cache_reusable=false;p.ticketless_frontier=p.next_source;
    } catch(...) {p.failure();throw;}
}
void HipMtpRuntime::restore_cache_frontier(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,std::uint64_t source) {
    auto& p=*impl_;p.qualification(plan,activated);
    require(!p.checkpoint.live() && !p.active && !p.validation && !p.broken && p.next_source==0U && !p.last_target &&
        source<p.owner->context_capacity(),"MTP cache frontier restore requires a fresh idle owner within capacity");
    p.owner->require_idle();
    if(p.owner->qsa_pool()) {
        p.owner->qsa_pool()->invalidate(false,0);p.owner->qsa_pool()->invalidate(true,0);
        p.owner->qsa_pool()->commit(false,source+1);p.owner->qsa_pool()->commit(true,source);
    }
    p.next_source=source;p.ticketless_frontier=source;p.checkpoint.first_cache_reusable=false;
}
void HipMtpRuntime::begin_cycle(std::uint32_t token,const HipMtpTargetHiddenTicket& ticket) {
    begin_cycle(token,ticket,{});
}
void HipMtpRuntime::begin_cycle(std::uint32_t token,const HipMtpTargetHiddenTicket& ticket,
    HipMtpDeviceSeed device_seed) {
    auto& p=*impl_;p.validate_ticket(ticket);require(!p.checkpoint.live() && !p.active && ticket.source_position()==p.next_source &&
        ticket.source_position()+1U==ticket.committed_session().next_position &&
        token==ticket.predicted_token(),"MTP cycle requires the actual pending target selection/frontier");
    if(p.last_target) {
        require_chain(*p.last_target,ticket);
        require(p.last_teacher_next_input && *p.last_teacher_next_input==ticket.input_token(),"MTP cycle does not continue its actual primed target input");
    }
    const auto admission=p.owner->admit_native_entry(true);
    p.preflight(p.next_source,token,true);p.owner->require_idle(true);
    // Metadata-only checkpoint: proposals overwrite rows starting at
    // base_source. All earlier rows are immutable, and every later reader is
    // bounded by its current source position after that row was overwritten.
    // The first proposal input always copies the authoritative cycle ticket.
    p.checkpoint.begin(ticket, p.next_source, token, p.last_target, p.last_teacher_next_input);
    p.device_seed=std::move(device_seed);
    p.candidates.clear();p.probabilities.clear();p.runner_ups.clear();
}
void HipMtpRuntime::enable_draft_chain(HipMtpDraftHeadConfig config,bool exact) {
    auto& p=*impl_;require(!p.draft && !p.checkpoint.live() && !p.active && !p.broken,"MTP draft chain must be enabled once on an idle owner");
    const auto& m=p.owner->model();const auto& head=p.owner->tensors().lm_head;
    // A K-quant / IQ4_NL target head (UD packs: Q6_K) drafts through a compact Q8_0 (or Q4_0) copy gathered by the
    // shared per-element decoder (HipMtpDraftHeadSource::ggml); the full mode becomes the compact copy of every row.
    // Drafts only: verification stays on the target's own head, so the emitted tokens do not depend on this copy.
    const bool q8_head=select_hip_mtp_lm_head_recipe(m,head)==HipMtpLmHeadRecipe::prefetch8_wave8_q8;
    const auto head_type=head.manifest?head.manifest->ggml_type:0U;
    if(!q8_head) config.iu4=HipMtpDraftHeadIu4::off;   // the IU4 gather reads a Q4G64 copy of a Q8_0 head only
    require(q8_head || hip_mtp_draft_head_ggml_type(head_type),
        "MTP draft chain requires the Q8_0 prefetch8 head recipe or a Q4_K/Q5_K/Q6_K/IQ4_NL head (compact draft copy)");
    if(!q8_head) {
        config.source=HipMtpDraftHeadSource::ggml;config.source_type=head_type;
        if(config.full) {
            config.full=false;config.context_capacity=0;config.base_tokens.resize(static_cast<std::size_t>(m.vocab_size));
            for(std::size_t id=0;id<config.base_tokens.size();++id) config.base_tokens[id]=static_cast<std::uint32_t>(id);
        }
    }
    config.hidden_size=static_cast<std::uint32_t>(m.hidden_size);config.vocab_size=static_cast<std::uint32_t>(m.vocab_size);
    config.max_depth=p.owner->budget().maximum_candidate_depth;
    const auto forms=exact?HipMtpDraftForms{}:p.head_spec.draft_forms(m);
    if(!exact && !forms.all()) {
        // The fast draft families not admitted for this geometry draft with their exact kernels (the proposals
        // change cost, never the emitted tokens: verification is exact either way).
        static bool announced=false;
        if(!announced) {
            announced=true;
            std::fprintf(stderr,"mtp draft kernels: exact for%s%s%s%s%s (fast draft forms per family; "
                "this target is H%llu/I%llu/E%llu/K%llu/HC%llux%llu)\n",
                forms.fusion?"":" fusion",forms.attention?"":" attention",forms.hyper?"":" hyper",forms.hyper && !forms.hyper_rows?" hyper-rows":"",forms.moe?"":" moe",
                static_cast<unsigned long long>(m.hidden_size),static_cast<unsigned long long>(m.moe_intermediate_size),
                static_cast<unsigned long long>(m.num_experts),static_cast<unsigned long long>(m.num_experts_per_token),
                static_cast<unsigned long long>(m.hc_count),static_cast<unsigned long long>(m.hc_lowrank));
        }
        if(!forms.any()) exact=true;
    }
    if (config.selector && config.selector->trunk() != spec::DraftTrunk::replicated) {
        require(forms.moe && (config.selector->trunk() != spec::DraftTrunk::all || forms.attention),
            "MTP draft partition needs the corresponding one-token draft kernels");
        p.draft_trunk = config.selector;
    }
    p.forms=forms;
    p.draft_exact=exact;
    if(!exact) {
        if(forms.moe) {
            // The fast MoE is specialized per geometry table entry; preflight keeps the exact tensor checks.
            p.head_spec.validate_fast_moe(m);
            float* workspace=nullptr;
            hip_check_message(hipMalloc(reinterpret_cast<void**>(&workspace),
                hip_mtp_fast_moe_workspace_floats_for(p.fast_moe_geometry())*sizeof(float)),"MTP fast draft workspace");
            p.fast_workspace.reset(workspace);
        }
        if(forms.hyper) {
            p.head_spec.validate_fast_hyper_mix(m);
            const auto inject=p.hyper_injection_elements();float* hc=nullptr;
            hip_check_message(hipMalloc(reinterpret_cast<void**>(&hc),2U*inject*sizeof(float)),"MTP draft HC injection copies");
            p.hc_inject.reset(hc);
            launch_hip_mtp_dequantize_q8(reinterpret_cast<const void*>(p.owner->tensors().attention_hc_inject.runtime->address),inject,hc,p.owner->stream());
            launch_hip_mtp_dequantize_q8(reinterpret_cast<const void*>(p.owner->tensors().mlp_hc_inject.runtime->address),inject,hc+inject,p.owner->stream());
        }
        // Q4_0 copies of the draft's dense and expert projections (proposals only, verification is unchanged). The
        // batched launchers (prompt priming rows, the multi-session draft batch) implement only the copy branch, so
        // the copies are always made; the one-token chain reads them unless the binding resolved the loaded Q8_0
        // (config.projections, strix/spec/mtp/mtp_draft_projections.hpp).
        set_hip_mtp_draft_q4_one_token(config.projections==spec::MtpDraftProjections::q4_0);
        {
            const auto& t=p.owner->tensors();
            for(const auto* v:{&t.eh_projection,&t.query,&t.key,&t.value,&t.attention_output,&t.expert_gate,&t.expert_up,
                    &t.expert_down,&t.shared_gate,&t.shared_up,&t.shared_down}) {
                require(v->manifest && v->runtime && v->manifest->ggml_type==8U && v->runtime->bytes%34U==0U,
                    "MTP draft Q4 copies require Q8_0 sidecar projections");
                if(m.rotary_identity().descriptor().mode()==RotaryMode::yarn)
                    register_hip_mtp_draft_q4(reinterpret_cast<const void*>(v->runtime->address),v->runtime->bytes/34U*32U,p.owner->stream(),
                        p.owner->shared_target().actual_sidecar_owner,v->runtime->allocation_generation,
                        p.owner->shared_target().sidecar_model_content_identity);
                else register_hip_mtp_draft_q4(reinterpret_cast<const void*>(v->runtime->address),v->runtime->bytes/34U*32U,p.owner->stream());
            }
        }
        hip_check_message(hipStreamSynchronize(static_cast<hipStream_t>(p.owner->stream())),"MTP draft HC injection copies");
        if(!forms.all()) {
            // Family-qualified cache profile identity: the Flash Next literals plus the families that run exact.
            p.partial_cache_profile=p.cache_profile==DraftCacheProfile::teacher?"generation-teacher-q8-v1":
                p.cache_profile==DraftCacheProfile::fast?"generation-fast-"+p.draft_cache_form()+"-v1":
                "mixed-fast-"+p.draft_cache_form()+"-teacher-q8-v1";
            p.partial_cache_profile+="+exact";
            if(!forms.fusion) p.partial_cache_profile+="-fusion";
            if(!forms.attention) p.partial_cache_profile+="-attention";
            if(!forms.hyper) p.partial_cache_profile+="-hyper";
            else if(!forms.hyper_rows) p.partial_cache_profile+="-hyper-rows";
            if(!forms.moe) p.partial_cache_profile+="-moe";
        }
    }
    if(envcfg::flag("STRIX_MTP_WEIGHT_LOG",false)) {
        const auto& t=p.owner->tensors();const auto& binding=p.owner->shared_target();
        const auto target_sha=model_content_identity_hex(binding.target_model_content_identity);
        const auto sidecar_sha=model_content_identity_hex(binding.sidecar_model_content_identity);
        const auto log=[&](const char* group,const MtpTensorView& v,const char* special=nullptr) {
            if(!v.manifest || !v.runtime)return;
            const bool shared=binding.target_runtime && std::any_of(binding.target_runtime->tensors.begin(),binding.target_runtime->tensors.end(),
                [&](const auto& r){return r.address==v.runtime->address && r.bytes==v.runtime->bytes;});
            const bool q4=hip_mtp_draft_q4(reinterpret_cast<const void*>(v.runtime->address))!=nullptr;
            std::fprintf(stderr,"mtp-weight path=draft group=%s tensor=%s source=%s source_sha256=%s ggml=%u effective=%s bytes=%llu\n",
                group,v.manifest->name.c_str(),shared?"shared-target":"sidecar",shared?target_sha.c_str():sidecar_sha.c_str(),
                v.manifest->ggml_type,special?special:(q4?"q4_0-draft-v1":"native"),static_cast<unsigned long long>(v.runtime->bytes));
        };
        log("embedding",t.embedding);log("input_norm",t.enorm);log("hidden_norm",t.hnorm);log("input_projection",t.eh_projection);
        log("attention_hyper_norm",t.attention_hc_norm);log("attention_hyper_down",t.attention_hc_down);log("attention_hyper_up",t.attention_hc_up);
        log("attention_hyper_inject",t.attention_hc_inject,p.forms.hyper?"native-q8-dequant-fp32":"native");
        log("query",t.query);log("key",t.key);log("value",t.value);log("attention_output",t.attention_output);
        log("query_norm",t.query_norm);log("key_norm",t.key_norm);log("index_query",t.index_query);log("index_key",t.index_key);
        log("index_query_norm",t.index_query_norm);log("index_key_norm",t.index_key_norm);
        log("mlp_hyper_norm",t.mlp_hc_norm);log("mlp_hyper_down",t.mlp_hc_down);log("mlp_hyper_up",t.mlp_hc_up);
        log("mlp_hyper_inject",t.mlp_hc_inject,p.forms.hyper?"native-q8-dequant-fp32":"native");
        log("router",t.router);log("expert_gate",t.expert_gate);log("expert_up",t.expert_up);log("expert_down",t.expert_down);
        log("shared_gate",t.shared_gate);log("shared_up",t.shared_up);log("shared_down",t.shared_down);log("shared_scalar_gate",t.shared_scalar_gate);
        log("head_norm",t.head_norm);log("head_down",t.head_down);log("head_up",t.head_up);
        const char* head_form=config.iu4==HipMtpDraftHeadIu4::fused?"q4_g64-head-selector-v1":
            config.iu4==HipMtpDraftHeadIu4::split?"q4_g64-head-gather-v1":
            config.q4?"q4_0-head-gather-v1":config.full?"native-full":"native-subset-gather";
        log("lm_head",t.lm_head,head_form);
    }
    p.draft=std::make_unique<HipMtpDraftHead>(reinterpret_cast<const void*>(head.runtime->address),std::move(config),p.owner->stream());
}
const HipMtpDraftHead* HipMtpRuntime::draft_head() const noexcept {return impl_->draft.get();}
void HipMtpRuntime::observe_draft_context(std::span<const std::uint32_t> tokens) {
    auto& p=*impl_;require(p.draft && !p.active && !p.broken,"MTP draft context requires an enabled idle chain");p.draft->observe(tokens);
}
std::vector<std::uint32_t> HipMtpRuntime::propose_chain(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,
    const SerialSessionContext& target,const DraftProposalStateContext& proposal,std::uint32_t depth,float min_probability,
    const std::function<bool(std::span<const float>)>& keep_drafting) {
    auto& p=*impl_;p.qualification(plan,activated);
    validate_mtp_draft_proposal_phase(p.owner->binding(),proposal,target,DraftProposalStatePhase::proposal_active);
    require(p.checkpoint.live() && same_session(target,p.checkpoint.anchor->committed_session()),"MTP draft chain does not match its native cycle");
    return p.chain(depth,min_probability,keep_drafting);
}
bool HipMtpRuntime::propose_chain_begin(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,
    const SerialSessionContext& target,const DraftProposalStateContext& proposal,std::uint32_t depth,float min_probability,
    const std::function<bool(std::span<const float>)>& keep_drafting,
    std::span<const std::uint32_t> lookup_prefix,spec::MtpConfidenceDepth confidence_depth,spec::MtpDepthPolicy policy,
    const spec::MtpDraftSchedule& schedule) {
    auto& p=*impl_;p.qualification(plan,activated);
    validate_mtp_draft_proposal_phase(p.owner->binding(),proposal,target,DraftProposalStatePhase::proposal_active);
    require(p.checkpoint.live() && same_session(target,p.checkpoint.anchor->committed_session()),"MTP draft chain does not match its native cycle");
    return p.chain_begin(depth,min_probability,keep_drafting,lookup_prefix,confidence_depth,policy,schedule);
}
namespace {
bool draft_batch_env_branches() {
    return hip_mtp_hyper_mix_draft_rows_supported() && hip_mtp_attention_draft_rows_supported() && hip_mtp_route_rows_supported();
}
// Every owner holds its own copy of the model contract: the fields the draft step depends on must be equal.
bool same_draft_model(const ModelContract& a,const ModelContract& b) {
    return same_rotary_model(a,b) && a.vocab_size==b.vocab_size && a.hidden_size==b.hidden_size && a.max_position_embeddings==b.max_position_embeddings &&
        a.hc_count==b.hc_count && a.hc_lowrank==b.hc_lowrank && a.attention_heads==b.attention_heads && a.kv_heads==b.kv_heads &&
        a.head_dim==b.head_dim && a.indexer_n_heads==b.indexer_n_heads && a.indexer_kv_heads==b.indexer_kv_heads &&
        a.indexer_head_dim==b.indexer_head_dim && a.indexer_budget==b.indexer_budget && a.indexer_compress_ratio==b.indexer_compress_ratio &&
        a.partial_rotary_factor==b.partial_rotary_factor && a.rope_theta==b.rope_theta && a.moe_intermediate_size==b.moe_intermediate_size &&
        a.shared_expert_intermediate_size==b.shared_expert_intermediate_size && a.num_experts==b.num_experts &&
        a.num_experts_per_token==b.num_experts_per_token && a.rms_norm_epsilon==b.rms_norm_epsilon &&
        a.norm_topk_probability==b.norm_topk_probability && a.attention_kv_storage==b.attention_kv_storage;
}
}
bool HipMtpRuntime::draft_batch_open() const noexcept {
    return draft_batch_decline()==MtpDraftBatchDecline::none;
}
MtpDraftBatchDecline HipMtpRuntime::draft_batch_decline() const noexcept {
    const auto& p=*impl_;
    using D=MtpDraftBatchDecline;
    if(!p.active || !p.draft) return D::inactive;
    if(p.draft->paired_selector()) return D::unsupported_branch;
    if(!p.forms.all()) return D::exact;
    if(p.sampler) return D::sampled;
    if(p.cs.device_draft) return D::device_draft;
    // A keep callback (cost-model chain cut, ordinary cycles only) is never batched.
    if((p.cs.keep && !p.cs.device_cut) || !p.cs.lookup_prefix.empty()) return D::keep;
    if(p.cs.stop) return D::stopped;
    if(p.cs.k>=p.cs.requested) return D::depth;
    if(p.batch_stream) return D::busy;
    if(p.broken) return D::broken;
    return D::none;
}
// One head strip is one body launch: both hold hip_mtp_draft_batch_rows members.
static_assert(hip_mtp_draft_head_strip_size==hip_mtp_draft_batch_rows && HipMtpDraftHead::max_batch>=hip_mtp_draft_batch_rows,
    "MTP draft head strip and draft body batch rows must agree");
std::uint32_t HipMtpRuntime::draft_batch_capacity() noexcept {
    return spec::mtp_draft_batch_capacity(spec::mtp_draft_batch_wide(),hip_mtp_draft_batch_rows,HipMtpDraftHead::max_batch);
}
std::optional<std::uint32_t> HipMtpRuntime::draft_batch_compatible(std::span<HipMtpRuntime* const> members,MtpDraftBatchDecline* why) {
    // The reason every member of a declined set records (shared-execution witness).
    const auto decline=[why](MtpDraftBatchDecline d)->std::optional<std::uint32_t> {if(why) *why=d;return std::nullopt;};
    if(members.size()<2U) return decline(MtpDraftBatchDecline::alone);
    if(members.size()>draft_batch_capacity()) return decline(MtpDraftBatchDecline::capacity);
    if(!draft_batch_env_branches()) return decline(MtpDraftBatchDecline::unsupported_branch);
    const auto& a=*members.front()->impl_;
    const auto& ta=a.owner->tensors();
    std::vector<HipMtpDraftHead*> heads;
    for(auto* m:members) {
        if(!m) return decline(MtpDraftBatchDecline::inactive);
        if(const auto d=m->draft_batch_decline();d!=MtpDraftBatchDecline::none) return decline(d);
        const auto& p=*m->impl_;const auto& t=p.owner->tensors();
        for(std::size_t o=0;o<heads.size();++o) if(heads[o]==p.draft.get()) return decline(MtpDraftBatchDecline::incompatible_owner);
        // One model, plan, profile and weights (the shared sidecar residency); every buffer stays per owner.
        if(!same_draft_model(p.owner->model(),a.owner->model()) || p.owner->plan().plan_identity!=a.owner->plan().plan_identity ||
           p.profile!=a.profile || p.cs.k!=a.cs.k ||
           t.embedding.runtime->address!=ta.embedding.runtime->address || t.eh_projection.runtime->address!=ta.eh_projection.runtime->address ||
           t.attention_hc_inject.runtime->address!=ta.attention_hc_inject.runtime->address ||
           t.mlp_hc_inject.runtime->address!=ta.mlp_hc_inject.runtime->address || t.router.runtime->address!=ta.router.runtime->address ||
           t.expert_gate.runtime->address!=ta.expert_gate.runtime->address || t.shared_gate.runtime->address!=ta.shared_gate.runtime->address ||
           !p.hc_inject || !p.fast_workspace)
            return decline(MtpDraftBatchDecline::incompatible_owner);
        // The batched launchers' alignment requirements (staged router, HC rows workspaces, 16-byte state copy):
        // a member that the one-token chain would run on another branch stays out of the batch.
        if(p.owner->view(HipMtpBuffer::hidden0).address%16U || t.router.runtime->address%16U ||
           p.owner->view(HipMtpBuffer::hyper_workspace).address%16U || p.owner->view(HipMtpBuffer::wide_current).address%16U ||
           p.owner->view(HipMtpBuffer::wide_next).address%16U || reinterpret_cast<std::uintptr_t>(p.hc_inject.get())%16U)
            return decline(MtpDraftBatchDecline::unsupported_branch);
        // The batched launchers run only the Q4-copy branch: every draft weight they read must have its copy, and
        // every member reads the same tensors.
        for(const auto* v:{&t.eh_projection,&t.query,&t.key,&t.value,&t.attention_output,&t.expert_gate,&t.expert_up,&t.expert_down,
                           &t.shared_gate,&t.shared_up,&t.shared_down})
            if(!hip_mtp_draft_q4(reinterpret_cast<const void*>(v->runtime->address))) return decline(MtpDraftBatchDecline::unsupported_branch);
        if(t.query.runtime->address!=ta.query.runtime->address || t.key.runtime->address!=ta.key.runtime->address ||
           t.value.runtime->address!=ta.value.runtime->address || t.attention_output.runtime->address!=ta.attention_output.runtime->address ||
           t.index_query.runtime->address!=ta.index_query.runtime->address || t.index_key.runtime->address!=ta.index_key.runtime->address ||
           t.expert_up.runtime->address!=ta.expert_up.runtime->address || t.expert_down.runtime->address!=ta.expert_down.runtime->address ||
           t.shared_up.runtime->address!=ta.shared_up.runtime->address || t.shared_down.runtime->address!=ta.shared_down.runtime->address ||
           t.shared_scalar_gate.runtime->address!=ta.shared_scalar_gate.runtime->address ||
           t.attention_hc_down.runtime->address!=ta.attention_hc_down.runtime->address ||
           t.attention_hc_up.runtime->address!=ta.attention_hc_up.runtime->address ||
           t.mlp_hc_down.runtime->address!=ta.mlp_hc_down.runtime->address || t.mlp_hc_up.runtime->address!=ta.mlp_hc_up.runtime->address ||
           t.head_down.runtime->address!=ta.head_down.runtime->address || t.head_up.runtime->address!=ta.head_up.runtime->address ||
           t.enorm.runtime->address!=ta.enorm.runtime->address || t.hnorm.runtime->address!=ta.hnorm.runtime->address ||
           t.attention_hc_norm.runtime->address!=ta.attention_hc_norm.runtime->address ||
           t.mlp_hc_norm.runtime->address!=ta.mlp_hc_norm.runtime->address || t.head_norm.runtime->address!=ta.head_norm.runtime->address ||
           t.query_norm.runtime->address!=ta.query_norm.runtime->address || t.key_norm.runtime->address!=ta.key_norm.runtime->address ||
           t.index_query_norm.runtime->address!=ta.index_query_norm.runtime->address ||
           t.index_key_norm.runtime->address!=ta.index_key_norm.runtime->address)
            return decline(MtpDraftBatchDecline::incompatible_owner);
        heads.push_back(p.draft.get());
    }
    const auto shared=HipMtpDraftHead::shared_rows(heads);
    if(shared==UINT32_MAX) return decline(MtpDraftBatchDecline::incompatible_owner);
    return shared;
}
void HipMtpRuntime::draft_batch_enter(std::span<HipMtpRuntime* const> members,void* stream) {
    require(stream && !members.empty(),"MTP draft batch needs a stream");
    for(auto* m:members) {
        auto& p=*m->impl_;
        require(m->draft_batch_open(),"MTP draft batch member has no open fast greedy chain");
        try {
            if(!p.batch_entry) hip_check_message(hipEventCreateWithFlags(&p.batch_entry,hipEventDisableTiming),"MTP draft batch entry event");
            // The cycle-base copy, the head's row gathers and any earlier owner work precede the batch steps.
            hip_check_message(hipEventRecord(p.batch_entry,static_cast<hipStream_t>(p.owner->stream())),"MTP draft batch entry record");
            hip_check_message(hipStreamWaitEvent(static_cast<hipStream_t>(stream),p.batch_entry,0),"MTP draft batch entry wait");
            p.batch_stream=static_cast<hipStream_t>(stream);
        } catch(...) {p.failure();throw;}
    }
}
void HipMtpRuntime::draft_batch_leave() {
    auto& p=*impl_;
    try {p.batch_leave();} catch(...) {p.failure();throw;}
}
namespace {
// Per-owner buffers a draft step writes before it reads them (poisoned between the reference and the batch, and
// captured after every step together with the attention workspace and the status words).
constexpr std::array<HipMtpBuffer,14> batch_step_buffers{HipMtpBuffer::embedding,HipMtpBuffer::normalized_input,
    HipMtpBuffer::fused_wide,HipMtpBuffer::wide_work,HipMtpBuffer::hidden0,HipMtpBuffer::hidden1,HipMtpBuffer::injection,
    HipMtpBuffer::routes,HipMtpBuffer::route_weights,HipMtpBuffer::hyper_workspace,HipMtpBuffer::router_workspace,
    HipMtpBuffer::attention_workspace,HipMtpBuffer::wide_next,HipMtpBuffer::wide_current};
std::vector<std::uint8_t> read_device(std::uintptr_t address,std::uint64_t bytes) {
    std::vector<std::uint8_t> v(static_cast<std::size_t>(bytes));
    if(bytes) hip_check_message(hipMemcpy(v.data(),reinterpret_cast<const void*>(address),static_cast<std::size_t>(bytes),hipMemcpyDeviceToHost),
        "MTP draft batch verify readback");
    return v;
}
// One step's state of this owner (the caller completed the stream that carried it).
// fast_floats: the owner's fast MoE workspace size (its geometry; Qwen4's is smaller than Flash Next's literal).
std::vector<std::vector<std::uint8_t>> draft_batch_step_state(const HipMtpResources& owner,const HipMtpDraftHead& head,const float* fast,
    std::uint64_t fast_floats) {
    std::vector<std::vector<std::uint8_t>> out;
    for(const auto b:batch_step_buffers) {const auto v=owner.view(b);out.push_back(read_device(v.address,v.bytes));}
    {const auto v=owner.view(HipMtpBuffer::status);out.push_back(read_device(v.address,v.bytes));}
    out.push_back(read_device(reinterpret_cast<std::uintptr_t>(fast),fast_floats*sizeof(float)));
    out.push_back(read_device(reinterpret_cast<std::uintptr_t>(head.logits()),static_cast<std::uint64_t>(head.stats().rows)*sizeof(float)));
    out.push_back(read_device(reinterpret_cast<std::uintptr_t>(head.device_token(0)),static_cast<std::uint64_t>(owner.budget().maximum_candidate_depth)*4U));
    return out;
}
std::string draft_batch_state_difference(const std::vector<std::vector<std::uint8_t>>& a,const std::vector<std::vector<std::uint8_t>>& b) {
    static constexpr const char* names[]={"embedding","normalized","fused_wide","wide_work","hidden0","hidden1","injection","routes",
        "route_weights","hyper_ws","router_ws","attention_ws","wide_next","wide_current","status","moe_ws","head_logits","head_slots"};
    std::string what;
    for(std::size_t i=0;i<a.size() && i<b.size();++i) if(a[i]!=b[i]) {what+=" ";what+=i<std::size(names)?names[i]:"?";}
    if(a.size()!=b.size()) what+=" shape";
    return what;
}
}
namespace {
std::uint64_t fnv(const std::vector<std::uint8_t>& v) {
    std::uint64_t h=1469598103934665603ULL;for(const auto b:v) {h^=b;h*=1099511628211ULL;}return h;
}
// Verify coverage counters (printed with the verify summary).
struct VerifyCoverage {std::uint64_t members=0,steps=0,partial_groups=0,selection_rows=0,full_rows=0,selection_transitions=0,
    shrinking_steps=0,divergent_cycles=0,min_p_below=0,min_p_equal=0,min_p_above=0,after_rejection=0;};
VerifyCoverage& verify_coverage() {static VerifyCoverage c;return c;}
}
std::string draft_batch_verify_coverage() {
    const auto& c=verify_coverage();
    return "members="+std::to_string(c.members)+" steps="+std::to_string(c.steps)+" partial_groups="+std::to_string(c.partial_groups)+
        " selection_rows="+std::to_string(c.selection_rows)+" full_rows="+std::to_string(c.full_rows)+
        " selection_transitions="+std::to_string(c.selection_transitions)+" shrinking_steps="+std::to_string(c.shrinking_steps)+
        " divergent_requested="+std::to_string(c.divergent_cycles)+" min_p_below="+std::to_string(c.min_p_below)+
        " min_p_equal="+std::to_string(c.min_p_equal)+" min_p_above="+std::to_string(c.min_p_above)+
        " after_rejection="+std::to_string(c.after_rejection);
}
// Scratch both executions start from: the step buffers (except the wide input), the fast-MoE workspace, the head
// logits and device slots, the proposal cache rows the chain may write and a guard window past them, all 0xFF.
void HipMtpRuntime::Impl::batch_verify_poison(std::uint64_t first,std::uint64_t rows,std::uint64_t guard) {
    if(owner->qsa_pool()) owner->qsa_pool()->invalidate(true,first);
    const auto stream=static_cast<hipStream_t>(owner->stream());
    const auto capacity=owner->context_capacity();
    const auto kv=owner->view(HipMtpBuffer::kv);const auto ix=owner->view(HipMtpBuffer::raw_index);
    const auto kv_row=kv.bytes/capacity,ix_row=ix.bytes/capacity;
    const auto poison=[&](std::uintptr_t address,std::uint64_t bytes) {
        if(bytes) hip_check_message(hipMemsetAsync(reinterpret_cast<void*>(address),0xff,static_cast<std::size_t>(bytes),stream),"MTP draft batch verify poison");
    };
    for(const auto b:batch_step_buffers) if(b!=HipMtpBuffer::wide_current) {const auto v=owner->view(b);poison(v.address,v.bytes);}
    poison(reinterpret_cast<std::uintptr_t>(fast_workspace.get()),hip_mtp_fast_moe_workspace_floats_for(fast_moe_geometry())*sizeof(float));
    poison(reinterpret_cast<std::uintptr_t>(draft->logits()),static_cast<std::uint64_t>(draft->stats().rows)*sizeof(float));
    poison(reinterpret_cast<std::uintptr_t>(draft->device_token(0)),static_cast<std::uint64_t>(owner->budget().maximum_candidate_depth)*4U);
    poison(kv.address+first*kv_row,(rows+guard)*kv_row);poison(ix.address+first*ix_row,(rows+guard)*ix_row);
    copy(owner->view(HipMtpBuffer::wide_current),checkpoint.anchor->view());
    draft->begin_chain();
    if(cs.device_cut) draft->arm_cut(cs.cut,stream,cs.schedule); // begin_chain disarms; the chain (or its replay) keeps its cut
    hip_check_message(hipStreamSynchronize(stream),"MTP draft batch verify poison");
}
void HipMtpRuntime::draft_batch_verify_cap(std::uint32_t requested) {
    auto& p=*impl_;
    require(draft_batch_open() && p.cs.k==0U && requested,"MTP draft batch depth cap needs a freshly begun chain");
    if(requested<p.cs.requested) p.cs.requested=p.cs.depth=requested;
    if(p.cs.device_cut && p.cs.cut.requested!=p.cs.requested) {
        p.cs.cut.requested=p.cs.requested;p.draft->arm_cut(p.cs.cut,p.owner->stream(),p.cs.schedule);
    }
}
void HipMtpRuntime::draft_batch_verify_reference(std::span<HipMtpRuntime* const> members) {
    auto& coverage=verify_coverage();
    for(auto* m:members) {
        auto& p=*m->impl_;
        require(m->draft_batch_open() && p.cs.k==0U && p.checkpoint.anchor,"MTP draft batch verify needs a freshly begun chain");
        try {
            const auto saved=p.cs;
            const auto stream=static_cast<hipStream_t>(p.owner->stream());
            const auto capacity=p.owner->context_capacity();
            const auto kv=p.owner->view(HipMtpBuffer::kv);const auto ix=p.owner->view(HipMtpBuffer::raw_index);
            require(kv.bytes%capacity==0U && ix.bytes%capacity==0U,"MTP draft batch verify cache rows are not uniform");
            const auto kv_row=kv.bytes/capacity,ix_row=ix.bytes/capacity;
            Impl::BatchReference ref;ref.first=p.next_source;
            const auto rows=std::min<std::uint64_t>(saved.requested,capacity-ref.first);
            ref.guard_rows=std::min<std::uint64_t>(8U,capacity-ref.first-rows);
            // The committed prefix must be identical before the reference and after the batch.
            ref.prefix_hash=fnv(read_device(kv.address,ref.first*kv_row))^(fnv(read_device(ix.address,ref.first*ix_row))*31U);
            p.batch_verify_poison(ref.first,rows,ref.guard_rows);
            p.stage_hook=[&](unsigned stage) {
                hip_check_message(hipStreamSynchronize(stream),"MTP draft batch verify reference stage");
                if(stage==0U) ref.stages.emplace_back();
                ref.stages.back().push_back(draft_batch_step_state(*p.owner,*p.draft,p.fast_workspace.get(),hip_mtp_fast_moe_workspace_floats_for(p.fast_moe_geometry())));
            };
            try {while(p.chain_launch_step() && p.chain_after_step()) {}} catch(...) {p.stage_hook=nullptr;throw;}
            p.stage_hook=nullptr;
            hip_check_message(hipStreamSynchronize(stream),"MTP draft batch verify reference");
            if(p.cs.device_cut) if(const auto cut=p.draft->cut()) p.cs.depth=cut-1U;
            ref.depth=p.cs.depth;ref.steps=p.cs.k;
            ref.tokens=p.draft->read(ref.steps);
            for(std::uint32_t k=0;k<ref.steps;++k) {
                ref.probabilities.push_back(p.draft->probability(k));ref.runner_ups.push_back(p.draft->runner_up_probability(k));
                // Only steps followed by a stop decision (not the last requested one).
                if(saved.min_probability>0.0F && k+1U<saved.requested) {
                    if(ref.probabilities[k]<saved.min_probability) ++coverage.min_p_below;
                    else if(ref.probabilities[k]==saved.min_probability) ++coverage.min_p_equal;
                    else ++coverage.min_p_above;
                }
                const auto visible=ref.first+k+1U;const auto& mm=p.owner->model();
                const auto blocks=visible/mm.indexer_compress_ratio,topk=mm.indexer_budget/mm.indexer_compress_ratio;
                const auto selected=std::min(blocks,topk)*mm.indexer_compress_ratio+visible%mm.indexer_compress_ratio;
                if(selected%4U) ++coverage.partial_groups;
                if(blocks>topk) ++coverage.selection_rows; else ++coverage.full_rows;
                if(k && (blocks>topk)!=((visible-1U)/mm.indexer_compress_ratio>topk)) ++coverage.selection_transitions;
            }
            // The previous verified cycle of this owner proposed more rows than the target committed (a rejection),
            // and this cycle drafts after the teacher overwrite of the rejected rows.
            if(p.verify_previous_first && ref.first-p.verify_previous_first<p.verify_previous_steps+1U) ++coverage.after_rejection;
            ref.kv=read_device(kv.address+ref.first*kv_row,ref.steps*kv_row);
            ref.index=read_device(ix.address+ref.first*ix_row,ref.steps*ix_row);
            p.cs=saved;
            // The poison resets the reply and re-arms the saved cut: the batch starts from a fresh one.
            p.batch_verify_poison(ref.first,rows,ref.guard_rows);
            p.verify_previous_first=ref.first;p.verify_previous_steps=ref.steps;
            p.batch_reference=std::move(ref);
            ++coverage.members;
        } catch(...) {p.failure();throw;}
    }
}
void HipMtpRuntime::draft_batch_verify_stage(std::span<HipMtpRuntime* const> rows,void* stream,unsigned stage) {
    hip_check_message(hipStreamSynchronize(static_cast<hipStream_t>(stream)),"MTP draft batch verify stage");
    for(auto* m:rows) {
        auto& p=*m->impl_;
        if(!p.batch_reference) continue;
        auto& ref=*p.batch_reference;
        const auto k=p.cs.k;
        if(k>=ref.stages.size() || stage>=ref.stages[k].size()) {ref.mismatch+=" extra-step"+std::to_string(k);continue;}
        const auto what=draft_batch_state_difference(draft_batch_step_state(*p.owner,*p.draft,p.fast_workspace.get(),hip_mtp_fast_moe_workspace_floats_for(p.fast_moe_geometry())),ref.stages[k][stage]);
        if(!what.empty()) ref.mismatch+=" step"+std::to_string(k)+"/stage"+std::to_string(stage)+":"+what;
    }
}
void HipMtpRuntime::draft_batch_verify_step(std::span<HipMtpRuntime* const> members,std::span<HipMtpRuntime* const> rows,void* stream) {
    // Members that already stopped must keep their final state while the others step on.
    hip_check_message(hipStreamSynchronize(static_cast<hipStream_t>(stream)),"MTP draft batch verify step");
    auto& coverage=verify_coverage();++coverage.steps;
    if(rows.size()<members.size()) ++coverage.shrinking_steps;
    for(auto* m:members) {
        if(std::find(rows.begin(),rows.end(),m)!=rows.end()) continue;
        auto& p=*m->impl_;
        if(!p.batch_reference || p.batch_reference->stages.empty()) continue;
        auto& ref=*p.batch_reference;
        const auto what=draft_batch_state_difference(draft_batch_step_state(*p.owner,*p.draft,p.fast_workspace.get(),hip_mtp_fast_moe_workspace_floats_for(p.fast_moe_geometry())),ref.stages.back().back());
        if(!what.empty()) ref.mismatch+=" stopped-row-changed:"+what;
    }
}
std::uint32_t HipMtpRuntime::draft_batch_verify_check(std::span<HipMtpRuntime* const> members,void* stream) {
    hip_check_message(hipStreamSynchronize(static_cast<hipStream_t>(stream)),"MTP draft batch verify completion");
    std::uint32_t differing=0;std::uint32_t lo=UINT32_MAX,hi=0;
    for(auto* m:members) {
        auto& p=*m->impl_;
        std::string what;
        if(!p.batch_reference) what=" no-reference";
        else {
            const auto ref=std::move(*p.batch_reference);p.batch_reference.reset();
            what=ref.mismatch;lo=std::min(lo,ref.steps);hi=std::max(hi,ref.steps);
            const auto capacity=p.owner->context_capacity();
            const auto kv=p.owner->view(HipMtpBuffer::kv);const auto ix=p.owner->view(HipMtpBuffer::raw_index);
            const auto kv_row=kv.bytes/capacity,ix_row=ix.bytes/capacity;
            // A device cut is folded into cs.depth only by chain_finish, which runs after this check.
            const auto cut=p.cs.device_cut?p.draft->cut():0U;
            if((cut?cut-1U:p.cs.depth)!=ref.depth || p.cs.k!=ref.steps) what+=" depth/steps";
            else {
                if(p.draft->read(ref.steps)!=ref.tokens) what+=" tokens";
                for(std::uint32_t k=0;k<ref.steps;++k) {
                    if(std::bit_cast<std::uint32_t>(p.draft->probability(k))!=std::bit_cast<std::uint32_t>(ref.probabilities[k])) {what+=" probability";break;}
                    if(std::bit_cast<std::uint32_t>(p.draft->runner_up_probability(k))!=std::bit_cast<std::uint32_t>(ref.runner_ups[k])) {what+=" runner-up";break;}
                }
                if(read_device(kv.address+ref.first*kv_row,ref.steps*kv_row)!=ref.kv) what+=" kv-rows";
                if(read_device(ix.address+ref.first*ix_row,ref.steps*ix_row)!=ref.index) what+=" index-rows";
                if((fnv(read_device(kv.address,ref.first*kv_row))^(fnv(read_device(ix.address,ref.first*ix_row))*31U))!=ref.prefix_hash)
                    what+=" committed-prefix";
                // Rows past the chain's last step, and the guard window past the requested ones, must hold the poison.
                const auto requested=std::min<std::uint64_t>(p.cs.requested,capacity-ref.first);
                const auto tail=requested-ref.steps+ref.guard_rows;
                if(tail) {
                    const auto tail_kv=read_device(kv.address+(ref.first+ref.steps)*kv_row,tail*kv_row);
                    const auto tail_ix=read_device(ix.address+(ref.first+ref.steps)*ix_row,tail*ix_row);
                    if(std::any_of(tail_kv.begin(),tail_kv.end(),[](std::uint8_t x){return x!=0xffU;}) ||
                       std::any_of(tail_ix.begin(),tail_ix.end(),[](std::uint8_t x){return x!=0xffU;})) what+=" write-outside-proposal";
                }
            }
        }
        if(!what.empty()) {
            ++differing;
            std::fprintf(stderr,"draft batch verify MISMATCH at=%llu steps=%u rows=%zu:%s\n",static_cast<unsigned long long>(p.next_source),
                p.cs.k,members.size(),what.c_str());
        }
    }
    {
        std::uint32_t rlo=UINT32_MAX,rhi=0;
        for(auto* m:members) {rlo=std::min(rlo,m->impl_->cs.requested);rhi=std::max(rhi,m->impl_->cs.requested);}
        if(rlo!=rhi) ++verify_coverage().divergent_cycles;
    }
    (void)lo;(void)hi;
    return differing;
}
void HipMtpRuntime::draft_batch_launch(std::span<HipMtpRuntime* const> rows,void* stream,std::uint32_t shared_head_rows) {
    require(!rows.empty() && rows.size()<=draft_batch_capacity() && stream,"MTP draft batch launch is invalid");
    try {
        const auto n=rows.size();
        std::vector<MtpNativeContext> contexts;contexts.reserve(n);
        std::vector<HipMtpInputFusionRequest> fusion;fusion.reserve(n);
        std::vector<HipMtpFastMoeViews> moe;moe.reserve(n);
        std::vector<const std::uint32_t*> tokens(n,nullptr);std::vector<std::uint32_t> values(n,0U);
        std::vector<HipMtpDraftHead*> heads(n,nullptr);std::vector<const std::uint16_t*> hidden(n,nullptr);
        const auto k=rows.front()->impl_->cs.k;
        for(std::size_t r=0;r<n;++r) {
            auto& p=*rows[r]->impl_;
            require(p.active && p.batch_stream==static_cast<hipStream_t>(stream) && p.draft && p.forms.all() && !p.sampler &&
                !p.cs.device_draft && !p.cs.stop && p.cs.k<p.cs.requested && p.cs.k==k,"MTP draft batch row is not an entered open chain at this step");
            contexts.push_back(p.context(p.next_source+k));contexts.back().halt=p.step_halt();
            fusion.push_back(p.fusion());fusion.back().halt=contexts.back().halt;
            moe.push_back(p.fast_moe());moe.back().halt=contexts.back().halt;
            if(!k) contexts.back().continuation=p.device_seed.continuation();
            if(k) tokens[r]=p.draft->device_token(k-1U);
            else if(p.device_seed.input) tokens[r]=p.device_seed.input.get();
            else values[r]=p.checkpoint.pending;
            heads[r]=p.draft.get();hidden[r]=p.cs.hidden;
        }
        const auto& lead=*rows.front()->impl_;
        const auto inject=lead.hyper_injection_elements();
        const auto* hc=lead.hc_inject.get();
        // Step k of every row, in the one-token chain's order (chain_launch_step, fast greedy branch).
        // STRIX_MTP_DRAFT_BATCH_VERIFY: each stage's per-row state against the member's own chain at that stage.
        const bool verify=rows.front()->impl_->batch_reference.has_value();
        const auto stage=[&](unsigned s) {if(verify) draft_batch_verify_stage(rows,stream,s);};
        // The body launchers take at most hip_mtp_draft_batch_rows rows per launch. Up to that many rows this is one
        // strip, i.e. the same launches with the same arguments as before. A wider batch (STRIX_MTP_DRAFT_BATCH_WIDE)
        // runs each stage strip after strip on the batch stream; rows never read another row's state, so every row
        // still equals its own chain. The head takes all rows in one call and strips them itself.
        const auto batch_rows=static_cast<std::uint32_t>(n);
        const auto body_strips=hip_mtp_draft_head_strip_count(batch_rows);
        const std::span<const MtpNativeContext> all_contexts(contexts);
        const std::span<const HipMtpInputFusionRequest> all_fusion(fusion);
        const std::span<const HipMtpFastMoeViews> all_moe(moe);
        const std::span<const std::uint32_t* const> all_tokens(tokens);
        const std::span<const std::uint32_t> all_values(values);
        const auto each_strip=[&](const auto& body_launch) {
            for(std::uint32_t body_strip=0;body_strip<body_strips;++body_strip) {
                const auto part=hip_mtp_draft_head_strip(batch_rows,body_strip);
                body_launch(static_cast<std::size_t>(part.offset),static_cast<std::size_t>(part.count));
            }
        };
        each_strip([&](std::size_t part_at,std::size_t part_rows) {
            launch_hip_mtp_embedding_rows(all_contexts.subspan(part_at,part_rows),all_tokens.subspan(part_at,part_rows),all_values.subspan(part_at,part_rows),stream);});
        each_strip([&](std::size_t part_at,std::size_t part_rows) {launch_hip_mtp_input_fusion_draft_rows(all_fusion.subspan(part_at,part_rows),stream);});
        stage(0);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {
            launch_hip_mtp_hyper_mix_draft_rows(all_contexts.subspan(part_at,part_rows),MtpHyperRole::attention,hc,stream);});
        stage(1);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {launch_hip_mtp_indexer_rows(all_contexts.subspan(part_at,part_rows),stream);});
        stage(2);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {launch_hip_mtp_sparse_attention_draft_rows(all_contexts.subspan(part_at,part_rows),stream);});
        stage(3);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {
            launch_hip_mtp_inject_rows(all_contexts.subspan(part_at,part_rows),MtpInjectRole::attention,stream);});
        stage(4);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {
            launch_hip_mtp_hyper_mix_draft_rows(all_contexts.subspan(part_at,part_rows),MtpHyperRole::mlp,hc+inject,stream);});
        stage(5);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {launch_hip_mtp_route_rows(all_contexts.subspan(part_at,part_rows),stream);});
        stage(6);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {launch_hip_mtp_fast_moe_rows(all_moe.subspan(part_at,part_rows),stream);});
        stage(7);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {
            launch_hip_mtp_inject_rows(all_contexts.subspan(part_at,part_rows),MtpInjectRole::mlp,stream,!verify);});
        if(verify) {
            stage(8);
            each_strip([&](std::size_t part_at,std::size_t part_rows) {launch_hip_mtp_publish_next_rows(all_contexts.subspan(part_at,part_rows),stream);});
        }
        stage(9);
        each_strip([&](std::size_t part_at,std::size_t part_rows) {
            launch_hip_mtp_hyper_mix_draft_rows(all_contexts.subspan(part_at,part_rows),MtpHyperRole::head,nullptr,stream);});
        stage(10);
        HipMtpDraftHead::launch_rows(heads,hidden,k,shared_head_rows,stream);stage(11);
        host_phase_mark("2l draft batch step launch");
    } catch(...) {
        for(auto* m:rows) m->impl_->failure();
        throw;
    }
}
bool HipMtpRuntime::propose_chain_launch_step() {return impl_->chain_launch_step();}
bool HipMtpRuntime::propose_chain_after_step() {return impl_->chain_after_step();}
std::vector<std::uint32_t> HipMtpRuntime::propose_chain_finish() {return impl_->chain_finish();}
void HipMtpRuntime::bind_draft_token_hint(std::function<void(std::uint32_t, std::uint32_t)> hint) {
    impl_->draft_token_hint = std::move(hint);
}
void HipMtpRuntime::enqueue_resident_fixed_chain() {impl_->enqueue_resident_fixed_chain();}
HipMtpResidentDraft HipMtpRuntime::propose_chain_resident() {return impl_->chain_resident();}
std::vector<std::uint32_t> HipMtpRuntime::propose_chain_finish_joined() {return impl_->chain_finish(true);}
std::span<const float> HipMtpRuntime::draft_probabilities() const noexcept {return impl_->probabilities;}
void HipMtpRuntime::set_draft_sampler(std::shared_ptr<TokenSampler> sampler) {
    auto& p=*impl_;require(p.draft && !p.draft->paired_selector() && sampler && !p.sampler && !p.checkpoint.live() && !p.active && !p.broken,
        "MTP sampled drafts need an enabled idle draft chain, once before cycles");
    require(p.draft_exact || p.cache_profile==DraftCacheProfile::mixed,
        "uniform generation cache profiles currently require greedy drafts");
    p.sampler=std::move(sampler);
}
TokenDraft HipMtpRuntime::block_draft(std::uint64_t position,std::uint32_t token,
                                     const spec::ExactDistribution& law) const {
    require(law.mass(token) && law.support().size()<=16U,"invalid bounded block draft");
    std::vector<std::uint32_t> ids;
    std::vector<double> probabilities;
    for(const auto [id,mass]:law.support()) {
        require(id<resources().model().vocab_size,"block support outside vocabulary");
        ids.push_back(id);
        probabilities.push_back(static_cast<double>(mass)/spec::ExactDistribution::denominator);
    }
    return {position,token,make_token_distribution_from_probabilities(ids,probabilities),{}};
}
std::span<const TokenDraft> HipMtpRuntime::sampled_drafts() const noexcept {return impl_->sampled;}
std::span<const float> HipMtpRuntime::draft_runner_up_probabilities() const noexcept {return impl_->runner_ups;}
void HipMtpRuntime::dispatch_mtp_step(const MtpForwardStepContext& call) {
    auto& p=*impl_;
    try {
        require(call.cycle_input && call.binding && call.state_memory && call.manifest && call.runtime,
            "MTP dispatch lacks its typed physical source bindings");
        validate_mtp_draft_runtime_binding(*call.manifest,*call.runtime,*call.binding);
        validate_mtp_draft_state_memory_binding(plan_mtp_draft_state_memory(p.owner->plan().proposal_identity,p.owner->plan().state),*call.state_memory);
        require(call.binding->physical_binding_identity==p.owner->binding().physical_binding_identity &&
            call.binding->compatibility_identity==p.owner->binding().compatibility_identity &&
            call.state_memory->device_base==p.owner->state_memory().device_base &&
            call.state_memory->allocation_generation==p.owner->state_memory().allocation_generation &&
            call.state_memory->plan_identity==p.owner->state_memory().plan_identity,
            "MTP dispatch physical source differs from its native owner");
        p.stage(call);
    } catch(...) {if(p.active) p.failure();throw;}
}
MtpDraftCycleInput HipMtpRuntime::make_cycle_input(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,
    const MtpDraftRuntimeBinding& binding,const MtpDraftStateMemoryBinding& state,const SerialSessionContext& target,
    const DraftProposalStateContext& proposal,std::span<const std::uint32_t> prior) {
    auto& p=*impl_;p.qualification(plan,activated);
    validate_mtp_draft_proposal_phase(binding,proposal,target,DraftProposalStatePhase::proposal_active);
    validate_mtp_draft_runtime_binding(p.owner->manifest(),p.owner->runtime_binding(),binding);
    validate_mtp_draft_state_memory_binding(plan_mtp_draft_state_memory(plan.base.proposal_identity,plan.base.state),state);
    require(p.checkpoint.live() && same_session(target,p.checkpoint.anchor->committed_session()) &&
        prior.size()==p.candidates.size() && prior.size()<p.owner->budget().maximum_candidate_depth &&
        std::equal(prior.begin(),prior.end(),p.candidates.begin()) && state.device_base==p.owner->state_memory().device_base &&
        state.allocation_generation==p.owner->state_memory().allocation_generation,"MTP cycle history/state does not match its native owner");
    const auto v=p.owner->view(HipMtpBuffer::wide_current);
    MtpDraftCycleInput input{plan.base.proposal_identity,activated.activation_identity,target.runtime_compatibility_identity,
        prior.empty()?p.checkpoint.pending:prior.back(),p.next_source+1U,p.next_source,v.address,plan.base.state.state_width,2U,v.allocation_generation};
    p.start(input,prior.empty()?&*p.checkpoint.anchor:nullptr);return input;
}
std::uint32_t HipMtpRuntime::read_greedy_token(const QualifiedMtpDraftPlan& plan,const MtpDraftCycleInput& input,
    const MtpForwardExecutionResult& result,std::uint32_t index) {
    auto& p=*impl_;
    try {
        require_qualified_mtp_draft_plan(plan);
        require(plan.base.plan_identity==p.owner->plan().plan_identity && p.checkpoint.live() && index==p.candidates.size() && same_input(input,p.current) &&
            plan.native_arithmetic_profile_identity==p.profile &&
            result.completed_steps==p.native_steps.size() && result.next_state_published && result.logits_published,
            "MTP token read does not match a complete pending native forward");
        const auto token=p.finish();
        if(index==0U) p.checkpoint.first_cache_reusable=p.checkpoint.anchor && p.current.hidden_source_position==p.checkpoint.position &&
            p.current.seed_position==p.checkpoint.position+1U && p.current.seed_token_id==p.checkpoint.pending;
        p.candidates.push_back(token);return token;
    } catch(...) {if(p.active) p.failure();throw;}
}
void HipMtpRuntime::defer_next_reconcile_completion(bool defer) noexcept {impl_->defer_reconcile=defer;}
void HipMtpRuntime::settle_deferred() {
    auto& p=*impl_;
    try {p.owner->settle_deferred();} catch(...) {p.failure();throw;}
}
std::array<std::uint64_t,3> HipMtpRuntime::deferred_completion_counts() const noexcept {return impl_->owner->deferred_counts();}
void HipMtpRuntime::set_reconciliation_rows(std::span<const HipMtpReplayRow> rows,const HipMtpTargetHiddenTicket& final_target) {
    auto& p=*impl_;
    const auto max_reconcile=std::max<std::size_t>(p.owner->budget().maximum_candidate_depth+1U,spec::kSpecMaxVerifyRows);
    require(p.checkpoint.live() && !p.active && rows.size()<=max_reconcile,
        "MTP reconciliation requires its bounded completed proposal");p.validate_ticket(final_target);
    require(final_target.same_producer(*p.checkpoint.anchor) &&
        final_target.source_position()+1U==final_target.committed_session().next_position &&
        final_target.source_position()>=p.checkpoint.position &&
        final_target.source_position()-p.checkpoint.position==rows.size(),"MTP reconciliation target rows do not cover the checkpoint frontier");
    for(std::size_t i=0;i<rows.size();++i) {
        p.validate_ticket(rows[i].hidden);require(rows[i].hidden.source_position()==p.checkpoint.position+i &&
            rows[i].hidden.same_producer(*p.checkpoint.anchor),"MTP reconciliation source row changed");
        const auto& next=i+1U<rows.size()?rows[i+1U].hidden:final_target;
        require_chain(rows[i].hidden,next);require(rows[i].next_input_token==next.input_token(),"MTP reconciliation is not actual teacher-forced target input");
        if(!i) require(same_session(rows[i].hidden.committed_session(),p.checkpoint.anchor->committed_session()),"MTP reconciliation checkpoint history changed");
    }
    if(rows.empty()) require(same_session(final_target.committed_session(),p.checkpoint.anchor->committed_session()),"MTP empty reconciliation changed target history");
    p.checkpoint.stage_committed(rows, final_target);
}
void HipMtpRuntime::reconcile_after_target(const QualifiedMtpDraftPlan& plan,const ActivatedMtpDraftPlan& activated,
    const MtpDraftRuntimeBinding& binding,const MtpDraftStateMemoryBinding& state,const DraftProposalStateContext& proposal,
    const SerialSessionContext& target,std::span<const std::uint32_t> emitted) {
    auto& p=*impl_;p.qualification(plan,activated);
    validate_mtp_draft_proposal_phase(binding,proposal,target,DraftProposalStatePhase::reconciliation_required);
    validate_mtp_draft_runtime_binding(p.owner->manifest(),p.owner->runtime_binding(),binding);
    validate_mtp_draft_state_memory_binding(plan_mtp_draft_state_memory(plan.base.proposal_identity,plan.base.state),state);
    const auto max_reconcile=std::max<std::size_t>(p.owner->budget().maximum_candidate_depth+1U,spec::kSpecMaxVerifyRows);
    require(p.checkpoint.live() && !p.active && p.checkpoint.final_target && same_session(target,p.checkpoint.final_target->committed_session()) &&
        state.device_base==p.owner->state_memory().device_base && state.allocation_generation==p.owner->state_memory().allocation_generation &&
        emitted.size()<=max_reconcile,"MTP reconciliation requires actual committed target rows and owner state");
    // Output tokens do not attest draft-cache correctness; real committed
    // tickets and complete teacher-pair coverage above are the authority.
    host_phase_mark("9a reconcile validation");
    const bool defer=std::exchange(p.defer_reconcile,false);
    {
        const auto admission=p.owner->admit_native_entry();
        for(const auto& row:p.checkpoint.replay) p.preflight(row.hidden.source_position(),row.next_input_token,true,true);
    }
    host_phase_mark("9b reconcile preflight");
    try {
        // Earlier occupied rows were never overwritten. The proposal suffix
        // is invalid until actual teacher pairs overwrite its committed prefix.
        const auto invalidate = [&](std::uint64_t first) {
            if (p.owner->qsa_pool()) p.owner->qsa_pool()->invalidate(true, first);
        };
        const bool admit_first_cache = !p.draft || p.draft_exact || p.cache_profile!=DraftCacheProfile::teacher;
        spec::reconcile_resident_causal_draft(p.checkpoint, p.next_source, p.last_target, p.last_teacher_next_input,
            admit_first_cache, invalidate, [&](const HipMtpReplayRow& row) { p.reuse_first_teacher_cache(row); },
            [&](std::span<const HipMtpReplayRow> rows) {
                if (!p.draft) {
                    for (const auto& row : rows) p.teacher_cache(row.hidden,row.next_input_token);
                    return;
                }
                host_phase_mark("9c reuse first cache");
                p.teacher_cache_rows(rows,!p.draft_exact && p.cache_profile==DraftCacheProfile::fast,defer);
                host_phase_mark("9d teacher cache rows (gpu+sync)");
                p.draft->observe(emitted);
                host_phase_mark("9e draft observe");
            });
        p.candidates.clear();
        // Diagnostic only: compare the occupied proposer prefix across schedules.
        static const bool audit=strix::envcfg::flag("STRIX_MTP_CACHE_AUDIT", false);
        if(audit) {
            const auto cache=cache_state();
            const auto kv_bytes=cache.logical_rows*cache.kv_row_bytes;
            const auto raw_bytes=cache.logical_rows*cache.raw_index_row_bytes;
            require(kv_bytes<=cache.kv.bytes && raw_bytes<=cache.raw_index.bytes &&
                kv_bytes+raw_bytes<=(1ULL<<30U),"MTP cache audit exceeds occupied views or 1 GiB");
            std::vector<std::byte> kv(static_cast<std::size_t>(kv_bytes)),raw(static_cast<std::size_t>(raw_bytes));
            const auto proof=p.owner->admit_native_entry();p.owner->mark_submitted();
            if(kv_bytes)hip_check_message(hipMemcpyAsync(kv.data(),reinterpret_cast<const void*>(cache.kv.address),kv.size(),
                hipMemcpyDeviceToHost,static_cast<hipStream_t>(p.owner->stream())),"MTP cache audit KV read");
            if(raw_bytes)hip_check_message(hipMemcpyAsync(raw.data(),reinterpret_cast<const void*>(cache.raw_index.address),raw.size(),
                hipMemcpyDeviceToHost,static_cast<hipStream_t>(p.owner->stream())),"MTP cache audit raw-index read");
            p.owner->complete();
            const auto kh=model_content_identity_hex(sha256_bytes(std::span<const std::byte>(kv)));
            const auto rh=model_content_identity_hex(sha256_bytes(std::span<const std::byte>(raw)));
            std::fprintf(stderr,"mtp_cache at=%llu profile=%s kv=%s raw=%s\n",
                static_cast<unsigned long long>(p.next_source),draft_cache_profile(),kh.c_str(),rh.c_str());
        }
    } catch(...) {p.failure();throw;}
}
} // namespace strix
