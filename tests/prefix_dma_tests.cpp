#include "../apps/hip_prefix_state_cache.hpp"
#include "strix/prompt_terminal_diagnostics.hpp"
#include "strix/spec/verify/mtp_target_window_payload.hpp"
#include "strix/serve/state_cache_stats.hpp"
#include "strix/serve/group_member_outcomes.hpp"
#include "strix/serve/engine.hpp"
#include <array>
#include <stdexcept>
#include <climits>
#include <cstdio>
#include <string>
#include <deque>
#include <map>
#include <iostream>
#include "strix/levers.hpp"
#ifdef _WIN32
#include <stdlib.h>
static int setenv(const char* name, const char* value, int) { return _putenv_s(name, value); }
static int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif

extern thread_local bool prefix_test_fail_host_allocations;
extern thread_local int prefix_test_fail_after;

namespace {
bool queued = false, freed_pending = false, allocation_failure = false;
hipError_t drain_error = hipSuccess, copy_error = hipSuccess;
unsigned copies_before_failure = UINT_MAX;
bool copy_fail_once = false;
unsigned calls = 0, waits = 0, copies = 0, live_streams = 0, streams_created = 0;
unsigned resource_calls=0;
bool stream_failure=false;
bool snapshot_shim=false;
// Destinations of the copies queued since the last successful drain (fixed storage: the shim never allocates here).
std::array<const void*,256> pending_destinations{};
std::size_t pending_count=0;
struct ShimEvent {bool ready=false;};
std::map<hipStream_t,std::deque<std::function<bool()>>> operations;
void pump(hipStream_t stream) {
    auto& q=operations[stream];
    while(!q.empty() && q.front()()) q.pop_front();
}

void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
}
extern "C" hipError_t hipStreamCreateWithFlags(hipStream_t* p, unsigned) { ++resource_calls; if(stream_failure) return hipErrorOutOfMemory; ++live_streams; ++streams_created; *p = reinterpret_cast<void*>(1); return hipSuccess; }
extern "C" hipError_t hipStreamDestroy(hipStream_t) { ++resource_calls; --live_streams; return hipSuccess; }
extern "C" hipError_t hipDeviceSynchronize() { return hipSuccess; }
extern "C" hipError_t hipStreamSynchronize(hipStream_t stream) {
    ++waits;
    if(snapshot_shim && drain_error==hipSuccess) pump(stream);
    if (drain_error == hipSuccess) {queued = false;pending_count=0;}
    return drain_error;
}
extern "C" hipError_t hipMemcpyAsync(void* dest, const void* src, std::size_t n, hipMemcpyKind, hipStream_t stream) {
    ++copies;
    const auto error = copies_before_failure == 0 ? hipErrorUnknown : copy_error;
    if (copies_before_failure != UINT_MAX && copies_before_failure != 0) --copies_before_failure;
    if (error != hipSuccess && copy_fail_once) copies_before_failure = UINT_MAX;
    if(snapshot_shim) {
        if(error==hipSuccess) operations[stream].push_back([=] {std::memcpy(dest,src,n);return true;});
    } else {
        queued=true;
        if(pending_count<pending_destinations.size()) pending_destinations[pending_count++]=dest;
    }
    return error;
}
extern "C" hipError_t hipMalloc(void** p,std::size_t n) {
    ++resource_calls; if(allocation_failure) return hipErrorOutOfMemory;
    *p=new std::byte[n];return hipSuccess;
}
extern "C" hipError_t hipFree(void* p) {++resource_calls;delete[] static_cast<std::byte*>(p);return hipSuccess;}
extern "C" hipError_t hipEventCreateWithFlags(hipEvent_t* p,unsigned) {++resource_calls;*p=new ShimEvent;return hipSuccess;}
extern "C" hipError_t hipEventDestroy(hipEvent_t p) {++resource_calls;delete static_cast<ShimEvent*>(p);return hipSuccess;}
extern "C" hipError_t hipEventRecord(hipEvent_t p,hipStream_t stream) {
    static_cast<ShimEvent*>(p)->ready=false;
    operations[stream].push_back([=] {static_cast<ShimEvent*>(p)->ready=true;return true;});return hipSuccess;
}
extern "C" hipError_t hipEventQuery(hipEvent_t p) {
    if(drain_error!=hipSuccess) return drain_error;
    return static_cast<ShimEvent*>(p)->ready?hipSuccess:hipErrorNotReady;
}
extern "C" hipError_t hipEventSynchronize(hipEvent_t p) {
    ++waits;
    for(unsigned i=0;i<3;++i) for(auto& [stream,q]:operations) { (void)q;pump(stream); }
    return hipEventQuery(p);
}
extern "C" hipError_t hipStreamWaitEvent(hipStream_t stream,hipEvent_t p,unsigned) {
    operations[stream].push_back([=] {return static_cast<ShimEvent*>(p)->ready;});return hipSuccess;
}
extern "C" hipError_t hipHostMalloc(void** p,std::size_t n,unsigned) {return hipMalloc(p,n);}
extern "C" hipError_t hipHostFree(void* p) {return hipFree(p);}
extern "C" const char* hipGetErrorString(hipError_t) { return "injected HIP failure"; }

void async_snapshot_tests();
void named_capture_refusal_tests();
void publication_allocation_tests();
void sync_publication_allocation_tests();
void terminal_completion_allocation_tests();
void prefix_test_refuse_metadata(strix::PrefixStateCache& cache);
void batch_snapshot_tests();
void cancelled_checkpoint_retry_tests();
void cohort_restore_tests();
void batch_contract_class_grid_tests();
void cohort_two_phase_tests();
void cohort_l1_grouped_tests();
void split_snapshot_tests();
void rtx_import_prefix_cache_tests();

void prefix_dma_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    {
        // A served request's prompt-state diagnostic reports its failure on the line and never throws.
        const auto line = [](auto digest) {
            std::FILE* file = std::tmpfile();
            require(file != nullptr, "temporary file");
            print_target_state_digest(file, "prompt", 4096U, digest);
            std::rewind(file);
            std::string text(256, '\0');
            text.resize(std::fread(text.data(), 1, text.size(), file));
            std::fclose(file);
            return text;
        };
        const auto ok = line([] { return sha256_bytes(std::as_bytes(std::span("state", 5))); });
        require(ok.starts_with("qwen-target-state phase=prompt position=4096 sha256=") &&
                ok.find("error=") == std::string::npos, "successful digest prints its hex on the line");
        const auto failed = line([]() -> ModelContentIdentity { throw std::invalid_argument("target digest history/frontier differs"); });
        require(failed == "qwen-target-state phase=prompt position=4096 error=target digest history/frontier differs\n",
                "failed digest is logged on the line instead of failing the request");
    }
    {
        const auto id=sha256_bytes(std::as_bytes(std::span("attach",6)));
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        const auto alloc=[](std::uint64_t n) {return PrefixCacheBuffer{
            std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};};
        const auto store=[&] {return std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},alloc);};
        unsigned restored=0;
        const auto bind=[&](HipPrefixStateCacheSession& c) {
            bind_mtp_prefix_cache(c,1,8,2,2,3,16,id,17,19,true,false,true,true,
                [&](std::uint64_t p) {restored=static_cast<unsigned>(p);});
        };
        auto explicit_store=store();
        auto legacy=std::make_unique<HipPrefixStateCacheSession>(explicit_store,id,2,2,ModelContract{},layout,memory);
        bind(*legacy);
        std::shared_ptr<PrefixStateCache> automatic_store;
        std::unique_ptr<HipPrefixStateCacheSession> registry;
        HipPrefixStateCacheSession* cache=nullptr;
        const auto rollback=[&] {cache=nullptr;registry.reset();automatic_store.reset();};
        const auto attach=[&] {
            automatic_store=store();
            registry=std::make_unique<HipPrefixStateCacheSession>(automatic_store,id,2,2,ModelContract{},layout,memory);
            cache=registry.get();
        };
        finalize_cache_attachment(attach,[&] {if(cache) bind(*cache);},rollback);
        require(cache && registry && automatic_store && live_streams==2,"admitted attach owns exactly one registry/stream");
        const auto a=legacy->rtx_layout({}), b=cache->rtx_layout({});
        require(legacy->identity()==cache->identity() && a.identity_extension_hex==b.identity_extension_hex &&
            a.cache_identity_hex==b.cache_identity_hex && rtx_state_geometry_identity(a)==rtx_state_geometry_identity(b),
            "legacy and attached identities and descriptor geometry identical at the same B");
        require(a.rows.size()==2 && b.rows.size()==2 && a.fixed.size()==1 && b.fixed.size()==1 &&
            a.row_bytes==10 && a.fixed_bytes==256,"shared binding descriptor counts and sizes");
        for(std::size_t i=0;i<a.rows.size();++i) require(a.rows[i].id==b.rows[i].id &&
            a.rows[i].bytes_per_row==b.rows[i].bytes_per_row && a.rows[i].shift==b.rows[i].shift,"row descriptors identical");
        require(a.fixed[0].id==b.fixed[0].id && a.fixed[0].bytes==b.fixed[0].bytes &&
            a.fixed[0].offset==b.fixed[0].offset,"fixed descriptors identical");
        // Capture/restore exercises both the registered addresses and restore callback.
        SerialSessionContext state;state.state_layout_identity=1;state.next_position=state.committed_tokens=2;
        state.arithmetic_lineage=prepare_prefill_chunk_lineage(state.arithmetic_lineage,0,2,1,2,1);
        const std::vector<std::uint32_t> tokens(8,1);
        legacy->after_block(state,tokens);
        SerialSessionContext fresh;fresh.state_layout_identity=1;
        require(legacy->begin_request(fresh,tokens)==2 && restored==2,"legacy restore hook bound");
        restored=0;cache->after_block(state,tokens);fresh={};fresh.state_layout_identity=1;
        require(cache->begin_request(fresh,tokens)==2 && restored==2,"attached restore hook bound identically");
        rollback();legacy.reset();explicit_store.reset();
        require(!cache && !registry && !automatic_store && live_streams==0,"optional owners released");
        const auto created=streams_created;
        for(unsigned reason=0;reason<4;++reason) {
            CacheLateFit fit; // unknown late observation
            if(reason) {fit.observation_id=1;fit.limits_consistent=fit.aliasing_known=true;
                fit.U=128ULL<<30;fit.L=64ULL<<30;fit.A=reason==1?1:64ULL<<30;
                fit.F=fit.E=fit.S=fit.device_unpaid=0;fit.checkpoint=reason==3?5ULL<<30:4096;fit.device_free=reason==2?std::optional<std::uint64_t>{}:0;}
            finalize_cache_attachment([&] {if(fit_cache_late(fit).budget) attach();},[&] {if(cache) bind(*cache);},rollback);
            require(!cache && !registry && !automatic_store && live_streams==0 && streams_created==created,
                "late decline creates zero cache, registry or stream owners");
        }
        for(unsigned failure=0;failure<3;++failure) {
            stream_failure=failure==0;
            finalize_cache_attachment([&] {attach();if(failure==1) throw std::bad_alloc();},[&] {
                bind(*cache);if(failure==2) throw std::runtime_error("binding failure");},rollback);
            stream_failure=false;
            require(!cache && !registry && !automatic_store && live_streams==0,"setup or extension failure destroys every optional owner");
        }
        StateCacheStatsMirror mirror;
        finalize_cache_attachment([&] {
            automatic_store=store();mirror.publish(prefix_snapshot(*automatic_store));
            throw std::bad_alloc(); // publication succeeded; registry setup did not
        },[] {},[&] {rollback();mirror.publish({});});
        const auto mirrored=serve::parse_json(mirror.read());
        require(mirrored.find("ram_budget")->as_int()==0 &&
            !mirrored.find("engine")->find("state_cache")->find("prefix_enabled")->as_bool(),
            "partial setup rollback reseeds the published OFF mirror");
        bool bound=false;
        finalize_cache_attachment([&] {
            attach();mirror.publish(prefix_snapshot(*automatic_store));
        },[&] {
            bind(*cache);cache->attach_capture_pool(true);bound=true;
        },[&] {rollback();mirror.publish({});},[&] {
            require(bound,"startup publication follows successful binding");
            mirror.publish(prefix_snapshot(cache->store()));
        });
        const auto startup=serve::parse_json(mirror.read());
        const auto* prefix=startup.find("engine")->find("state_cache")->find("prefix");
        const auto live=automatic_store->counters();
        require(prefix->find("host_bytes")->as_int()==8192 && live.host_bytes==8192 &&
            prefix->find("pool_bytes")->as_int()==static_cast<std::int64_t>(live.pool_bytes) && live.pool_bytes>0 &&
            prefix->find("pool_metadata_reserved")->as_int()==static_cast<std::int64_t>(live.pool_metadata_reserved) &&
            prefix->find("pool_free_bytes")->as_int()==static_cast<std::int64_t>(live.pool_free_bytes) &&
            prefix->find("pool_staging_bytes")->as_int()==static_cast<std::int64_t>(live.pool_staging_bytes) &&
            live.pool_staging_bytes>0 && prefix->find("inserted")->as_int()==0 && prefix->find("lookups")->as_int()==0,
            "before-first-request mirror includes all finalized pool commitments");
        rollback();
        auto observer=std::make_unique<HipPrefixStateCacheSession>(nullptr,id,2,2,ModelContract{},layout,memory);
        bind(*observer);
        const auto imports=std::make_shared<RtxStateImportRegistry>(alloc);
        SerialSessionContext off_fresh;off_fresh.state_layout_identity=1;
        observer->set_rtx_facts({});
        observer->enable_rtx_import(imports,off_fresh);
        const auto off_layout=observer->rtx_layout({});
        const auto off_identity=observer->identity();
        cache=observer.get();
        for(unsigned failure=0;failure<3;++failure) {
            finalize_cache_attachment([&] {attach();if(failure==0) throw std::bad_alloc();},[&] {
                bind(*cache);
                if(failure==1) throw std::bad_alloc();
                cache->set_rtx_facts({});
                if(failure==2) throw std::runtime_error("import registry publication failure");
            },[&] {registry.reset();automatic_store.reset();cache=observer.get();});
            const auto actual=cache->rtx_layout({});
            require(cache==observer.get() && cache->identity()==off_identity &&
                actual.rows.size()==off_layout.rows.size() && actual.fixed.size()==off_layout.fixed.size() &&
                rtx_state_geometry_identity(actual)==rtx_state_geometry_identity(off_layout) &&
                imports->layout() && rtx_state_geometry_identity(*imports->layout())==rtx_state_geometry_identity(off_layout) && live_streams==1,
                "failed optional attach preserves fully bound OFF observer and import geometry");
        }
        observer.reset();cache=nullptr;
    }
    {
        const std::array<float,4> row{0.0F,-0.0F,1.0F,-2.0F};
        require(!raw_fp32_logits_digest({}),"missing terminal row fails closed");
        require(raw_fp32_logits_digest(row)==sha256_bytes(std::as_bytes(std::span(row))),
            "terminal digest hashes the full raw FP32 vocabulary row");
        OutputLogitsChain chain;chain.append(raw_fp32_logits_digest(row));
        const auto first=chain.digest;chain.append(raw_fp32_logits_digest(row));
        require(chain.rows==2 && chain.digest!=first,"every output row extends the logits chain");
        // Ticket snapshots must outlive owner reuse and terminal-stripe overwrite/reset.
        auto owner_digest=raw_fp32_logits_digest(row);
        OutputLogitsSnapshot ticket;ticket.capture(owner_digest);
        const auto saved=ticket.digest;
        // The window lease moved into the shared payload header. Keep both
        // independent diagnostic channels when tickets outlive scratch reuse.
        MtpTargetWindowLease window;window.tokens.resize(2);window.terminal_digest=saved;
        require(!window.terminal_logits_digest(0) && window.terminal_logits_digest(1)==saved,
            "uncertified window preserves terminal-only diagnostics");
        auto different=row;different[0]=7.0F;const auto second=raw_fp32_logits_digest(different);
        window.row_digests={saved,second};window.logit_digests={*saved,*second};
        require(window.terminal_logits_digest(0)==saved && window.terminal_logits_digest(1)==second &&
            !window.terminal_logits_digest(2),"certified moved lease resolves each row separately");
        OutputLogitsSnapshot accepted;accepted.capture(window.terminal_logits_digest(0));
        const auto committed_step=window.logit_digests[0];
        window.row_digests.clear();window.logit_digests.clear();window.terminal_digest.reset();
        require(accepted.digest==saved && committed_step==*saved,
            "moved lease preserves per-row terminal snapshots and committed-step hashes");
        auto stripe=row;stripe[0]=42.0F;
        owner_digest=raw_fp32_logits_digest(stripe);
        require(ticket.digest==saved && ticket.digest!=owner_digest,"ticket digest survives stripe reuse");
        owner_digest.reset();
        require(ticket.digest==saved,"ticket digest survives owner reset");
        // A missing row poisons just this request, even if later rows exist.
        chain.append({});chain.append(saved);
        require(chain.error && !chain.complete(2) && chain.rows==2,"missing output row fails closed without throwing");
        OutputLogitsChain other;other.append(ticket.digest);
        require(other.complete(1),"another request completes after a diagnostic failure");
        OutputLogitsChain short_chain;short_chain.append(saved);
        require(!short_chain.complete(2),"missing bonus row fails coverage");
        set_prefix_batch_certification_enabled(true);
        require(prefix_batch_certification_enabled(),"resolved policy crosses translation units");
        set_prefix_batch_certification_enabled(false);
        require(!prefix_batch_certification_enabled(),"default policy remains off");
        auto changed=row;changed[1]=0.0F;
        require(raw_fp32_logits_digest(changed)!=raw_fp32_logits_digest(row),"terminal digest preserves signed zero bits");
        SerialSessionContext session;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
        const auto original=terminal_generations_lineage_digest(session);
        session.state.generations[0]++;
        require(terminal_generations_lineage_digest(session)!=original,"terminal metadata covers generations");
        session.state.generations[0]--;
        session.arithmetic_lineage.intervals.back().reduction_plan_identity++;
        require(terminal_generations_lineage_digest(session)!=original,"terminal metadata covers canonical lineage intervals");
        session.arithmetic_lineage.intervals.back().reduction_plan_identity--;
        session.arithmetic_lineage.tainted=true;
        require(terminal_generations_lineage_digest(session)!=original,"terminal metadata covers taint");
    }
    {
        PrefixStateCacheIdentityInputs in;
        in.model_content=sha256_bytes(std::as_bytes(std::span("model",5)));
        in.block_rows=1024; in.state_layout_identity=1; in.runtime_compatibility_identity=2;
        in.decode_execution_identity=3; in.prefill_execution_identity=4; in.tiled_execution_identity=5;
        require(prefix_effective_execution_signature("effective-cli",false,false,{},0U) !=
                prefix_effective_execution_signature("effective-cli",false,false,{},1U),
                "v5 canonical signature must bind the resolved prefill mask");
        const auto signature=[&] {return prefix_effective_execution_signature("effective-cli",false,false);};
        in.effective_execution=signature();
        const auto original=prefix_state_cache_identity(in);
        for (const char* name : {"STRIX_QWEN_PROFILE_ALLOW_PENDING", "STRIX_QWEN_PROFILE_OWNED_moe_route_bf16"}) {
            const char* old = std::getenv(name);
            const std::optional<std::string> saved = old ? std::optional<std::string>{old} : std::nullopt;
            ::setenv(name, "1", 1); in.effective_execution = signature();
            require(prefix_state_cache_identity(in) == original, "profile metadata preserves prefix namespace");
            if (saved) ::setenv(name, saved->c_str(), 1); else ::unsetenv(name);
        }
        {
            // STRIX_QPF2K_SCHED bit 2 where the route never defers (MTP bridge/HTTP, defaulted CLI prefix cache): the
            // namespace binds the executed schedule, so 14 there keeps the schedule-12 entries; a deferring route,
            // 13 and the startup provenance marker behave as before.
            const char* old=::strix::levers::raw("STRIX_QPF2K_SCHED");
            const std::optional<std::string> saved=old?std::optional<std::string>{old}:std::nullopt;
            const auto key=[&](const char* sched,bool defers) {
                ::setenv("STRIX_QPF2K_SCHED",sched,1);
                in.effective_execution=prefix_effective_execution_signature("effective-cli",false,false,{},prefill_options_active(),defers);
                return prefix_state_cache_identity(in);
            };
            const auto twelve=key("12",true);
            require(key("12",false)==twelve,"schedule 12 has no bit 2 to mask");
            require(key("14",false)==twelve,"a non-deferring route keeps the schedule-12 prefix namespace");
            require(key("14",true)!=twelve,"a deferring route binds schedule 14");
            require(key("13",false)!=twelve && key("15",false)==key("13",true),"only bit 2 is masked");
            ::setenv("STRIX_QPF2K_SCHED","14",1);
            in.effective_execution=prefix_effective_execution_signature("effective-cli",false,false);
            const auto unmarked=prefix_state_cache_identity(in);
            ::setenv("STRIX_QPF2K_PRE_INJECTED","1",1);
            in.effective_execution=prefix_effective_execution_signature("effective-cli",false,false);
            require(prefix_state_cache_identity(in)==unmarked,"startup provenance marker is not part of the namespace");
            ::unsetenv("STRIX_QPF2K_PRE_INJECTED");
            if(saved) ::setenv("STRIX_QPF2K_SCHED",saved->c_str(),1); else ::unsetenv("STRIX_QPF2K_SCHED");
            in.effective_execution=signature();
        }
        for(const char* name : {"STRIX_QSA_UNION_MERGE","STRIX_QSA_SCORE_ROWS64","STRIX_QSA_POOL_PACKED",
                "STRIX_QSA_DECODE_POOL","STRIX_QSA_DECODE_SELECT","STRIX_QSA_DECODE_POOL_BF16","STRIX_QSA_DECODE_POOL_CHECK","STRIX_PREFILL_MOE_MERGE_VEC",
                "STRIX_QPF2K_DEFAULTS","STRIX_BASELINE","STRIX_QPF2K_QSA_MASK","STRIX_QPF2K_MOE_ROUTE_BF16"}) {
            const char* old=std::getenv(name);
            const std::optional<std::string> saved=old?std::optional<std::string>{old}:std::nullopt;
            ::setenv(name,"0",1); in.effective_execution=signature();
            const auto off=prefix_state_cache_identity(in);
            ::setenv(name,"1",1); in.effective_execution=signature();
            require(prefix_state_cache_identity(in)!=off,"one runtime control changes the prefix namespace");
            if(saved) ::setenv(name,saved->c_str(),1); else ::unsetenv(name);
        }
        in.effective_execution=prefix_effective_execution_signature("effective-cli",true,false);
        require(prefix_state_cache_identity(in)!=original,"CLI baseline suppression changes the key");
        in.effective_execution=prefix_effective_execution_signature("effective-cli",false,true);
        require(prefix_state_cache_identity(in)!=original,"GSQ suppression changes the key");
        {
            SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
            SessionStateMemoryBinding memory;memory.layout_identity=1;
            QwenTiledPlanConfig plan;plan.rows=2;plan.block={2,QwenPlanOutput::terminal};
            QwenBatchConfig batch;
            const auto binding=[&](const ModelContentIdentity& sig) {
                HipPrefixStateCacheSession adapter({},sig,2,2,ModelContract{},layout,memory);
                adapter.set_plan(plan,8,true,2,batch);
                return std::pair{adapter.active_identity(),adapter.execution_certificate(2)};
            };
            const auto base=binding(signature());
            for(const char* name : {"STRIX_QSA_UNION_MERGE","STRIX_QSA_SCORE_ROWS64","STRIX_QSA_POOL_PACKED",
                    "STRIX_QSA_DECODE_POOL","STRIX_QSA_DECODE_SELECT","STRIX_QSA_DECODE_POOL_BF16","STRIX_QSA_DECODE_POOL_CHECK","STRIX_PREFILL_MOE_MERGE_VEC",
                    "STRIX_CTX_EXACT_MEMORY","STRIX_QSA_SCORE_RING","STRIX_QSA_SCORE_RING_ROWS","STRIX_TERMINAL_LOGITS_ARENA",
                    "STRIX_QPF2K_DEFAULTS","STRIX_BASELINE","STRIX_QPF2K_QSA_MASK","STRIX_QPF2K_MOE_ROUTE_BF16",
                    "STRIX_PROMPT_BATCH_SHARED","STRIX_BATCH_SERVICE_MS","STRIX_BATCH_SERVICE_LOOKAHEAD",
                    "STRIX_BATCH_PROMPT_SHARE","STRIX_BATCH_SHORT_FIRST_ROWS","STRIX_BATCH_INTERLEAVE"}) {
                const char* old=std::getenv(name);
                const std::optional<std::string> saved=old?std::optional<std::string>{old}:std::nullopt;
                ::setenv(name,"0",1);const auto off=binding(signature());
                ::setenv(name,"1",1);const auto on=binding(signature());
                require(off.first!=on.first && off.second!=on.second,"canonical v4 control binds batch namespace and certificate");
                if(saved) ::setenv(name,saved->c_str(),1);else ::unsetenv(name);
            }
            for(const auto sig : {prefix_effective_execution_signature("changed-cli",false,false),
                    prefix_effective_execution_signature("effective-cli",true,false),
                    prefix_effective_execution_signature("effective-cli",false,true),
                    prefix_effective_execution_signature("effective-cli",false,false,
                        RotaryIdentity(RotaryDescriptor::yarn(2),original))}) {
                const auto changed=binding(sig);
                require(changed.first!=base.first && changed.second!=base.second,"resolved execution and rotary bind batch proof");
            }
        }
        in.effective_execution={}; bool refused=false;
        try {(void)prefix_state_cache_identity(in);} catch(const std::invalid_argument&) {refused=true;}
        require(refused,"incomplete pre-v2 prefix identity refused");
    }
    {
        const auto table=sha256_bytes(std::as_bytes(std::span("table",5)));
        const std::array<RotaryIdentity,3> rotary{RotaryIdentity{},
            RotaryIdentity(RotaryDescriptor::yarn(2),table),RotaryIdentity(RotaryDescriptor::yarn(4),table)};
        std::array<ModelContentIdentity,3> signatures;
        for(std::size_t i=0;i<rotary.size();++i)
            signatures[i]=prefix_effective_execution_signature("same-effective-cli",false,false,rotary[i]);
        require(signatures[0]!=signatures[1] && signatures[1]!=signatures[2],"resolved rotary mode and factors bind signature");
        const auto other_table=sha256_bytes(std::as_bytes(std::span("other",5)));
        require(signatures[1]!=prefix_effective_execution_signature("same-effective-cli",false,false,
            RotaryIdentity(RotaryDescriptor::yarn(2),other_table)),"derived table identity binds signature");
        for(const unsigned route:{0U,1U,2U}) for(std::size_t producer=0;producer<rotary.size();++producer) {
            const bool certified=route!=0;
            auto alloc=[](std::uint64_t n) {return PrefixCacheBuffer{
                std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};};
            auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{4096,{},0},alloc);
            SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
            SessionStateMemoryBinding memory;memory.layout_identity=1;
            std::array<std::unique_ptr<HipPrefixStateCacheSession>,3> adapters;
            for(std::size_t i=0;i<rotary.size();++i) {
                adapters[i]=std::make_unique<HipPrefixStateCacheSession>(store,signatures[i],2,2,ModelContract{},layout,memory);
                if(certified) {QwenTiledPlanConfig plan;plan.rows=2;plan.block={2,QwenPlanOutput::terminal};
                    if(route==1) adapters[i]->set_plan(plan,8,true);
                    else adapters[i]->set_serial_plan(plan,8,{{0,2,2,true,false,false,false,true,false}},
                        [](auto) {return true;},true);}
            }
            const std::vector<std::uint32_t> tokens(8,1);
            const auto ns=adapters[producer]->active_identity();
            auto seg=std::make_shared<PrefixCacheSegment>();seg->identity=ns;seg->parent=ns;
            seg->digest=prefix_cache_block_digests(ns,tokens,2,1)[0];seg->block_rows=2;seg->tokens={1,1};seg->payload=alloc(2);
            auto cp=std::make_shared<PrefixCacheCheckpoint>();cp->identity=ns;cp->digest=seg->digest;
            cp->block_rows=2;cp->position=2;cp->segments={seg};cp->fixed=alloc(256);
            if(certified) cp->producer_certificate=adapters[producer]->execution_certificate(2);
            require(store->insert(cp),"rotary checkpoint captured");
            require(store->find_longest(ns,tokens,2,2)!=nullptr,"same rotary checkpoint hits");
            for(std::size_t reader=0;reader<rotary.size();++reader) if(reader!=producer) {
                require(!store->find_longest(adapters[reader]->active_identity(),tokens,2,2),"cross-rotary checkpoint misses both directions");
                if(certified) require(adapters[reader]->execution_certificate(2)!=cp->producer_certificate,
                    "cross-rotary producer certificate differs");
                SerialSessionContext fresh;fresh.state_layout_identity=1;
                require(adapters[reader]->begin_request(fresh,tokens)==0 && fresh.next_position==0,
                    "cross-rotary restore misses before state writes");
            }
        }
    }
    const auto id = sha256_bytes(std::as_bytes(std::span("dma-test", 8)));
    for (const auto failure : {hipSuccess, hipErrorOutOfMemory, hipErrorUnknown}) {
        for (unsigned scenario = 0; scenario < 3; ++scenario) {
            queued = freed_pending = false; calls = 0;
            drain_error = failure;
            allocation_failure = scenario == 0;
            copy_error = scenario == 1 ? hipErrorUnknown : hipSuccess;
            const auto before = PrefixDmaQuarantine::count.load();
            const auto before_bytes = PrefixDmaQuarantine::bytes.load();
            auto store = std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{4096, {}, 0}, [](std::uint64_t n) {
                if (++calls == 2 && allocation_failure) throw PrefixCacheAllocationFailure();
                return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n ? n : 1]{}, [](std::byte* p) {
                    if (queued) freed_pending = true;
                    delete[] p;
                }), n};
            });
            SerialSessionStateLayout layout; layout.layout_identity = 1; layout.context_tokens = 2;
            SessionStateMemoryBinding memory; memory.layout_identity = 1;
            {
                HipPrefixStateCacheSession capture(store, id, 1, 1, ModelContract{}, layout, memory);
                capture.add_rows(1, 1, 0); capture.add_fixed_device(1, 1);
                SerialSessionContext session; session.next_position = session.committed_tokens = 1; session.state_layout_identity = 1;
                bool threw = false;
                try { capture.after_block(session, std::vector<std::uint32_t>{1, 2}); }
                catch (const std::exception&) { threw = true; }
                require(threw == (failure != hipSuccess || scenario == 1), "capture fault propagation");
            }
            require(!freed_pending, "unresolved DMA destination freed");
            require(PrefixDmaQuarantine::count.load() == before + (failure == hipSuccess ? 0U : 1U), "quarantine owner count");
            require(PrefixDmaQuarantine::bytes.load() == before_bytes + (failure == hipSuccess ? 0U : scenario == 2 ? 257U : 1U), "quarantine byte count");
            require(store->counters().inserted == (failure == hipSuccess && scenario == 2 ? 1U : 0U), "partial capture published");
            require(store->counters().capture_failures == (failure == hipSuccess && scenario == 0 ? 1U : 0U), "capture fail-soft classification");
            queued = false;
        }
    }
    // cx-revcache8: a legacy capture refused by the memory guard after its first copy was queued completes the
    // request without the checkpoint (named) once the drain is proven; a failed drain stays fatal and quarantines.
    for (const auto failure : {hipSuccess, hipErrorUnknown}) {
        queued = freed_pending = allocation_failure = false; calls = 0;
        drain_error = failure; copy_error = hipSuccess;
        const auto before = PrefixDmaQuarantine::count.load();
        PrefixStateCachePolicy legacy_policy{4096, {}, 0};
        legacy_policy.legacy = true;
        auto store = std::make_shared<PrefixStateCache>(legacy_policy, [](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n ? n : 1]{}, [](std::byte* p) {
                if (queued) freed_pending = true;
                delete[] p;
            }), n};
        });
        unsigned guarded = 0;
        store->set_allocation_guard([&](std::uint64_t) { return ++guarded < 2U; }); // rows pass, fixed state refused
        SerialSessionStateLayout layout; layout.layout_identity = 1; layout.context_tokens = 2;
        SessionStateMemoryBinding memory; memory.layout_identity = 1;
        HipPrefixStateCacheSession capture(store, id, 1, 1, ModelContract{}, layout, memory);
        capture.add_rows(1, 1, 0); capture.add_fixed_device(1, 1);
        SerialSessionContext session; session.next_position = session.committed_tokens = 1; session.state_layout_identity = 1;
        const auto copies_before = copies;
        bool threw = false;
        try { capture.after_block(session, std::vector<std::uint32_t>{1, 2}); }
        catch (const std::exception&) { threw = true; }
        require(copies > copies_before && guarded == 2U, "legacy headroom refusal arrives after a queued row copy");
        require(threw == (failure != hipSuccess), "legacy headroom refusal continues generation; a failed drain stays fatal");
        require(!freed_pending, "headroom refusal frees no unresolved DMA destination");
        require(PrefixDmaQuarantine::count.load() == before + (failure == hipSuccess ? 0U : 1U), "headroom quarantine count");
        require(store->counters().inserted == 0 && store->counters().capture_skips_headroom == 1, "headroom refusal publishes nothing");
        if (failure == hipSuccess) {
            require(capture.request().capture_refusal == "prefix-capture-headroom" && capture.request().refusal.empty(),
                "a legacy headroom refusal is a named capture refusal");
            // Nothing was stored: the next lookup is a plain miss without state writes, as with the cache off.
            SerialSessionContext fresh; fresh.state_layout_identity = 1;
            require(capture.begin_request(fresh, std::vector<std::uint32_t>{1, 2}) == 0 && fresh.next_position == 0,
                "nothing was stored by the refused capture");
        }
        queued = false; drain_error = hipSuccess;
    }
    {
        // A selected synchronous boundary whose state is not certifiable is named, not silently skipped.
        queued = freed_pending = allocation_failure = false; calls = 0;
        auto store = std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{4096, {}, 0}, [](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n ? n : 1]{}, std::default_delete<std::byte[]>()), n};
        });
        SerialSessionStateLayout layout; layout.layout_identity = 1; layout.context_tokens = 2;
        SessionStateMemoryBinding memory; memory.layout_identity = 1;
        HipPrefixStateCacheSession capture(store, id, 1, 1, ModelContract{}, layout, memory);
        capture.add_rows(1, 1, 0); capture.add_fixed_device(1, 1);
        SerialSessionContext session; session.next_position = session.committed_tokens = 1; session.state_layout_identity = 1;
        session.arithmetic_lineage.tainted = true;
        const auto copies_before = copies;
        capture.after_block(session, std::vector<std::uint32_t>{1, 2});
        require(copies == copies_before && store->counters().inserted == 0 &&
            capture.request().capture_refusal == "prefix-capture-boundary-uncertified",
            "an uncertified selected synchronous boundary is a named capture refusal");
        queued = false;
    }
    for (const auto failure : {hipErrorOutOfMemory, hipErrorUnknown}) {
        for (const bool fail_copy : {false, true}) {
            queued = freed_pending = allocation_failure = false; calls = 0;
            drain_error = copy_error = hipSuccess;
            const auto before = PrefixDmaQuarantine::count.load();
            const auto before_bytes = PrefixDmaQuarantine::bytes.load();
            {
                auto store = std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{4096, {}, 0}, [](std::uint64_t n) {
                    return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n ? n : 1]{}, [](std::byte* p) {
                        if (queued) freed_pending = true;
                        delete[] p;
                    }), n};
                });
                SerialSessionStateLayout layout; layout.layout_identity = 1; layout.context_tokens = 2;
                SessionStateMemoryBinding memory; memory.layout_identity = 1;
                HipPrefixStateCacheSession capture(store, id, 1, 1, ModelContract{}, layout, memory);
                capture.add_rows(1, 1, 0); capture.add_fixed_device(1, 1);
                SerialSessionContext session; session.next_position = session.committed_tokens = 1; session.state_layout_identity = 1;
                // A certified lineage to the boundary, so the restore passes its pre-copy geometry check and reaches the
                // DMA failure this case is about (without it the restore declines before any device write).
                session.arithmetic_lineage = prepare_prefill_chunk_lineage({}, 0, 1, 1, 2, 1);
                capture.after_block(session, std::vector<std::uint32_t>{1, 2});
                drain_error = failure; copy_error = fail_copy ? hipErrorUnknown : hipSuccess;
                SerialSessionContext fresh; fresh.state_layout_identity = 1;
                bool threw = false;
                try { (void)capture.begin_request(fresh, std::vector<std::uint32_t>{1, 2}); }
                catch (const std::exception&) { threw = true; }
                require(threw && fresh.health == SerialSessionHealth::poisoned, "restore failure poisons session");
            }
            require(!freed_pending && PrefixDmaQuarantine::count.load() == before + 1 &&
                PrefixDmaQuarantine::bytes.load() == before_bytes + 257, "restore source lease quarantine");
            queued = false;
        }
    }

    {
        queued=freed_pending=allocation_failure=false;drain_error=copy_error=hipSuccess;
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{4096,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession adapter(store,id,2,2,ModelContract{},layout,memory);
        adapter.add_rows(1,1,0);adapter.add_fixed_device(1,1);
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        adapter.set_plan(config,8,true);
        auto other_id=id; other_id.bytes[0]^=1;
        HipPrefixStateCacheSession other(store,other_id,2,2,ModelContract{},layout,memory);
        other.set_plan(config,8,true);
        require(other.active_identity()!=adapter.active_identity(),"execution signature binds certified RAM namespace");
        require(other.execution_certificate(2)!=adapter.execution_certificate(2),"execution signature binds producer certificate");
        const std::vector<std::uint32_t> tokens(8,1);
        const auto digests=prefix_cache_block_digests(adapter.active_identity(),tokens,2,1);
        auto seg=std::make_shared<PrefixCacheSegment>();
        seg->identity=adapter.active_identity();seg->parent=seg->identity;seg->digest=digests[0];
        seg->block_rows=2;seg->tokens={1,1};seg->payload=store->allocate(2);
        auto cp=std::make_shared<PrefixCacheCheckpoint>();cp->identity=seg->identity;cp->digest=seg->digest;
        cp->block_rows=2;cp->position=2;cp->segments={seg};cp->fixed=store->allocate(256);
        cp->producer_certificate=adapter.execution_certificate(2);
        cp->producer_certificate[0]^=1U;
        require(store->insert(cp),"plan refusal seed");
        SerialSessionContext fresh;fresh.state_layout_identity=1;
        require(adapter.begin_request(fresh,tokens)==0 && !queued && fresh.next_position==0,
            "plan preflight miss performs zero live writes");
        // Correct producer proof but corrupt/truncated metadata must also miss before writes.
        cp->producer_certificate[0]^=1U;
        require(adapter.begin_request(fresh,tokens)==0 && !queued && fresh.next_position==0,
            "metadata preflight miss performs zero live writes");
        const auto stats=store->counters();
        require(stats.plan_misses==2 && stats.host_hits==0 && stats.restored_tokens==0,"preflight misses accounting");
    }

    {
        queued=freed_pending=allocation_failure=false;drain_error=copy_error=hipSuccess;
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession adapter(store,id,2,2,ModelContract{},layout,memory);
        adapter.add_rows(1,1,0);adapter.add_rows(2,1,1);adapter.add_fixed_device(1,1);
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.generations_per_row[0]=3;config.valid_state=1;
        config.block.execution=1;config.block.kernel=2;
        adapter.set_plan(config,8,true);
        const std::vector<std::uint32_t> tokens(8,1);
        SerialSessionContext session;session.state_layout_identity=1;
        for(std::uint64_t p=2;p<=4;p+=2) {
            session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,p-2,p,1,2,1);
            session.next_position=session.committed_tokens=p;session.state.generations[0]=p*3U;
            session.state.valid=static_cast<PersistentState>(1);
            adapter.after_block(session,tokens);
        }
        const auto digests=prefix_cache_block_digests(adapter.active_identity(),tokens,2,2);
        require(store->find_segment(digests[0])->payload.bytes==3 && store->find_segment(digests[1])->payload.bytes==4,
            "shift-1 first/next segment geometry");
        // A valid warm checkpoint cannot authorize a policy/constraint verify request.
        adapter.set_policy_selection(true);
        SerialSessionContext refused;refused.state_layout_identity=1;queued=false;
        const auto checkpoints=store->counters().host_checkpoints;
        require(adapter.begin_request(refused,tokens)==0 && !queued && refused.next_position==0,
            "policy request refuses warm restore before device writes");
        require(adapter.request().refusal=="policy-selection-cache-unqualified","named policy cache refusal");
        adapter.after_block(session,tokens);
        require(!adapter.try_prepare_capture(session,tokens,nullptr,true) && !queued &&
            store->counters().host_checkpoints==checkpoints,"policy request refuses both capture paths");
        adapter.set_policy_selection(false);
        adapter.set_retention(false);
        SerialSessionContext fresh;fresh.state_layout_identity=1;
        require(adapter.begin_request(fresh,tokens)==4 && fresh.state.generations[0]==12,
            "certified no-store restore retains complete metadata");
        require(arithmetic_lineage_valid(fresh.arithmetic_lineage,4),"certified lineage restored");
        // Obtain the RAM lease and inject a generation-only corruption of the longest candidate.
        auto cp=store->find_longest(adapter.active_identity(),tokens,2,4);
        auto corrupt=std::const_pointer_cast<PrefixCacheCheckpoint>(cp);
        corrupt->metadata[9U*8U]^=std::byte{1};
        const auto before=store->counters();
        fresh={};fresh.state_layout_identity=1;queued=false;
        require(adapter.begin_request(fresh,tokens)==2,"generation mismatch falls back to shorter checkpoint");
        require(store->counters().plan_misses==before.plan_misses+1,"generation refusal counted");
        corrupt->metadata[9U*8U]^=std::byte{1};
        corrupt->segments[0].reset(); // Invalid section must be refused before token flattening.
        fresh={};fresh.state_layout_identity=1;queued=false;
        require(adapter.begin_request(fresh,tokens)==2,"malformed section safely falls back");
        // Different priming families cannot alias row segments even for identical tokens.
        config.priming=255;adapter.set_plan(config,8,true);
        const auto other=prefix_cache_block_digests(adapter.active_identity(),tokens,2,2);
        require(other[0]!=digests[0] && !store->find_segment(other[0]),"incompatible producer segment namespace");
        fresh={};fresh.state_layout_identity=1;queued=false;
        require(adapter.begin_request(fresh,tokens)==0 && !queued,"other family misses without writes");
    }

    {
        // Serial certificates use actual solo full-T units and a separate RAM namespace.
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{16384,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal,1,2};
        const std::vector<KnownPromptChunkUnit> trace{{0,2,2,true,false,false,false,true,false},
            {2,4,2,true,false,false,false,true,false},{4,6,2,true,false,false,false,true,false},
            {6,8,2,true,false,false,false,false,false}};
        const std::vector<std::uint32_t> tokens(8,1);
        HipPrefixStateCacheSession producer(store,id,2,2,ModelContract{},layout,memory);
        producer.add_rows(1,1,0);producer.add_fixed_device(1,1);
        producer.set_serial_plan(config,8,trace,[](auto) {return true;},true);
        SerialSessionContext session;session.state_layout_identity=1;
        (void)producer.begin_request(session,tokens);
        session.next_position=session.committed_tokens=2;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage({},0,2,1,2,1);
        producer.observe_serial_unit(trace[0]);producer.after_block(session,tokens);
        require(store->counters().inserted==1,"serial actual full-T producer captured");
        auto cp=store->find_longest(producer.active_identity(),tokens,2,2);
        require(cp && cp->producer_certificate==producer.execution_certificate(2),"serial producer certificate stored");
        const auto serial_namespace=producer.active_identity();
        const auto attempt=[&](auto cold,bool resumable,const char* reason) {
            HipPrefixStateCacheSession consumer(store,id,2,2,ModelContract{},layout,memory);
            consumer.add_rows(1,1,0);consumer.add_fixed_device(1,1);
            consumer.set_serial_plan(config,8,cold,[=](auto) {return resumable;},true);
            SerialSessionContext fresh;fresh.state_layout_identity=1;queued=false;
            const auto before_copies=copies;
            const auto p=consumer.begin_request(fresh,tokens);
            if(reason) {
                require(!p && !queued && copies==before_copies && fresh.next_position==0 && fresh.committed_tokens==0 &&
                    fresh.arithmetic_lineage.intervals.empty(),"serial preflight miss has zero state writes");
                require(consumer.request().refusal==reason && consumer.request().certificate_declines.at(reason)>0,
                    "serial preflight decline is counted and named");
            } else require(p==2 && copies>before_copies && fresh.next_position==2,"compatible serial producer restores");
        };
        attempt(trace,true,nullptr);
        auto different=trace;different[0].headless=false;
        attempt(different,true,"serial-producer-plan-mismatch");
        // A consumer cursor unable to preserve its whole-prompt suffix must decline before DMA.
        attempt(trace,false,"serial-cursor-continuation-unsupported");
        auto corrupt=std::const_pointer_cast<PrefixCacheCheckpoint>(cp);
        const auto certificate=corrupt->producer_certificate;
        corrupt->producer_certificate=qwen_full_t_certificate(config,8,2);
        attempt(trace,true,"serial-producer-plan-mismatch");
        corrupt->producer_certificate=certificate;
        corrupt->metadata[0]^=std::byte{1};
        attempt(trace,true,"serial-checkpoint-preflight");
        corrupt->metadata[0]^=std::byte{1};
        for(unsigned variant=0;variant<4;++variant) {
            auto unsupported=trace;
            if(variant==0) unsupported[0].merged=true;
            if(variant==1) unsupported[0].balanced=true;
            if(variant==2) unsupported[0].deferred=true;
            if(variant==3) unsupported[0].end=4; // boundary lies inside a physical merged unit
            producer.set_serial_plan(config,8,unsupported,[](auto) {return true;},true);
            producer.observe_serial_unit(unsupported[0]);queued=false;
            producer.after_block(session,tokens);
            require(!queued && producer.request().refusal=="serial-capture-unit-unsupported",
                "merged/balanced/deferred/interior capture declines without writes");
        }
        producer.set_plan(config,8,true);
        require(producer.active_identity()!=serial_namespace,"MTP namespace differs from serial");
        SerialSessionContext fresh;fresh.state_layout_identity=1;queued=false;
        require(producer.begin_request(fresh,tokens)==0 && !queued,"MTP cannot restore serial checkpoint");
        producer.set_plan(config,8,false); // batch/uncertified route remains disabled
        require(producer.begin_request(fresh,tokens)==0 && !queued,"batch cannot restore serial checkpoint");
        const auto changed_id=sha256_bytes(std::as_bytes(std::span("changed-effective-signature",27)));
        HipPrefixStateCacheSession changed(store,changed_id,2,2,ModelContract{},layout,memory);
        changed.set_serial_plan(config,8,trace,[](auto) {return true;},true);
        require(changed.active_identity()!=serial_namespace && changed.begin_request(fresh,tokens)==0 && !queued,
            "effective signature change misses serial namespace without writes");
        require(store->counters().certificate_declines[5]>0,"named declines exported by store counters");
    }

    async_snapshot_tests();
    named_capture_refusal_tests();
    publication_allocation_tests();
    sync_publication_allocation_tests();
    rtx_import_prefix_cache_tests();
    terminal_completion_allocation_tests();
    split_snapshot_tests();
    batch_snapshot_tests();
    cancelled_checkpoint_retry_tests();
    cohort_restore_tests();
    batch_contract_class_grid_tests();
    cohort_two_phase_tests();
    cohort_l1_grouped_tests();

}


void async_snapshot_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    const ModelContract production;
    const auto fixed_device=gdn_matrix_state_bytes_per_session(production)+gdn_conv_state_bytes_per_session(production)+
        ple_conv_state_bytes_per_session(production)+production.hidden_size*production.hc_count*2U;
    require(fixed_device==116400128U,"production BF16 device fixed geometry");
    require(fixed_device+29952U*2048U==177741824U && fixed_device+29952U*8192U-2304U==361764608U,
        "production selected capture staging bytes");
    set_prefix_batch_certification_enabled(true);
    snapshot_shim=true;queued=false;drain_error=copy_error=hipSuccess;allocation_failure=false;
    const auto producer=reinterpret_cast<hipStream_t>(2), predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder ordered{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("snapshot",8)));
    const std::vector<std::uint32_t> tokens(8,1);
    // Repeated destruction, failed validation, cancellation and either completion ordering.
    for(unsigned scenario=0;scenario<8;++scenario) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n]{},std::default_delete<std::byte[]>()),n};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        auto adapter=std::make_unique<HipPrefixStateCacheSession>(store,id,2,2,ModelContract{},layout,memory);
        std::array<std::byte,8> target{},mtp{}; std::byte fixed{31},held{41};
        target[0]=std::byte{11};target[1]=std::byte{12};mtp[0]=std::byte{21};
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&fixed),1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&held),1,"mtp.held");
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;config.priming=255;
        adapter->set_plan(config,8,true);
        adapter->attach_capture_pool(true);
        SerialSessionContext session;session.state_layout_identity=1;
        session.next_position=session.committed_tokens=2;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
        const auto before_waits=waits;
        adapter->set_retention(false);
        require(!adapter->try_prepare_capture(session,tokens,producer,true,ordered) && operations.empty(),"no-store skips before any submission");
        require(store->counters().snapshot_preparations==0,"no-store does not prepare a snapshot");
        adapter->set_retention(true);
        if(scenario==0) {
            const auto foreign=reinterpret_cast<hipStream_t>(4);
            for(const auto unsafe:{PrefixCaptureOrder{},PrefixCaptureOrder{foreign,predictor,predictor},
                PrefixCaptureOrder{producer,predictor,foreign}}) {
                const auto before=store->counters().capture_skips_cross_stream;
                require(!adapter->try_prepare_capture(session,tokens,producer,true,unsafe) && operations.empty(),
                    "unknown/foreign target or predictor refuses before snapshot submission");
                // Adversarial foreign-tail probe: run its write before pumping the old producer.
                operations[foreign].push_back([&] {fixed=std::byte{99};target.fill(std::byte{99});return true;});
                pump(foreign);pump(producer);PrefixAsyncCapture::reap();
                require(fixed==std::byte{99} && !PrefixAsyncCapture::slot && store->counters().inserted==0 &&
                    store->counters().capture_skips_cross_stream==before+1 && waits==before_waits,
                    "foreign-stream overwrite never publishes wrong bytes or adds a wait");
                operations.clear();fixed=std::byte{31};target[0]=std::byte{11};target[1]=std::byte{12};
            }
            // cx-revcache7: the refused selected checkpoint is named in the request's receipt, not only counted.
            require(adapter->request().capture_refusal=="prefix-capture-unfenced" && adapter->request().refusal.empty(),
                "an unfenced selected capture is a named capture refusal that leaves the lookup refusal alone");
            // A suffix owner is refused even if a caller supplies matching stream handles.
            auto suffix=config;suffix.tiled_start=false;
            adapter->set_plan(suffix,3,true);
            require(!adapter->try_prepare_capture(session,std::span(tokens).first(3),producer,true,ordered) && operations.empty(),
                "next serial/window suffix cannot authorize a snapshot");
            adapter->set_plan(config,8,true);
        }
        if(scenario==5) {
            // cx-revcache7: a poisoned capture pool refuses the selected checkpoint by name.
            const auto pool=std::static_pointer_cast<PrefixCaptureResources>(store->capture_resources);
            require(bool(pool),"capture pool attached");
            pool->poisoned=true;
            require(!adapter->try_prepare_capture(session,tokens,producer,true,ordered) &&
                adapter->request().capture_refusal=="prefix-capture-pool-poisoned","poisoned pool is a named capture refusal");
            pool->poisoned=false;
        }
        if(scenario==6) adapter->set_staging_cap(1);
        PrefixCacheBuffer exhausted;
        if(scenario==7) exhausted=store->allocate(store->counters().pool_bytes);
        const auto hot_calls=resource_calls;
        auto d=adapter->try_prepare_capture(session,tokens,producer,true,ordered);
        require(resource_calls==hot_calls,"capture performs no HIP resource allocation/free");
        require(store->counters().snapshot_preparations==1,"retained preparation counted even before failure or insertion");
        if(scenario==7) require(store->counters().capture_skipped_no_slot==1,"exhausted pool capture counted");
        if(scenario==6) require(adapter->request().capture_refusal=="prefix-capture-staging-cap","staging cap is a named capture refusal");
        if(scenario==7) require(adapter->request().capture_refusal=="prefix-capture-budget","exhausted pool is a named capture refusal");
        if(scenario>=6) {require(!d && store->counters().inserted==0,"pre-submit cap/allocation skip");continue;}
        require(bool(d),"snapshot prepared");
        require(!adapter->try_prepare_capture(session,tokens,producer,true,ordered),"global busy slot skips without wait");
        if(scenario!=0 && scenario!=5) require(adapter->request().capture_refusal=="prefix-capture-staging-busy",
            "a busy staging slot is a named capture refusal");
        PrefixAsyncCapture::reap();
        require(store->counters().inserted==0,"worker not yet submitted cannot publish");
        const auto held_free=store->counters().pool_free_bytes;
        require(held_free<store->counters().pool_bytes,"in-flight descriptor holds slab leases");
        // A next block cannot run ahead of reads already queued on its stream.
        bool next_block_ran=false;
        operations[producer].push_back([&] {fixed=std::byte{99};target.fill(std::byte{99});next_block_ran=true;return true;});
        require(!next_block_ran && fixed==std::byte{31},"same-stream next block cannot execute before snapshot pump");
        pump(producer);
        require(next_block_ran,"next same-stream block executed after snapshot");
        d->submit_predictor(predictor);
        operations[predictor].push_back([&] {mtp.fill(std::byte{99});held=std::byte{99};return true;});
        require(held==std::byte{41},"same-stream predictor writer cannot run before snapshot pump");
        pump(predictor);
        if(scenario%2==0) {
            pump(d->download);PrefixAsyncCapture::reap();
            require(store->counters().inserted==0,"D2H without commit cannot publish");
            require(store->counters().pool_free_bytes==held_free,"done alone cannot recycle payload leases");
        }
        d->commit(scenario<2); // failed validation/reset
        adapter.reset(); // descriptor survives prompt/registry destruction
        const auto retire_calls=resource_calls;
        PrefixAsyncCapture::reap();
        if(scenario%2) {
            require(store->counters().inserted==0,"commit without D2H cannot publish");
            require(store->counters().pool_free_bytes==held_free,"handoff alone cannot recycle pending DMA leases");
        }
        if(scenario==5) {PrefixAsyncCapture::shutdown();require(waits==before_waits+1U,"shutdown explicitly drains");}
        else {pump(d->download);PrefixAsyncCapture::reap();}
        require(!PrefixAsyncCapture::slot,"completed descriptor reaped");
        require(resource_calls==retire_calls,"retirement performs no HIP resource allocation/free");
        require(store->counters().staging_bytes==0 && store->counters().snapshot_preparations==1,"settled capture has no live staging and keeps preparation count");
        adapter=std::make_unique<HipPrefixStateCacheSession>(store,id,2,2,ModelContract{},layout,memory);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&fixed),1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&held),1,"mtp.held");
        adapter->set_plan(config,8,true); adapter->set_retention(false);
        require(!adapter->try_prepare_capture(session,tokens,producer,true,ordered) &&
            store->counters().snapshot_preparations==1 && store->counters().staging_bytes==0,
            "no-store after a retaining high-water mark starts no preparation");
        require(store->counters().inserted==(scenario<2?1U:0U),"only committed successful DMA published");
        require(waits==before_waits+(scenario==5?1U:0U),"snapshot request path added a wait");
        if(scenario<2) {
            const auto& c=*d->checkpoint;
            require(c.fixed.data.get()[0]==std::byte{31} && c.fixed.data.get()[256]==std::byte{41},"stable fixed and held snapshots");
            require(c.segments[0]->payload.data.get()[0]==std::byte{11} &&
                c.segments[0]->payload.data.get()[2]==std::byte{21},"stable target and predictor row snapshots");
        }
        d.reset();
        if(scenario>=2) require(store->counters().pool_free_bytes==store->counters().pool_bytes,
            "cancelled payloads recycle only after done and handoff and final lease release");
    }
    // Allocation counts match the original per-capture allocator. Both routes
    // exercise the same framing, DMA, cancellation and publication implementation.
    std::vector<std::byte> reference_bytes;
    for(bool automatic:{false,true}) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{UINT64_C(32)<<30,{},0},hip_pinned_prefix_capture_buffer);
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession adapter(store,id,2,2,ModelContract{},layout,memory);
        std::array<std::byte,8> target{},mtp{};
        std::array<std::byte,256> fixed{};fixed.fill(std::byte{31});
        target[0]=std::byte{11};target[1]=std::byte{12};mtp[0]=std::byte{21};
        adapter.add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        adapter.add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        adapter.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed.data()),fixed.size());
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;config.priming=255;
        adapter.set_plan(config,8,true);
        const auto startup_calls=resource_calls;
        adapter.attach_capture_pool();
        require(resource_calls==startup_calls && !store->capture_resources && !store->counters().pool_bytes &&
            store->counters().host_bytes==0,"explicit 32 GiB budget pins no startup payload");
        // Use a small pool for the automatic shim; explicit keeps its 32 GiB budget.
        if(automatic) {
            store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},hip_pinned_prefix_capture_buffer);
        }
        // A separate adapter is needed only to bind the smaller automatic budget.
        HipPrefixStateCacheSession capture(store,id,2,2,ModelContract{},layout,memory);
        capture.add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        capture.add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        capture.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed.data()),fixed.size());
        capture.set_plan(config,8,true);
        if(automatic) capture.attach_capture_pool(true);
        SerialSessionContext session;session.state_layout_identity=1;session.next_position=session.committed_tokens=2;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
        for(bool commit:{false,true}) {
            const auto before=resource_calls;
            auto d=capture.try_prepare_capture(session,tokens,producer,true,ordered);
            require(bool(d),"both allocation routes prepare capture");
            require(resource_calls-before==(automatic?0U:7U),"original capture: two pinned payloads, staging, stream, three events");
            d->submit_predictor(predictor);pump(producer);pump(predictor);pump(d->download);
            std::vector<std::byte> bytes=d->checkpoint->metadata;
            for(const auto& segment:d->checkpoint->segments)
                bytes.insert(bytes.end(),segment->payload.data.get(),segment->payload.data.get()+segment->payload.bytes);
            bytes.insert(bytes.end(),d->checkpoint->fixed.data.get(),d->checkpoint->fixed.data.get()+d->checkpoint->fixed.bytes);
            if(reference_bytes.empty()) reference_bytes=bytes;
            else require(bytes==reference_bytes,"automatic and original capture payload and metadata bytes identical");
            const auto retire_calls=resource_calls;
            d->commit(commit);
            // Publication itself may allocate. Cancellation and checked resource
            // retirement must release already granted leases under host pressure.
            if(automatic && !commit) prefix_test_fail_host_allocations=true;
            PrefixAsyncCapture::reap();
            prefix_test_fail_host_allocations=false;
            require(resource_calls-retire_calls==(automatic?0U:5U),"original retirement: three events, stream, staging");
            if(automatic) prefix_test_fail_host_allocations=true;
            d.reset();
            prefix_test_fail_host_allocations=false;
            require(resource_calls-retire_calls==(automatic?0U:(commit?5U:7U)),"cancelled original payloads freed after final lease");
        }
        require(store->counters().inserted==1,"both paths publish only committed capture");
    }
    // Attach failure leaves no reusable partial pool and can be retried at startup.
    for(bool fail_stream:{false,true}) {
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},hip_pinned_prefix_capture_buffer);
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession adapter(store,id,2,2,ModelContract{},layout,memory);
        const auto streams=live_streams;
        allocation_failure=!fail_stream;stream_failure=fail_stream;
        bool failed=false;
        try {(void)adapter.attach_capture_pool(true);} catch(const PrefixCacheFatalError&) {failed=true;}
        allocation_failure=stream_failure=false;
        require(failed && !store->capture_resources && live_streams==streams,"failed attach rolls back partial GPU resources");
        const auto before=resource_calls;
        adapter.attach_capture_pool();
        require(resource_calls==before && !store->capture_resources && !store->counters().pool_bytes,
            "explicit attachment creates no startup pool");
        adapter.attach_capture_pool(true);
        require(bool(store->capture_resources),"attach retry succeeds outside request path");
    }
    // Invoke real capture hooks between numerical units; compare every descriptor and priming flag.
    for(const auto t:{2048U,8192U}) for(const auto n:{1280U,6000U,8300U,10300U,10400U,8192U,32768U}) for(bool roomy:{false,true}) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1048576,{},0},[](std::uint64_t bytes) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[bytes]{},std::default_delete<std::byte[]>()),bytes};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=n;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession adapter(store,id,t,std::max(4096U,t),ModelContract{},layout,memory);
        std::vector<std::byte> rows(n);
        adapter.add_rows(reinterpret_cast<std::uintptr_t>(rows.data()),1,0);
        if(roomy) adapter.set_staging_cap(2U*t);
        QwenTiledPlanConfig config;config.rows=t;config.block={t,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;config.priming=255;config.schedule=12;
        config.ladder={1024,256,64,16};
        for(const auto r:config.ladder) config.tails.push_back({r,QwenPlanOutput::terminal});
        adapter.set_plan(config,n,true);
        adapter.attach_capture_pool(true);
        QwenPlanCursor off,on;std::uint64_t position=0;
        SerialSessionContext session;session.state_layout_identity=1;
        const std::vector<std::uint32_t> prompt(n,1);
        unsigned admitted=0;
        while(auto unit=qwen_prompt_next(config,on,position,n)) {
            const auto reference=qwen_prompt_next(config,off,position,n);
            require(reference && *unit==*reference,"capture hooks preserve complete unit sequence and priming flags");
            session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,position,unit->end,1,2,1);
            position=unit->end;session.next_position=session.committed_tokens=position;
            auto d=adapter.try_prepare_capture(session,prompt,producer,true,ordered,n-1U);
            if(d) {
                if(d->publish) ++admitted;
                d->submit_predictor(predictor);pump(producer);pump(predictor);pump(d->download);
                d->commit(true);PrefixAsyncCapture::reap();
            }
            if(position==n) break;
        }
        const auto expected=t==2048U?(n==32768U?8U:n==8192U?2U:n==8300U || n==6000U?1U:n>=10300U?2U:0U):
            (n==32768U?3U:n==10300U || n==10400U?1U:0U);
        if(admitted!=expected || store->counters().inserted!=expected) {
            const auto c=store->counters();
            std::cerr<<"capture count mismatch n="<<n<<" T="<<t<<" roomy="<<roomy<<" admitted="<<admitted
                <<" expected="<<expected<<" inserted="<<c.inserted<<" no_slot="<<c.capture_skipped_no_slot
                <<" cap_skips="<<c.staging_cap_skips<<" budget_skips="<<c.budget_skips<<'\n';
        }
        require(admitted==expected && store->counters().inserted==expected,"default and enlarged-cap capture opportunity counts");
        const auto cross=t==2048U?(n==8300U || n==10300U || n==10400U?1U:0U):(n==8300U?1U:0U);
        require(store->counters().capture_skips_cross_stream==cross,"planner refuses tail/window/serial transitions even with matching handles");
        if(!roomy) std::cout<<"capture opportunities n="<<n<<" T="<<t<<" selected="<<admitted
            <<" private="<<store->counters().row_prefetches<<" cross_stream_skips="<<cross<<'\n';
    }
    // Credit failure before submission is a skip. Stream errors after submission quarantine.
    for(unsigned scenario=0;scenario<4;++scenario) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{scenario==0?1U:8192U,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n]{},std::default_delete<std::byte[]>()),n};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession adapter(store,id,2,2,ModelContract{},layout,memory);
        std::array<std::byte,8> target{};
        adapter.add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;adapter.set_plan(config,8,true);
        adapter.attach_capture_pool(true);
        SerialSessionContext session;session.state_layout_identity=1;session.next_position=session.committed_tokens=2;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
        auto d=adapter.try_prepare_capture(session,tokens,producer,true,ordered);
        if(scenario==0) {require(!d,"no credit skip");continue;}
        const auto before=PrefixDmaQuarantine::count.load();
        bool fatal=false;
        try {
            if(scenario==1) {copy_error=hipErrorUnknown;d->submit_predictor(predictor);}
            else {
                d->submit_predictor(predictor);
                if(scenario==2) {drain_error=hipErrorUnknown;PrefixAsyncCapture::reap();}
                else {d->fatal();throw PrefixCaptureHipError(hipErrorUnknown,"incumbent drain failure");}
            }
        } catch(const PrefixCaptureHipError&) {fatal=true;}
        require(fatal && PrefixDmaQuarantine::count.load()==before+1,"fatal error quarantines all descriptor backing");
        require(store->counters().inserted==0,"failed copy/drain never publishes");
        PrefixAsyncCapture::slot.reset();operations.clear();drain_error=copy_error=hipSuccess;
    }
    snapshot_shim=false;
    set_prefix_batch_certification_enabled(false);
}

// Real adapter, real 4096-row cadence and a deferred HIP shim. Cancellation resets
// live storage after a completed checkpoint, including an in-unit partial write.
void cancelled_checkpoint_retry_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    snapshot_shim=true;drain_error=copy_error=hipSuccess;queued=false;
    const auto producer=reinterpret_cast<hipStream_t>(2),predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder order{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("cancel-retry",12)));
    constexpr std::uint64_t n=8000,t=1024,p=4096;
    std::vector<std::uint32_t> tokens(n);
    for(std::size_t i=0;i<tokens.size();++i) tokens[i]=static_cast<std::uint32_t>(i%251U);
    QwenTiledPlanConfig config;config.rows=t;config.schedule=12;
    config.block={t,QwenPlanOutput::terminal,1,2};
    config.tails={{256,QwenPlanOutput::terminal,3,4},{64,QwenPlanOutput::terminal,5,6},{16,QwenPlanOutput::terminal,7,8}};
    config.ladder={256,64,16};config.generations_per_row[0]=1;
    QwenBatchConfig batch;batch.groups=false;batch.cohort=false;batch.nest_rows=0;
    const auto counted=[](PrefixStateCache& store,std::string_view reason) {
        const auto stats=store.counters();
        for(std::size_t i=0;i<prefix_certificate_decline_names.size();++i)
            if(prefix_certificate_decline_names[i]==reason) return stats.certificate_declines[i];
        return std::uint64_t{0};
    };
    for(bool pooled:{false,true}) for(bool inside_unit:{false,true}) for(bool solo_suffix:{false,true}) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=n;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        std::vector<std::byte> rows(n),predictor_rows(n);std::byte held{41},fixed{31};
        auto route_batch=batch;route_batch.groups=!solo_suffix;
        const auto bind=[&](HipPrefixStateCacheSession& cache) {
            cache.add_rows(reinterpret_cast<std::uintptr_t>(rows.data()),1,0);
            cache.add_rows(reinterpret_cast<std::uintptr_t>(predictor_rows.data()),1,1);
            cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(&fixed),1);
            cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(&held),1,"mtp.held");
            cache.set_plan(config,n,true,2,route_batch);
        };
        auto capture=std::make_unique<HipPrefixStateCacheSession>(store,id,t,p,ModelContract{},layout,memory);
        bind(*capture);if(pooled) capture->attach_capture_pool(true);
        SerialSessionContext session;session.state_layout_identity=1;
        require(capture->begin_request(session,tokens)==0 && capture->request().refusal=="prefix-no-compatible-checkpoint",
            "cold request has a named miss");
        for(std::uint64_t end=t;end<=p;end+=t) {
            for(auto i=end-t;i<end;++i) {rows[i]=std::byte(tokens[i]);predictor_rows[i]=std::byte(tokens[i]^31U);}
            session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,end-t,end,1,2,1);
            session.next_position=session.committed_tokens=end;session.state.generations[0]=end;
            auto d=capture->try_prepare_capture(session,tokens,producer,true,order,n-1U);
            require(bool(d),"every pre-cancel full-T boundary prepares row prefetch or checkpoint");
            // A synthetic old preparation time demonstrates that even an
            // unselected row-prefetch descriptor contributes elapsed overlap.
            if(end==t) d->prepared-=std::chrono::seconds(2);
            pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);d->commit(true);
            PrefixAsyncCapture::reap();
        }
        require(store->counters().inserted==1 && capture->cached_boundary(tokens)==p,
            "4096 checkpoint is stored before cancellation, not merely a private row chain");
        require(capture->request().captured_checkpoints==1 && capture->request().capture_ms>=2000,
            "capture_ms includes unselected descriptor lifetime, not only checkpoint DMA time");
        const auto saved_rows=rows,saved_predictor=predictor_rows;
        const auto saved_session=session;
        // Cancel either during the next native unit or between units. A later
        // partial write and the slot reset must never mutate the stored snapshot.
        if(inside_unit) {rows[p]=std::byte{99};fixed=held=std::byte{99};}
        capture->before_target_reset();capture.reset();session={};
        std::fill(rows.begin(),rows.end(),std::byte{77});
        std::fill(predictor_rows.begin(),predictor_rows.end(),std::byte{77});fixed=held=std::byte{77};
        HipPrefixStateCacheSession retry(store,id,t,p,ModelContract{},layout,memory);bind(retry);
        std::uint64_t frontier=0;retry.bind_restore_runtime([&](std::uint64_t end){frontier=end-1U;});
        session.state_layout_identity=1;
        if(!solo_suffix) {
            const auto before=copies;
            require(retry.begin_request(session,tokens)==0 && retry.request().refusal=="batch-suffix-not-solo" &&
                counted(*store,"batch-suffix-not-solo")==1 && copies==before && !session.next_position && !frontier,
                "original grouped 8000-token retry finds its stored checkpoint and names the suffix refusal");
            continue;
        }
        require(retry.begin_request(session,tokens)==p && retry.request().restored_position==p && frontier==p-1U,
            "cancelled prefill retry restores 4096 and predictor frontier 4095");
        require(std::equal(rows.begin(),rows.begin()+p,saved_rows.begin()) &&
            std::equal(predictor_rows.begin(),predictor_rows.begin()+p-1U,saved_predictor.begin()) &&
            rows[p]==std::byte{77} && predictor_rows[p-1U]==std::byte{77} && fixed==std::byte{31} && held==std::byte{41} &&
            session.state.generations==saved_session.state.generations &&
            session.arithmetic_lineage.intervals==saved_session.arithmetic_lineage.intervals,
            "retry restores exact checkpoint bytes and metadata without writing beyond the frontier");
        const auto checkpoint=store->find_longest(retry.active_identity(),tokens,t,p);
        require(checkpoint && checkpoint->tokens()==std::vector<std::uint32_t>(tokens.begin(),tokens.begin()+p),
            "all 4096 stored token IDs equal the retry prefix");
        // Reproduce the reported configuration: its final 64-row tail can group.
        auto grouped=batch;grouped.groups=true;
        HipPrefixStateCacheSession refused(store,id,t,p,ModelContract{},layout,memory);bind(refused);
        refused.set_plan(config,n,true,2,batch,false);session={};session.state_layout_identity=1;
        require(refused.begin_request(session,tokens)==0 && refused.request().refusal=="prefix-restore-disabled" &&
            counted(*store,"prefix-restore-disabled")==1,"service-disabled restore names its refusal");
        // Keep the same stored namespace and change only suffix eligibility via
        // nesting_possible, which deliberately is not part of the namespace.
        refused.set_plan(config,n,true,2,batch,true,true);session={};session.state_layout_identity=1;
        const auto before=copies;
        require(refused.begin_request(session,tokens)==0 && refused.request().refusal=="batch-suffix-not-solo" &&
            counted(*store,"batch-suffix-not-solo")==1 && copies==before && !session.next_position,
            "stored but non-solo suffix is a named zero-write miss");
        require(!qwen_suffix_solo_class(config,n,p,grouped,false),"8000-token grouped suffix reproduces original refusal");
        const auto mutable_checkpoint=std::const_pointer_cast<PrefixCacheCheckpoint>(checkpoint);
        mutable_checkpoint->producer_certificate[4]^=1;
        refused.set_plan(config,n,true,2,batch);session={};session.state_layout_identity=1;
        require(refused.begin_request(session,tokens)==0 && refused.request().refusal=="prefix-producer-plan-mismatch" &&
            counted(*store,"prefix-producer-plan-mismatch")==1 && copies==before,
            "corrupt stored certificate is a named zero-write miss");
        mutable_checkpoint->producer_certificate[4]^=1;
        mutable_checkpoint->metadata.clear();session={};session.state_layout_identity=1;
        require(refused.begin_request(session,tokens)==0 && refused.request().refusal=="prefix-checkpoint-preflight" &&
            counted(*store,"prefix-checkpoint-preflight")==1 && copies==before,
            "corrupt stored metadata is a named zero-write miss");
    }
    operations.clear();snapshot_shim=false;
}

// Production cohort (strix::GroupedRestoreLedger bound per slot, as the batch runner binds it): one producer's
// checkpoint restored by several slots. Each slot keeps its own destination rows, fixed state and predictor
// frontier; a second session on a held slot id is refused with zero writes; a slot whose copy fails mid-restore
// rolls back and recomputes alone; cancelling a slot releases only its ticket. Plus the batch row-class plan rule.
void cohort_restore_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    snapshot_shim=true;drain_error=copy_error=hipSuccess;queued=false;copies_before_failure=UINT_MAX;
    const auto producer=reinterpret_cast<hipStream_t>(2),predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder order{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("cohort-restore",14)));
    constexpr std::uint64_t n=8000,t=1024,p=4096;
    std::vector<std::uint32_t> tokens(n);
    for(std::size_t i=0;i<tokens.size();++i) tokens[i]=static_cast<std::uint32_t>(i%251U);
    QwenTiledPlanConfig config;config.rows=t;config.schedule=12;
    config.block={t,QwenPlanOutput::terminal,1,2};
    config.tails={{256,QwenPlanOutput::terminal,3,4},{64,QwenPlanOutput::terminal,5,6},{16,QwenPlanOutput::terminal,7,8}};
    config.ladder={256,64,16};config.generations_per_row[0]=1;
    QwenBatchConfig batch;batch.groups=false;batch.cohort=false;batch.nest_rows=0;
    auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
    SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=n;
    SessionStateMemoryBinding memory;memory.layout_identity=1;
    struct Slot {
        std::vector<std::byte> rows,predictor;std::byte fixed{77},held{77};std::uint64_t frontier=0;
        std::unique_ptr<HipPrefixStateCacheSession> cache;SerialSessionContext session;
    };
    auto cohort=std::make_shared<GroupedRestoreLedger>();
    const auto make=[&](Slot& s,std::uint32_t slot,std::uint32_t unit=0) {
        s.rows.assign(n,std::byte{77});s.predictor.assign(n,std::byte{77});s.fixed=s.held=std::byte{77};s.frontier=0;
        s.cache=std::make_unique<HipPrefixStateCacheSession>(store,id,unit?unit:t,p,ModelContract{},layout,memory);
        s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.rows.data()),1,0);
        s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.predictor.data()),1,1);
        s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.fixed),1);
        s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.held),1,"mtp.held");
        s.cache->set_plan(config,n,true,2,batch);
        s.cache->bind_restore_runtime([&s](std::uint64_t end){s.frontier=end-1U;});
        s.cache->bind_restore_cohort(cohort,slot);
        s.session={};s.session.state_layout_identity=1;
    };
    // Producer: slot 0 captures the 4096 checkpoint (full-T boundaries, solo suffix).
    Slot slot0;make(slot0,0);
    require(slot0.cache->begin_request(slot0.session,tokens)==0,"producer cold request");
    for(std::uint64_t end=t;end<=p;end+=t) {
        for(auto i=end-t;i<end;++i) {slot0.rows[i]=std::byte(tokens[i]);slot0.predictor[i]=std::byte(tokens[i]^31U);}
        slot0.session.arithmetic_lineage=prepare_prefill_chunk_lineage(slot0.session.arithmetic_lineage,end-t,end,1,2,1);
        slot0.session.next_position=slot0.session.committed_tokens=end;slot0.session.state.generations[0]=end;
        slot0.fixed=std::byte{31};slot0.held=std::byte{41};
        auto d=slot0.cache->try_prepare_capture(slot0.session,tokens,producer,true,order,n-1U);
        require(bool(d),"producer boundary prepares");
        pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);d->commit(true);
        PrefixAsyncCapture::reap();
    }
    require(store->counters().inserted==1,"producer checkpoint stored");
    require(!slot0.cache->holds_restore_ticket() && cohort->held()==0,"a cold miss holds no cohort ticket");
    const auto restored_ok=[&](const Slot& s) {
        return std::equal(s.rows.begin(),s.rows.begin()+p,slot0.rows.begin()) && s.rows[p]==std::byte{77} &&
            std::equal(s.predictor.begin(),s.predictor.begin()+p-1U,slot0.predictor.begin()) &&
            s.fixed==std::byte{31} && s.held==std::byte{41} && s.frontier==p-1U && s.session.next_position==p;
    };
    // Two slots hit the same checkpoint and both hold admitted restores at once.
    Slot a,b;make(a,1);make(b,2);
    require(a.cache->begin_request(a.session,tokens)==p && b.cache->begin_request(b.session,tokens)==p,
        "cross-slot hit: two slots restore the producer's checkpoint");
    require(restored_ok(a) && restored_ok(b) && a.rows.data()!=b.rows.data(),"each slot's destination and frontier is its own");
    require(a.cache->holds_restore_ticket() && b.cache->holds_restore_ticket() && cohort->held()==2,
        "both admitted restores are held by the runner cohort");
    // A second session bound to held slot 1 is refused before any device write.
    Slot dup;make(dup,1);
    const auto before=copies;
    require(dup.cache->begin_request(dup.session,tokens)==0 && dup.cache->request().refusal=="batch-restore-slot-busy" &&
        copies==before && dup.rows[0]==std::byte{77} && !dup.frontier && !dup.session.next_position,
        "duplicate slot id: named zero-write miss");
    // Slot 3 fails after its first copy (partial write): it alone rolls back and recomputes.
    Slot c;make(c,3);
    bool reset=false;
    copies_before_failure=1;
    const auto r=c.cache->begin_request(c.session,tokens,nullptr,[&] {
        reset=true;std::fill(c.rows.begin(),c.rows.end(),std::byte{0});
    });
    copies_before_failure=UINT_MAX;
    require(r==0 && reset && c.cache->request().refusal=="prefix-restore-failed-recompute" && !c.frontier &&
        c.session.health==SerialSessionHealth::ready && !c.session.next_position,
        "the failing slot rolls back alone and recomputes with its receipt");
    require(restored_ok(a) && restored_ok(b),"the other slots' restored state is untouched by the failure");
    require(!c.cache->holds_restore_ticket() && cohort->held()==2U,"a rolled-back restore releases its cohort ticket");
    // Cancelling slot 1 (reset + drop) releases only its ticket; slot 2 keeps its restore.
    const auto held_before=cohort->held();
    a.cache->before_target_reset();a.cache.reset();
    require(cohort->held()==held_before-1U && b.cache->holds_restore_ticket() && restored_ok(b),
        "cancelling one slot releases only its own ticket");
    require(dup.cache->begin_request(dup.session,tokens)==p && restored_ok(dup),"slot 1 restores again after its release");
    // A finished slot keeps no lease and no ticket: with every snapshot evicted, the held restore segments are the
    // only resident payload, and they go when the slots end their requests (the real session lifecycle).
    (void)store->shrink_to_release(UINT64_MAX);
    const auto leased=store->stats().host_bytes;
    require(leased>0 && b.cache->holds_restore_ticket() && cohort->held()==2U,"finished slots' leases are resident until they end");
    b.cache->end_request();
    require(!b.cache->holds_restore_ticket() && cohort->held()==1U,"end of request releases the cohort ticket");
    dup.cache->end_request();
    slot0.cache->end_request(); // the producer finished too: its capture row chain is its own lease
    require(cohort->held()==0U && store->stats().host_bytes==0,"end of request releases the leases: resident bytes drop to zero");
    dup.cache->end_request();
    require(store->stats().host_bytes==0,"end_request is idempotent");
    // A capture still copying owns its checkpoint: ending the request neither blocks on it nor loses it.
    {
        auto live=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
        std::vector<std::byte> lrows(n,std::byte{5}),lpred(n,std::byte{6});
        std::byte lfixed{31};
        HipPrefixStateCacheSession z(live,id,t,p,ModelContract{},layout,memory);
        z.add_rows(reinterpret_cast<std::uintptr_t>(lrows.data()),1,0);
        z.add_rows(reinterpret_cast<std::uintptr_t>(lpred.data()),1,1);
        z.add_fixed_device(reinterpret_cast<std::uintptr_t>(&lfixed),1);
        z.set_plan(config,n,true,2,batch);
        SerialSessionContext zs{};zs.state_layout_identity=1;
        require(z.begin_request(zs,tokens)==0,"inflight producer cold request");
        for(std::uint64_t end=t;end<=p;end+=t) {
            zs.arithmetic_lineage=prepare_prefill_chunk_lineage(zs.arithmetic_lineage,end-t,end,1,2,1);
            zs.next_position=zs.committed_tokens=end;zs.state.generations[0]=end;
            auto d=z.try_prepare_capture(zs,tokens,producer,true,order,n-1U);
            if(!d) continue;
            pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);
            if(end==p) z.end_request(); // finish while the final copy is still in flight (earlier boundaries publish nothing)
            d->commit(true);
            PrefixAsyncCapture::reap();
        }
        require(live->counters().inserted>=1,"an in-flight capture completes and publishes after its slot ended");
    }
    // The batch row-class rule (sub-T 2K case): a short prompt's tail-owner class units are a proof only when the
    // scheduler cannot group them; the resumed suffix obeys the same kinds.
    constexpr std::uint64_t short_n=1000;
    // Schedule bit 4 merges the leading class tail units into a T-owner partial block (not a groupable kind).
    const auto merged_q=qwen_row_class_point(config,short_n);
    {auto grouping=batch;grouping.groups=true;
     require(merged_q && qwen_row_class_batch_producer(config,short_n,merged_q,grouping,false),
        "a merged T-owner partial block is not a groupable kind");}
    config.schedule=8; // ladder fail-closed only: the class units below the point are tail owners
    const auto q=qwen_row_class_point(config,short_n);
    require(q && q<short_n && q%qwen_row_class_grid==0,"a sub-T prompt has a class point");
    require(qwen_row_class_batch_producer(config,short_n,q,batch,false),"ungroupable tail units prove a batch class point");
    auto grouping=batch;grouping.groups=true;
    require(!qwen_row_class_batch_producer(config,short_n,q,grouping,false),"groupable tail units never prove it");
    require(!qwen_row_class_batch_producer(config,short_n,q,batch,true),"nesting refuses the producer");
    require(!qwen_row_class_batch_producer(config,short_n,q+64U,batch,false),"off-class boundary refused");
    require(qwen_row_class_batch_suffix(config,short_n,q,batch,false) && !qwen_row_class_batch_suffix(config,short_n,q,grouping,false),
        "consumer suffix kinds follow the same rule");
    HipPrefixStateCacheSession plan_probe(store,id,t,p,ModelContract{},layout,memory);
    plan_probe.add_rows(reinterpret_cast<std::uintptr_t>(slot0.rows.data()),1,0);
    plan_probe.set_plan(config,short_n,true,2,batch);
    require(plan_probe.row_class_point()==q,"batch route arms the class point when the producer rule holds");
    plan_probe.set_plan(config,short_n,true,2,grouping);
    require(plan_probe.row_class_point()==0,"batch route with grouping arms no class point");
    auto small=batch;small.small=true;plan_probe.set_plan(config,short_n,true,2,small);
    require(plan_probe.row_class_point()==0,"small-unit batch shape arms no class point");
    // The lease checks above disabled captures on the shared store (shrink_to_release(UINT64_MAX)); the sub-T
    // producer/consumer pair gets a fresh store of the same policy (make() reads `store` by reference).
    store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
    Slot short_producer, short_consumer;
    make(short_producer,4,qwen_row_class_grid);
    make(short_consumer,5,qwen_row_class_grid);
    short_producer.cache->set_plan(config,short_n,true,2,batch);
    short_consumer.cache->set_plan(config,short_n+1U,true,2,batch);
    const auto short_prompt=std::span<const std::uint32_t>(tokens).first(short_n);
    require(short_producer.cache->begin_request(short_producer.session,short_prompt)==0,"sub-T producer runs cold");
    for (std::size_t i=0;i<q;++i) {
        short_producer.rows[i]=std::byte(tokens[i]);
        short_producer.predictor[i]=std::byte(tokens[i]^31U);
    }
    auto& short_session=short_producer.session;
    for (std::uint64_t begin=0;begin<q;begin+=256U)
        short_session.arithmetic_lineage=prepare_prefill_chunk_lineage(
            short_session.arithmetic_lineage,begin,begin+256U,3,4,3);
    short_session.next_position=short_session.committed_tokens=q;
    short_session.state.generations[0]=q;
    short_producer.fixed=std::byte{31};short_producer.held=std::byte{41};
    require(std::string_view(short_producer.cache->capture_row_class(short_session,short_prompt))=="captured" &&
        short_producer.cache->request().captured_checkpoints==1,"sub-T row-class checkpoint is actually published");
    const auto next_prompt=std::span<const std::uint32_t>(tokens).first(short_n+1U);
    require(short_consumer.cache->begin_request(short_consumer.session,next_prompt)==q && short_consumer.frontier==q-1U &&
        std::equal(short_producer.rows.begin(),short_producer.rows.begin()+q,short_consumer.rows.begin()) &&
        std::equal(short_producer.predictor.begin(),short_producer.predictor.begin()+q-1U,short_consumer.predictor.begin()) &&
        short_consumer.rows[q]==std::byte{77} && short_consumer.predictor[q-1U]==std::byte{77} &&
        short_consumer.fixed==std::byte{31} && short_consumer.held==std::byte{41},
        "sub-T continuation restores target, held and predictor bytes without writing beyond the frontier");
    operations.clear();snapshot_shim=false;
}

// Batch contract mode without an explicit grid binds the 128-row class grid (contract_class_grid_rows): at T=2048 a
// sub-T class point is CAPTURED and RESTORED (not only computed). The T unit (2048) refuses the same point by unit.
void batch_contract_class_grid_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    snapshot_shim=true;drain_error=copy_error=hipSuccess;queued=false;copies_before_failure=UINT_MAX;
    constexpr std::uint64_t t=2048;
    struct Case {std::uint64_t n,point;const char* name;};
    // P=128, P=1920 and a non-multiple prompt (restore at floor(n/128)*128 = 896, the rest recomputes).
    for(const Case c:{Case{200,128,"P=128"},Case{1950,1920,"P=1920"},Case{1000,896,"non-multiple n=1000"}}) {
        for(const std::uint32_t rows:{128U,2048U}) {
            const bool grid=rows==128U;
            const auto id=sha256_bytes(std::as_bytes(std::span("batch-contract-grid",19)));
            std::vector<std::uint32_t> tokens(c.n);
            for(std::size_t i=0;i<tokens.size();++i) tokens[i]=static_cast<std::uint32_t>(i%251U);
            QwenTiledPlanConfig config;config.rows=t;config.schedule=8;
            config.block={t,QwenPlanOutput::terminal,1,2};
            config.tails={{128,QwenPlanOutput::terminal,3,4},{64,QwenPlanOutput::terminal,5,6},{16,QwenPlanOutput::terminal,7,8}};
            config.ladder={128,64,16};config.generations_per_row[0]=1;
            QwenBatchConfig batch;batch.groups=false;batch.cohort=false;batch.nest_rows=0;
            const auto point=qwen_row_class_point(config,c.n);
            require(point==c.point,c.name);
            auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
            SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=c.n;
            SessionStateMemoryBinding memory;memory.layout_identity=1;
            struct Slot {
                std::vector<std::byte> rows,predictor;std::byte fixed{77},held{77};std::uint64_t frontier=0;
                std::unique_ptr<HipPrefixStateCacheSession> cache;SerialSessionContext session;
            };
            auto cohort=std::make_shared<GroupedRestoreLedger>();
            const auto make=[&](Slot& s,std::uint32_t slot) {
                s.rows.assign(c.n,std::byte{77});s.predictor.assign(c.n,std::byte{77});s.fixed=s.held=std::byte{77};s.frontier=0;
                s.cache=std::make_unique<HipPrefixStateCacheSession>(store,id,rows,t,ModelContract{},layout,memory);
                s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.rows.data()),1,0);
                s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.predictor.data()),1,1);
                s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.fixed),1);
                s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.held),1,"mtp.held");
                s.cache->set_plan(config,c.n,true,2,batch);
                s.cache->bind_restore_runtime([&s](std::uint64_t end){s.frontier=end-1U;});
                s.cache->bind_restore_cohort(cohort,slot);
                s.session={};s.session.state_layout_identity=1;
            };
            Slot producer;make(producer,0);
            require(producer.cache->begin_request(producer.session,tokens)==0,"contract producer cold request");
            require(producer.cache->row_class_point()==c.point,"batch route arms the class point");
            // The prompt's class units below the point ran solo; adopt them, then capture at the point.
            for(std::uint64_t end=128;end<=c.point;end+=128) {
                for(auto i=end-128;i<end;++i) {producer.rows[i]=std::byte(tokens[i]);producer.predictor[i]=std::byte(tokens[i]^31U);}
                producer.session.arithmetic_lineage=prepare_prefill_chunk_lineage(producer.session.arithmetic_lineage,end-128,end,3,4,3);
            }
            producer.session.next_position=producer.session.committed_tokens=c.point;
            producer.session.state.generations[0]=c.point;
            producer.fixed=std::byte{31};producer.held=std::byte{41};
            const std::string captured=producer.cache->capture_row_class(producer.session,tokens,true);
            if(grid) {
                require(captured=="captured",c.name);
                PrefixAsyncCapture::reap();
                require(store->counters().inserted==1,"the sub-T class point is stored");
                Slot consumer;make(consumer,1);
                require(consumer.cache->begin_request(consumer.session,tokens)==c.point,"the sub-T class point is restored");
                require(std::equal(consumer.rows.begin(),consumer.rows.begin()+static_cast<std::ptrdiff_t>(c.point),producer.rows.begin()) &&
                    consumer.rows[c.point]==std::byte{77} && consumer.fixed==std::byte{31} && consumer.held==std::byte{41} &&
                    consumer.frontier==c.point-1U && consumer.session.next_position==c.point,
                    "restored rows [0,P) and state are the producer's; the rest recomputes");
            } else {
                // The T unit cannot hold the sub-T point: named refusal, nothing stored, recompute.
                require(captured=="cache-unit" && store->counters().inserted==0,"unit T refuses the sub-T point by unit");
            }
        }
    }
    operations.clear();snapshot_shim=false;
}

// Two-phase cohort admission (HipPrefixStateCacheSession::begin_cohort over strix::execute_two_phase_restore): the
// REAL begin/commit/rollback lifecycle with the sequential DMA shim. One producer, several consumers.
void cohort_two_phase_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    {   // Backend-neutral driver: one fence, own rollback after it, fence failure is indeterminate.
        std::vector<std::string> log;
        const auto run=[&](bool fence_ok,std::size_t bad_issue,std::size_t bad_commit,std::size_t cancel_before,std::size_t cancel_after) {
            log.clear();bool fenced=false;
            return execute_two_phase_restore(4,
                [&](std::size_t i){log.push_back("i"+std::to_string(i));return i!=bad_issue;},
                [&](std::size_t i){return i==cancel_before || (fenced && i==cancel_after);},
                [&]{log.push_back("F");fenced=true;return fence_ok;},
                [&](std::size_t i){log.push_back("c"+std::to_string(i));return i!=bad_commit;},
                [&](std::size_t i,RestoreOutcome){log.push_back("r"+std::to_string(i));});
        };
        auto r=run(true,9,9,9,9);
        require(r.fences==1 && !r.indeterminate && log.size()==9 && log[4]=="F" &&
            std::all_of(r.outcome.begin(),r.outcome.end(),[](auto o){return o==RestoreOutcome::restored;}),"driver: 4 members, one fence");
        r=run(true,1,2,0,3);
        require(r.fences==1 && r.outcome[0]==RestoreOutcome::cancelled_before_issue && r.outcome[1]==RestoreOutcome::issue_failed &&
            r.outcome[2]==RestoreOutcome::commit_failed && r.outcome[3]==RestoreOutcome::cancelled_after_issue,"driver: per-member outcomes");
        require(std::find(log.begin(),log.end(),"i0")==log.end() && std::find(log.begin(),log.end(),"c1")==log.end() &&
            std::find(log.begin(),log.end(),"F")<std::find(log.begin(),log.end(),"r1") &&
            std::find(log.begin(),log.end(),"r0")==log.end() && std::find(log.begin(),log.end(),"r3")!=log.end(),
            "driver: cancelled-before-issue never issues; rollbacks follow the fence and only for written members");
        r=run(false,9,9,9,9);
        require(r.indeterminate && r.fences==1 && r.outcome[2]==RestoreOutcome::fence_failed &&
            std::none_of(log.begin(),log.end(),[](const auto& e){return e[0]=='c' || e[0]=='r';}),"driver: fence failure commits and rolls back nothing");
        require(execute_two_phase_restore(0,[](std::size_t){return true;},[](std::size_t){return false;},[]{return true;},
            [](std::size_t){return true;},[](std::size_t,RestoreOutcome){}).fences==0,"driver: empty cohort takes no fence");
        // Every exit passes the fence (cx-revcache4 H3): a throw in member k>0 with earlier copies in flight.
        const auto throwing=[&](bool fence_ok,std::size_t throw_issue,std::size_t throw_commit) {
            log.clear();
            return execute_two_phase_restore(4,
                [&](std::size_t i){log.push_back("i"+std::to_string(i));if(i==throw_issue) throw std::runtime_error("fatal issue");return true;},
                [](std::size_t){return false;},
                [&]{log.push_back("F");return fence_ok;},
                [&](std::size_t i){log.push_back("c"+std::to_string(i));if(i==throw_commit) throw std::runtime_error("fatal commit");return true;},
                [&](std::size_t i,RestoreOutcome){log.push_back("r"+std::to_string(i));});
        };
        r=throwing(true,1,9);
        require(r.fatal && r.fences==1 && !r.indeterminate && log==std::vector<std::string>{"i0","i1","F","r0","r1"} &&
            r.outcome[0]==RestoreOutcome::cancelled_after_issue && r.outcome[1]==RestoreOutcome::issue_failed &&
            r.outcome[2]==RestoreOutcome::cancelled_before_issue && r.outcome[3]==RestoreOutcome::cancelled_before_issue,
            "driver: an issue fatal in member 1 stops issuing, fences member 0's copies, rolls both back, returns the fatal");
        r=throwing(false,1,9);
        require(r.fatal && r.fences==1 && r.indeterminate && log==std::vector<std::string>{"i0","i1","F"} &&
            r.outcome[0]==RestoreOutcome::fence_failed && r.outcome[1]==RestoreOutcome::fence_failed &&
            r.outcome[2]==RestoreOutcome::cancelled_before_issue,"driver: issue fatal + failed fence is indeterminate, nothing rolled back");
        r=throwing(true,9,2);
        require(r.fatal && r.fences==1 && log==std::vector<std::string>{"i0","i1","i2","i3","F","c0","c1","c2","r2","r3"} &&
            r.outcome[0]==RestoreOutcome::restored && r.outcome[1]==RestoreOutcome::restored &&
            r.outcome[2]==RestoreOutcome::commit_failed && r.outcome[3]==RestoreOutcome::cancelled_after_issue,
            "driver: a commit fatal keeps committed members, rolls the thrower and the rest back after the fence");
        // cx-revcache5 HIGH 3: the commit handler allocates nothing, so a commit that fails for lack of memory (and
        // leaves the heap exhausted) still rolls back itself and every later member after the fence.
        std::array<std::size_t,4> rolled{};std::size_t rolled_n=0;
        r=execute_two_phase_restore(4,[](std::size_t){return true;},[](std::size_t){return false;},[]{return true;},
            [](std::size_t i){if(i==1) {prefix_test_fail_host_allocations=true;throw std::bad_alloc();}return true;},
            [&](std::size_t i,RestoreOutcome){rolled[rolled_n++]=i;});
        prefix_test_fail_host_allocations=false;
        require(r.fatal && r.fences==1 && rolled_n==3 && rolled[0]==1 && rolled[1]==2 && rolled[2]==3 &&
            r.outcome[0]==RestoreOutcome::restored && r.outcome[1]==RestoreOutcome::commit_failed &&
            r.outcome[2]==RestoreOutcome::cancelled_after_issue && r.outcome[3]==RestoreOutcome::cancelled_after_issue,
            "driver: an out-of-memory commit keeps member 0 and rolls back 1..3 with no allocation in the handler");
        // cx-revcache6 HIGH 2: an indeterminate fence poisoned members 0, 2 and 3; their retirement runs with the heap
        // exhausted. Every poisoned slot is fenced (retired, drained) before any report; the report formats the error
        // (a real std::string allocation, which fails), each failure is isolated, and the first one reaches the caller.
        struct RetireSlot {bool poisoned=false,retired=false,due=false,drained=false;std::size_t fenced_before_report=0;bool reported=false;};
        std::array<RetireSlot,4> retire_slots{};
        retire_slots[0].poisoned=retire_slots[2].poisoned=retire_slots[3].poisoned=true;
        std::size_t fenced_slots=0,retire_reports=0;bool retire_oom=false;
        prefix_test_fail_host_allocations=true;
        try {
            strix::serve::retire_failed_slots(retire_slots,[](const RetireSlot& s) noexcept {return s.poisoned && !s.retired;},
                [&fenced_slots](RetireSlot& s) noexcept {s.retired=s.due=s.drained=true;++fenced_slots;},
                [&](RetireSlot& s) {
                    if(!s.due) return;
                    s.due=false;s.fenced_before_report=fenced_slots;++retire_reports;
                    const std::string message=std::string("prefix restore: fence indeterminate on member ")+std::to_string(retire_reports);
                    s.reported=!message.empty();
                });
        } catch(const std::bad_alloc&) {retire_oom=true;}
        prefix_test_fail_host_allocations=false;
        require(retire_oom && fenced_slots==3 && retire_reports==3 && !retire_slots[1].retired,"retire: the report allocation fails, only poisoned slots are fenced");
        for(const auto& s:retire_slots) if(s.poisoned)
            require(s.retired && s.drained && !s.due && !s.reported && s.fenced_before_report==3,
                "retire: every poisoned slot is retired and drained before the first report, each report is attempted");
        // cx-revcache7 HIGH: a one-shot allocation failure while the first retired request's failure is described must
        // not reach the API as a success. The runner marks the result failed (allocation-free) before describing it,
        // ends every request once, and the private HTTP batch adapter (serve::completion_error) hands the API a
        // nonempty error with status 500 and finish execution_failure for every retired request.
        struct FailedResult {std::string finish="length",error;bool execution_failed=false;};
        struct FailedLane {bool poisoned=false,retired=false,due=false,finish_bound=true;FailedResult result;};
        struct Completion {std::string finish,error;int status=0;};
        std::array<FailedLane,3> lanes{};
        lanes[0].poisoned=lanes[1].poisoned=true;
        std::vector<Completion> completions;completions.reserve(4);
        std::size_t reports=0;bool report_oom=false;
        const auto http_batch_adapter=[&completions](const FailedResult& result) {
            strix::serve::GenerationStats stats;
            stats.finish=result.finish;
            if(result.finish=="execution_failure") stats.error_status=500;
            auto error=strix::serve::completion_error(stats,result.execution_failed,result.error);
            completions.push_back({stats.finish,std::move(error),stats.error_status});
        };
        try {
            strix::serve::retire_failed_slots(lanes,[](const FailedLane& l) noexcept {return l.poisoned && !l.retired;},
                [](FailedLane& l) noexcept {l.retired=l.due=true;},
                [&](FailedLane& l) {
                    if(!l.due) return;
                    l.due=false;
                    const bool first=reports++==0;
                    strix::serve::end_failed_request([&l]() noexcept {l.result.execution_failed=true;},
                        [&] {
                            if(first) prefix_test_fail_after=0; // the next allocation fails, later ones succeed
                            l.result.finish="execution_failure";
                            l.result.error=std::string("prefix restore: fence indeterminate on lane ")+std::to_string(reports);
                        },
                        [&] {if(l.finish_bound) {l.finish_bound=false;http_batch_adapter(l.result);}});
                });
        } catch(const std::bad_alloc&) {report_oom=true;}
        prefix_test_fail_after=-1;
        require(report_oom && reports==2 && completions.size()==2 && lanes[0].retired && lanes[1].retired && !lanes[2].retired &&
            !lanes[0].finish_bound && !lanes[1].finish_bound && lanes[2].finish_bound,
            "retire: a one-shot report allocation failure ends each retired request once and still reaches the caller");
        for(const auto& c:completions)
            require(!c.error.empty() && c.status==500 && c.finish=="execution_failure",
                "retire: every retired request completes as a failure (nonempty error, HTTP 500), never as a success");
        require(completions[0].error==strix::serve::unreported_execution_failure &&
            completions[1].error=="prefix restore: fence indeterminate on lane 2",
            "retire: the undescribed failure carries the fixed error, the described one its own message");
    }
    snapshot_shim=true;drain_error=copy_error=hipSuccess;queued=false;copies_before_failure=UINT_MAX;
    const auto producer=reinterpret_cast<hipStream_t>(2),predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder order{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("cohort-two-phase",16)));
    constexpr std::uint64_t n=8000,t=1024,p=4096;
    std::vector<std::uint32_t> tokens(n);
    for(std::size_t i=0;i<tokens.size();++i) tokens[i]=static_cast<std::uint32_t>(i%251U);
    QwenTiledPlanConfig config;config.rows=t;config.schedule=12;
    config.block={t,QwenPlanOutput::terminal,1,2};
    config.tails={{256,QwenPlanOutput::terminal,3,4},{64,QwenPlanOutput::terminal,5,6},{16,QwenPlanOutput::terminal,7,8}};
    config.ladder={256,64,16};config.generations_per_row[0]=1;
    QwenBatchConfig batch;batch.groups=false;batch.cohort=false;batch.nest_rows=0;
    auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
    SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=n;
    SessionStateMemoryBinding memory;memory.layout_identity=1;
    struct Slot {
        std::vector<std::byte> rows,predictor;std::byte fixed{77},held{77};std::uint64_t frontier=0;
        std::unique_ptr<HipPrefixStateCacheSession> cache;SerialSessionContext session;bool reset=false;
    };
    auto cohort=std::make_shared<GroupedRestoreLedger>();
    const auto make=[&](Slot& s,std::uint32_t slot,const QwenBatchConfig& cfg,bool nests=false) {
        s.rows.assign(n,std::byte{77});s.predictor.assign(n,std::byte{77});s.fixed=s.held=std::byte{77};s.frontier=0;s.reset=false;
        s.cache=std::make_unique<HipPrefixStateCacheSession>(store,id,t,p,ModelContract{},layout,memory);
        s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.rows.data()),1,0);
        s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.predictor.data()),1,1);
        s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.fixed),1);
        s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.held),1,"mtp.held");
        s.cache->set_plan(config,n,true,2,cfg,true,nests);
        s.cache->bind_restore_runtime([&s](std::uint64_t end){s.frontier=end-1U;});
        s.cache->bind_restore_cohort(cohort,slot);
        s.session={};s.session.state_layout_identity=1;
    };
    Slot slot0;make(slot0,0,batch);
    require(slot0.cache->begin_request(slot0.session,tokens)==0,"two-phase producer cold request");
    for(std::uint64_t end=t;end<=p;end+=t) {
        for(auto i=end-t;i<end;++i) {slot0.rows[i]=std::byte(tokens[i]);slot0.predictor[i]=std::byte(tokens[i]^31U);}
        slot0.session.arithmetic_lineage=prepare_prefill_chunk_lineage(slot0.session.arithmetic_lineage,end-t,end,1,2,1);
        slot0.session.next_position=slot0.session.committed_tokens=end;slot0.session.state.generations[0]=end;
        slot0.fixed=std::byte{31};slot0.held=std::byte{41};
        auto d=slot0.cache->try_prepare_capture(slot0.session,tokens,producer,true,order,n-1U);
        require(bool(d),"two-phase producer boundary prepares");
        pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);d->commit(true);
        PrefixAsyncCapture::reap();
    }
    require(store->counters().inserted==1,"two-phase producer checkpoint stored");
    const auto restored_ok=[&](const Slot& s) {
        return std::equal(s.rows.begin(),s.rows.begin()+p,slot0.rows.begin()) && s.rows[p]==std::byte{77} &&
            std::equal(s.predictor.begin(),s.predictor.begin()+p-1U,slot0.predictor.begin()) &&
            s.fixed==std::byte{31} && s.held==std::byte{41} && s.frontier==p-1U && s.session.next_position==p;
    };
    const auto cold_clean=[&](const Slot& s) {
        return s.rows[0]==std::byte{77} && s.rows[p-1U]==std::byte{77} && s.fixed==std::byte{77} && !s.frontier && !s.session.next_position &&
            s.session.health==SerialSessionHealth::ready;
    };
    const auto member=[&](Slot& s) {
        HipPrefixStateCacheSession::CohortMember m;
        m.cache=s.cache.get();m.session=&s.session;m.prompt=tokens;
        m.reset_target=[&s]{s.reset=true;std::fill(s.rows.begin(),s.rows.end(),std::byte{77});s.fixed=s.held=std::byte{77};};
        return m;
    };
    unsigned per_member=0;
    {   // N=4 slots, one producer: ONE fence, each slot its own bytes and frontier.
        cohort=std::make_shared<GroupedRestoreLedger>();
        std::array<Slot,4> s;std::vector<HipPrefixStateCacheSession::CohortMember> m;
        for(std::uint32_t k=0;k<4;++k) {make(s[k],k+1U,batch);m.push_back(member(s[k]));}
        const auto waits0=waits,copies0=copies;
        HipPrefixStateCacheSession::begin_cohort(m);
        require(waits-waits0==1,"cohort of four restores under exactly one fence");
        per_member=(copies-copies0)/4U;
        require(per_member>0 && (copies-copies0)%4U==0,"every member issued its own copies");
        for(std::size_t k=0;k<4;++k)
            require(m[k].restored==p && m[k].outcome==RestoreOutcome::restored && restored_ok(s[k]) && s[k].cache->holds_restore_ticket(),
                "each cohort slot restores its own bytes and frontier");
        require(cohort->held()==4,"four tickets held");
    }
    require(cohort->held()==0,"tickets released with their sessions");
    {   // Mixed: a grouped-suffix slot is refused (named receipt, cold, zero writes); the eligible slots restore.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,g,b;make(a,1,batch);make(g,2,batch,true);make(b,3,batch);
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(g),member(b)};
        const auto waits0=waits;
        HipPrefixStateCacheSession::begin_cohort(m);
        require(waits-waits0==1 && m[0].restored==p && m[2].restored==p && restored_ok(a) && restored_ok(b),"mixed cohort: eligible slots restore, one fence");
        require(m[1].restored==0 && g.cache->request().refusal=="batch-suffix-not-solo" && cold_clean(g) && !g.cache->holds_restore_ticket(),
            "mixed cohort: nested-suffix slot recomputes with its named receipt and wrote nothing");
        require(cohort->held()==2,"mixed cohort: only the admitted slots hold tickets");
    }
    {   // Mid-copy failure of the middle slot: it alone rolls back; the others commit.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,b,c;make(a,1,batch);make(b,2,batch);make(c,3,batch);
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(b),member(c)};
        copies_before_failure=per_member+3U;copy_fail_once=true;
        const auto waits0=waits;
        HipPrefixStateCacheSession::begin_cohort(m);
        copies_before_failure=UINT_MAX;copy_fail_once=false;
        require(waits-waits0==1,"failure cohort still fences once");
        require(m[1].restored==0 && m[1].outcome==RestoreOutcome::issue_failed && b.reset && cold_clean(b) && !b.cache->holds_restore_ticket() &&
            b.cache->request().refusal=="prefix-restore-failed-recompute","the failing slot alone rolls back, with its receipt");
        require(m[0].restored==p && m[2].restored==p && restored_ok(a) && restored_ok(c) && !a.reset && !c.reset,"the other slots keep their restore");
        require(cohort->held()==2,"failing slot released its ticket only");
    }
    {   // Predictor (commit) failure of one slot: target rolled back for that slot alone.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,b;make(a,1,batch);make(b,2,batch);
        b.cache->bind_restore_runtime([](std::uint64_t){throw std::runtime_error("predictor frontier rejected");});
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(b)};
        HipPrefixStateCacheSession::begin_cohort(m);
        require(m[1].outcome==RestoreOutcome::commit_failed && b.reset && cold_clean(b) && restored_ok(a) && m[0].restored==p,
            "predictor-last failure rolls the target back for that slot only");
    }
    {   // Cancellation. Phase 1: a planned-but-unissued slot releases only its ticket. Phase 2: before issue and after the fence.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,b;make(a,1,batch);make(b,2,batch);
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(b)};
        const auto copies0=copies;
        for(auto& x:m) x.restored=x.cache->begin_request_impl(*x.session,x.prompt,nullptr,x.reset_target,true);
        require(m[0].restored==HipPrefixStateCacheSession::restore_deferred && cohort->held()==2 && copies==copies0,"phase 1 reserves without a device write");
        b.cache->cancel_deferred_restore();
        require(cohort->held()==1 && a.cache->holds_restore_ticket() && !b.cache->holds_restore_ticket() && cold_clean(b),"phase-1 cancel releases only its ticket");
        a.cache->cancel_deferred_restore();
        require(cohort->held()==0 && cold_clean(a) && copies==copies0,"second phase-1 cancel leaves nothing held");
        Slot c,d,e;make(c,1,batch);make(d,2,batch);make(e,3,batch);
        std::vector<HipPrefixStateCacheSession::CohortMember> q{member(c),member(d),member(e)};
        q[0].cancelled=[]{return true;};
        const auto waits0=waits;
        q[1].cancelled=[&]{return waits>waits0;}; // true only once the cohort fence has completed
        HipPrefixStateCacheSession::begin_cohort(q);
        require(q[0].outcome==RestoreOutcome::cancelled_before_issue && cold_clean(c) && !c.reset && !c.cache->holds_restore_ticket(),
            "phase-2 cancel before issue writes nothing and releases its ticket");
        require(q[1].outcome==RestoreOutcome::cancelled_after_issue && d.reset && cold_clean(d) && !d.cache->holds_restore_ticket(),
            "phase-2 cancel after the fence rolls that slot back");
        require(q[2].restored==p && restored_ok(e) && cohort->held()==1,"the uncancelled slot keeps its restore and ticket");
    }
    {   // Fence failure: indeterminate, no commit, sessions poisoned, payloads quarantined, fatal.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,b;make(a,1,batch);make(b,2,batch);
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(b)};
        const auto q0=PrefixDmaQuarantine::count.load();
        drain_error=hipErrorUnknown;
        bool fatal=false;
        try {HipPrefixStateCacheSession::begin_cohort(m);} catch(const PrefixCacheFatalError&) {fatal=true;}
        drain_error=hipSuccess;
        require(fatal && PrefixDmaQuarantine::count.load()==q0+2U && !a.frontier && !b.frontier && !a.reset && !b.reset &&
            a.session.health==SerialSessionHealth::poisoned && b.session.health==SerialSessionHealth::poisoned && cohort->held()==0,
            "a failed cohort fence is fatal: nothing committed or recomputed, owners quarantined");
    }
    {   // Fatal in the 2nd member with the 1st member's copies pending (cx-revcache4 H3), real lifecycle: the driver
        // stops issuing, takes the cohort fence BEFORE the fatal leaves begin_cohort, rolls the 1st slot back alone, and
        // the 2nd never writes. Injected through the 2nd member's cancellation poll (the bridge wires it per slot).
        operations.clear(); // the failed fence above left its undrained copies queued (their slots are gone)
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,b;make(a,1,batch);make(b,2,batch);
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(b)};
        unsigned polls=0;
        m[1].cancelled=[&]() -> bool {if(polls++==0) throw PrefixCaptureHipError(hipErrorUnknown,"injected member fatal");return false;};
        const auto waits0=waits,copies0=copies;const auto q0=PrefixDmaQuarantine::count.load();
        bool fatal=false;
        try {HipPrefixStateCacheSession::begin_cohort(m);} catch(const PrefixCacheFatalError&) {fatal=true;}
        require(fatal && waits-waits0==1 && copies-copies0==per_member,"a member fatal still fences the issued copies once");
        require(m[0].outcome==RestoreOutcome::cancelled_after_issue && a.reset && cold_clean(a),
            "after a member fatal the issued slot rolls back after the fence");
        require(m[1].outcome==RestoreOutcome::cancelled_before_issue && !b.reset && cold_clean(b),
            "after a member fatal the unissued slot wrote nothing");
        require(!a.cache->holds_restore_ticket() && !b.cache->holds_restore_ticket() && cohort->held()==0,
            "after a member fatal no restore ticket is left");
        require(PrefixDmaQuarantine::count.load()==q0,"a drained member fatal quarantines nothing");
    }
    operations.clear();snapshot_shim=false;
}

// Explicit L1 grouped suffix (--prefix-batch-cert l1): with prompt groups and window cohorts ON (the scheduler the
// contract keeps), a slot whose suffix holds groupable units restores when the resumed plan from p issues exactly the
// cold units (qwen_l1_batch_suffix), through the same one-fence cohort driver; L0 keeps refusing it and nesting stays
// refused under both. Cohort deferral (cohort_restore_allowed) opens for L1 while in-flight joining stays groups-off L0.
void cohort_l1_grouped_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    constexpr std::uint64_t n=8000,t=1024,p=4096;
    QwenTiledPlanConfig config;config.rows=t;config.schedule=12;
    config.block={t,QwenPlanOutput::terminal,1,2};
    config.tails={{256,QwenPlanOutput::terminal,3,4},{64,QwenPlanOutput::terminal,5,6},{16,QwenPlanOutput::terminal,7,8}};
    config.ladder={256,64,16};config.generations_per_row[0]=1;
    QwenBatchConfig grouped;grouped.nest_rows=0; // groups, cohort and windows on: the incumbent scheduler
    require(grouped.groups && grouped.cohort && grouped.allowed(config.schedule),"L1 fixture keeps the prompt-group scheduler");
    // The units a cursor issues from `from` to the end of the prompt (batch shape: windows as the scheduler runs them).
    const auto units=[&](QwenPlanCursor cursor,std::uint64_t from) {
        std::vector<QwenPlanUnit> out;std::uint64_t pos=from;
        while(const auto u=qwen_prompt_next(config,cursor,pos,n,grouped.windows)) {out.push_back(*u);pos=u->end;}
        return out;
    };
    const auto cold_from=[&](std::uint64_t at) {
        QwenPlanCursor cursor;std::uint64_t pos=0;
        while(pos<at) {const auto u=qwen_prompt_next(config,cursor,pos,n,grouped.windows);if(!u || u->end>at) return std::optional<std::vector<QwenPlanUnit>>{};pos=u->end;}
        return std::optional<std::vector<QwenPlanUnit>>{units(cursor,at)};
    };
    const auto same=[](const std::vector<QwenPlanUnit>& a,const std::vector<QwenPlanUnit>& b) {
        if(a.size()!=b.size()) return false;
        for(std::size_t i=0;i<a.size();++i)
            if(!qwen_row_class_same_unit(a[i],b[i]) || a[i].balanced!=b[i].balanced || a[i].merged!=b[i].merged) return false;
        return true;
    };
    {   // Full-T: the resumed cursor is the cold cursor, so the suffix (with its groupable tail owners) is the cold suffix.
        require(!qwen_suffix_solo_class(config,n,p,grouped,false) && qwen_l1_batch_suffix(config,n,p,grouped,false),
            "L1 full-T: a suffix with groupable tail owners runs the cold units (L0 solo class refuses it)");
        const auto resumed=units(*qwen_full_t_continuation(config,n,p),p);
        const auto cold=cold_from(p);
        require(cold && same(*cold,resumed) && std::any_of(resumed.begin(),resumed.end(),
            [](const QwenPlanUnit& u){return u.kind==QwenPlanKind::tail_owner;}),"L1 full-T: resumed units == cold units, tails included");
        require(!qwen_l1_batch_suffix(config,n,p+t/2U,grouped,false) && !qwen_l1_batch_suffix(config,n,0,grouped,false) &&
            !qwen_l1_batch_suffix(config,n,n,grouped,false),"L1 full-T: off-grid, empty and whole-prompt boundaries refuse");
        auto small=grouped;small.small=true;
        auto owner=grouped;owner.group_owner=true;
        require(!qwen_l1_batch_suffix(config,n,p,small,false) && !qwen_l1_batch_suffix(config,n,p,owner,false),
            "L1: the small-unit and group-owner shapes run units the plan does not trace");
    }
    {   // Row-class: admitted exactly where the class continuation holds and the fresh cursor issues the cold units.
        std::size_t admitted=0;
        for(std::uint64_t at=qwen_row_class_grid;at<n;at+=qwen_row_class_grid) {
            const bool l1=qwen_l1_batch_suffix(config,n,at,grouped,true);
            const auto cold=cold_from(at);
            const bool expected=qwen_row_class_continuation(config,n,at).has_value() && cold && same(*cold,units({},at));
            require(l1==expected,"L1 row-class: admitted iff class continuation and unit-for-unit equal suffix");
            admitted+=l1?1U:0U;
        }
        require(admitted>0,"L1 row-class: some class boundary off the T grid is admitted");
    }
    snapshot_shim=true;drain_error=copy_error=hipSuccess;queued=false;copies_before_failure=UINT_MAX;
    const auto producer=reinterpret_cast<hipStream_t>(2),predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder order{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("cohort-l1-grouped",17)));
    std::vector<std::uint32_t> tokens(n);
    for(std::size_t i=0;i<tokens.size();++i) tokens[i]=static_cast<std::uint32_t>((i*7U)%251U);
    auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
    SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=n;
    SessionStateMemoryBinding memory;memory.layout_identity=1;
    struct Slot {
        std::vector<std::byte> rows,predictor;std::byte fixed{77},held{77};std::uint64_t frontier=0;
        std::unique_ptr<HipPrefixStateCacheSession> cache;SerialSessionContext session;
    };
    auto cohort=std::make_shared<GroupedRestoreLedger>();
    const auto make=[&](Slot& s,std::uint32_t slot,bool l1,bool nests=false) {
        s.rows.assign(n,std::byte{77});s.predictor.assign(n,std::byte{77});s.fixed=s.held=std::byte{77};s.frontier=0;
        s.cache=std::make_unique<HipPrefixStateCacheSession>(store,id,t,p,ModelContract{},layout,memory);
        s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.rows.data()),1,0);
        s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.predictor.data()),1,1);
        s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.fixed),1);
        s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.held),1,"mtp.held");
        s.cache->set_plan(config,n,true,2,grouped,true,nests,l1);
        s.cache->bind_restore_runtime([&s](std::uint64_t end){s.frontier=end-1U;});
        s.cache->bind_restore_cohort(cohort,slot);
        s.session={};s.session.state_layout_identity=1;
    };
    Slot slot0;make(slot0,0,true);
    require(slot0.cache->begin_request(slot0.session,tokens)==0,"L1 producer cold request");
    for(std::uint64_t end=t;end<=p;end+=t) {
        for(auto i=end-t;i<end;++i) {slot0.rows[i]=std::byte(tokens[i]);slot0.predictor[i]=std::byte(tokens[i]^31U);}
        slot0.session.arithmetic_lineage=prepare_prefill_chunk_lineage(slot0.session.arithmetic_lineage,end-t,end,1,2,1);
        slot0.session.next_position=slot0.session.committed_tokens=end;slot0.session.state.generations[0]=end;
        slot0.fixed=std::byte{31};slot0.held=std::byte{41};
        auto d=slot0.cache->try_prepare_capture(slot0.session,tokens,producer,true,order,n-1U);
        require(bool(d),"L1 producer boundary prepares");
        pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);d->commit(true);
        PrefixAsyncCapture::reap();
    }
    require(store->counters().inserted==1,"L1 producer checkpoint stored");
    const auto restored_ok=[&](const Slot& s) {
        return std::equal(s.rows.begin(),s.rows.begin()+p,slot0.rows.begin()) && s.rows[p]==std::byte{77} &&
            std::equal(s.predictor.begin(),s.predictor.begin()+p-1U,slot0.predictor.begin()) &&
            s.fixed==std::byte{31} && s.held==std::byte{41} && s.frontier==p-1U && s.session.next_position==p;
    };
    const auto cold_clean=[&](const Slot& s) {
        return s.rows[0]==std::byte{77} && s.rows[p-1U]==std::byte{77} && s.fixed==std::byte{77} && !s.frontier &&
            !s.session.next_position && s.session.health==SerialSessionHealth::ready;
    };
    const auto member=[&](Slot& s) {
        HipPrefixStateCacheSession::CohortMember m;
        m.cache=s.cache.get();m.session=&s.session;m.prompt=tokens;
        m.reset_target=[&s]{std::fill(s.rows.begin(),s.rows.end(),std::byte{77});s.fixed=s.held=std::byte{77};};
        return m;
    };
    const auto cold_cursor=*qwen_full_t_continuation(config,n,p);
    {   // Deferral predicates: L1 opens cohort admission with groups on; joining stays off; L0 keeps both closed.
        Slot l1,l0;make(l1,1,true);make(l0,2,false);
        require(l1.cache->cohort_restore_allowed() && !l1.cache->joining_allowed() && l1.cache->grouped_restore(),
            "L1 + prompt groups: cohort deferral allowed, in-flight joining still refused");
        require(!l0.cache->cohort_restore_allowed() && !l0.cache->joining_allowed() && !l0.cache->grouped_restore(),
            "L0 + prompt groups: no deferral, as before");
        Slot route1;make(route1,3,true);route1.cache->set_plan(config,n,true,1,grouped,true,false,true);
        require(!route1.cache->grouped_restore() && !route1.cache->cohort_restore_allowed(),"L1 is a batch-route (route 2) trait only");
    }
    {   // Cohort of three L1 slots and one L0 slot with groups on: ONE fence; L1 slots restore and resume the cold cursor.
        cohort=std::make_shared<GroupedRestoreLedger>();
        std::array<Slot,3> s;Slot strict;
        std::vector<HipPrefixStateCacheSession::CohortMember> m;
        for(std::uint32_t k=0;k<3;++k) {make(s[k],k+1U,true);m.push_back(member(s[k]));}
        make(strict,4,false);m.push_back(member(strict));
        const auto waits0=waits,copies0=copies;
        HipPrefixStateCacheSession::begin_cohort(m);
        require(waits-waits0==1 && copies>copies0,"L1 cohort restores under exactly one fence");
        for(std::size_t k=0;k<3;++k)
            require(m[k].restored==p && m[k].outcome==RestoreOutcome::restored && restored_ok(s[k]) &&
                s[k].cache->continuation() && *s[k].cache->continuation()==cold_cursor && s[k].cache->holds_restore_ticket(),
                "each L1 slot restores its own bytes and resumes at the cold cursor (the grouped suffix runs the cold units)");
        require(m[3].restored==0 && strict.cache->request().refusal=="batch-suffix-not-solo" && cold_clean(strict) &&
            !strict.cache->holds_restore_ticket(),"the L0 slot of the same cohort keeps its grouped-suffix refusal and writes nothing");
        require(cohort->held()==3,"only the L1 slots hold tickets");
    }
    require(cohort->held()==0,"L1 tickets released with their sessions");
    {   // Nesting is never covered by L1: named refusal, cold, zero writes; the other L1 slot restores.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot a,nested;make(a,1,true);make(nested,2,true,true);
        std::vector<HipPrefixStateCacheSession::CohortMember> m{member(a),member(nested)};
        HipPrefixStateCacheSession::begin_cohort(m);
        require(m[0].restored==p && restored_ok(a) && m[1].restored==0 && cold_clean(nested) &&
            nested.cache->request().refusal=="batch-suffix-not-solo","L1 refuses a nested suffix by name");
    }
    {   // The non-deferred single-slot path (ordinary batch admission) applies the same L1 facts.
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot single,strict;make(single,1,true);make(strict,2,false);
        require(single.cache->begin_request(single.session,tokens)==p && restored_ok(single) &&
            *single.cache->continuation()==cold_cursor,"L1 single-slot restore with a grouped suffix");
        require(strict.cache->begin_request(strict.session,tokens)==0 && cold_clean(strict) &&
            strict.cache->request().refusal=="batch-suffix-not-solo","L0 single-slot path still refuses it");
    }
    {   // cx-revcache5 HIGH 3, single-slot path: the session publication runs inside the restore transaction and
        // consumes the prepared metadata by move. With the heap exhausted right after the predictor commit (the last
        // fallible step), the restore still completes: publishing allocates nothing (the lineage is moved, not copied).
        cohort=std::make_shared<GroupedRestoreLedger>();
        Slot single;make(single,1,true);
        single.cache->bind_restore_runtime([&single](std::uint64_t end){single.frontier=end-1U;prefix_test_fail_host_allocations=true;});
        std::uint64_t restored=0;
        try {restored=single.cache->begin_request(single.session,tokens);} catch(...) {prefix_test_fail_host_allocations=false;throw;}
        prefix_test_fail_host_allocations=false;
        require(restored==p && restored_ok(single) && !single.session.arithmetic_lineage.intervals.empty() &&
            single.session.arithmetic_lineage.intervals.size()==slot0.session.arithmetic_lineage.intervals.size(),
            "single-slot restore publishes the moved lineage with no allocation after the predictor commit");
    }
    {   // L1 capture of the C4 shape (cx-revcache5 / k-cacheci2: 9216 + 64 rows at T8192 gave 0 captures): the last
        // full-T boundary p is followed by a tail owner. The explicit L1 producer requests that endpoint without
        // intermediate marks and takes the fenced cross-owner capture; an L1 cohort then restores it (hit >= 1).
        constexpr std::uint64_t m=p+300U;
        const std::span<const std::uint32_t> prompt(tokens.data(),m);
        const auto resume=qwen_full_t_continuation(config,m,p);
        require(resume.has_value(),"C4 shape: p is a full-T boundary of the m-row prompt");
        auto cursor=*resume;
        const auto next=qwen_prompt_next(config,cursor,p,m,grouped.windows);
        require(next && !next->t_owner,"C4 shape: the unit after p is another owner (tail)");
        require(qwen_l1_cross_owner_capture_eligible(grouped,config.schedule,true,true,false,true,false) &&
            !qwen_l1_cross_owner_capture_eligible(grouped,config.schedule,false,true,false,true,false) &&
            !qwen_l1_cross_owner_capture_eligible(grouped,config.schedule,true,false,false,true,false) &&
            !qwen_l1_cross_owner_capture_eligible(grouped,config.schedule,true,true,true,true,false) &&
            !qwen_l1_cross_owner_capture_eligible(grouped,config.schedule,true,true,false,false,false) &&
            !qwen_l1_cross_owner_capture_eligible(grouped,config.schedule,true,true,false,true,true),
            "L1 cross-owner capture: explicit L1, requested, own solo-traced producer, no nesting; anything else refuses");
        auto store2=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{1U<<20,{},0},hip_pinned_prefix_capture_buffer);
        auto ledger=std::make_shared<GroupedRestoreLedger>();
        const auto make_m=[&](Slot& s,std::uint32_t slot,bool l1) {
            s.rows.assign(m,std::byte{77});s.predictor.assign(m,std::byte{77});s.fixed=s.held=std::byte{77};s.frontier=0;
            s.cache=std::make_unique<HipPrefixStateCacheSession>(store2,id,t,p,ModelContract{},layout,memory);
            s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.rows.data()),1,0);
            s.cache->add_rows(reinterpret_cast<std::uintptr_t>(s.predictor.data()),1,1);
            s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.fixed),1);
            s.cache->add_fixed_device(reinterpret_cast<std::uintptr_t>(&s.held),1,"mtp.held");
            s.cache->set_plan(config,m,true,2,grouped,true,false,l1);
            s.cache->bind_restore_runtime([&s](std::uint64_t end){s.frontier=end-1U;});
            s.cache->bind_restore_cohort(ledger,slot);
            s.session={};s.session.state_layout_identity=1;
        };
        Slot l0;make_m(l0,7,false);
        require(l0.cache->begin_request(l0.session,prompt)==0,"L0 producer cold request");
        l0.cache->plan_publication(0,0,std::nullopt,{});
        require(!l0.cache->capture_requested(p),"L0 without intermediate marks requests nothing (unchanged)");
        l0.cache->end_request();
        Slot prod;make_m(prod,0,true);
        require(prod.cache->begin_request(prod.session,prompt)==0,"L1 producer cold request");
        prod.cache->plan_publication(0,0,std::nullopt,{});
        require(prod.cache->capture_requested(p) && !prod.cache->capture_requested(p-t),"L1 requests its publication endpoint only");
        const auto tail_stream=reinterpret_cast<hipStream_t>(4);
        const PrefixCaptureOrder cross{tail_stream,predictor,predictor,true};
        const auto skips0=store2->counters().capture_skips_cross_stream;
        for(std::uint64_t end=t;end<=p;end+=t) {
            for(auto i=end-t;i<end;++i) {prod.rows[i]=std::byte(tokens[i]);prod.predictor[i]=std::byte(tokens[i]^31U);}
            prod.session.arithmetic_lineage=prepare_prefill_chunk_lineage(prod.session.arithmetic_lineage,end-t,end,1,2,1);
            prod.session.next_position=prod.session.committed_tokens=end;prod.session.state.generations[0]=end;
            prod.fixed=std::byte{31};prod.held=std::byte{41};
            auto d=prod.cache->try_prepare_capture(prod.session,prompt,producer,true,end==p?cross:order,m-1U);
            require(bool(d) && d->fenced==(end==p),"L1 producer: same-owner boundaries stream-ordered, the endpoint fenced");
            pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);pump(tail_stream);d->commit(true);
            PrefixAsyncCapture::reap();
        }
        require(store2->counters().inserted==1 && store2->counters().capture_skips_cross_stream==skips0,
            "L1 producer: the cross-owner endpoint is captured and published (no cross-stream skip)");
        prod.cache->end_request();
        std::array<Slot,2> c;
        std::vector<HipPrefixStateCacheSession::CohortMember> members;
        for(std::uint32_t k=0;k<2;++k) {
            make_m(c[k],k+1U,true);
            HipPrefixStateCacheSession::CohortMember mm;
            mm.cache=c[k].cache.get();mm.session=&c[k].session;mm.prompt=prompt;
            Slot* target=&c[k];
            mm.reset_target=[target]{std::fill(target->rows.begin(),target->rows.end(),std::byte{77});target->fixed=target->held=std::byte{77};};
            members.push_back(std::move(mm));
        }
        const auto hits0=store2->counters().host_hits;
        HipPrefixStateCacheSession::begin_cohort(members);
        for(std::size_t k=0;k<2;++k)
            require(members[k].restored==p && members[k].outcome==RestoreOutcome::restored &&
                std::equal(c[k].rows.begin(),c[k].rows.begin()+p,prod.rows.begin()) && c[k].rows[p]==std::byte{77} &&
                c[k].fixed==std::byte{31} && c[k].held==std::byte{41} && c[k].session.next_position==p,
                "L1 consumers of the C4 shape restore the producer's endpoint and resume before the tail");
        require(store2->counters().host_hits-hits0>=1,"L1 grouped path: hits >= 1");
    }
    operations.clear();snapshot_shim=false;
}

// Real adapter + deferred HIP shim: namespace, restore preflight, hook routing and no-wait tripwire.
void batch_snapshot_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    snapshot_shim=true;drain_error=copy_error=hipSuccess;allocation_failure=false;
    const auto id=sha256_bytes(std::as_bytes(std::span("batch-dma",9)));
    const auto producer=reinterpret_cast<hipStream_t>(2),predictor=reinterpret_cast<hipStream_t>(3),foreign=reinterpret_cast<hipStream_t>(4);
    const auto tier=std::filesystem::temp_directory_path()/
        ("strix-batch-prefix-dma-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    for(unsigned scenario=0;scenario<6;++scenario) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,scenario==5?tier:std::filesystem::path{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};
        });
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        std::array<std::byte,8> rows{};std::byte fixed{31};
        HipPrefixStateCacheSession adapter(store,id,2,scenario==5?8U:2U,ModelContract{},layout,memory);
        adapter.add_rows(reinterpret_cast<std::uintptr_t>(rows.data()),1,0);
        adapter.add_fixed_device(reinterpret_cast<std::uintptr_t>(&fixed),1);
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;
        QwenBatchConfig batch;batch.groups=false;batch.cohort=false;
        adapter.set_plan(config,8,true);
        const auto single=adapter.active_identity();
        adapter.set_plan(config,8,true,2,batch);
        const auto identity=adapter.active_identity();
        require(single!=identity,"batch and single namespaces differ");
        auto changed=batch;changed.cancel=true;adapter.set_plan(config,8,true,2,changed);
        require(identity!=adapter.active_identity(),"scheduler settings in batch namespace");
        for(unsigned field=0;field<6;++field) {
            auto scheduler=batch;
            switch(field) {
                case 0:scheduler.service_ms=5;break;
                case 1:scheduler.lookahead++;break;
                case 2:scheduler.prompt_share=0.5;break;
                case 3:scheduler.short_rows++;break;
                case 4:scheduler.interleave=!scheduler.interleave;break;
                default:scheduler.shared="none";break;
            }
            adapter.set_plan(config,8,true,2,scheduler);
            require(adapter.active_identity()!=identity,"resolved scheduler value binds batch namespace");
        }
        adapter.set_plan(config,8,true,2,batch);
        std::uint64_t bridge_frontier=0,slot_frontier=0;
        adapter.set_restore_hook([&](std::uint64_t p){bridge_frontier=p;});
        SerialSessionContext session;session.state_layout_identity=1;
        session.next_position=session.committed_tokens=2;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
        const std::vector<std::uint32_t> tokens(8,1);
        const int tag=0,other_tag=0;
        adapter.set_retention(false);const auto no_store=store->counters().no_store_skips;
        require(!adapter.try_prepare_capture(session,tokens,producer,true,{producer,predictor,predictor},7,{},{},&tag) && operations.empty(),"batch no-store prepares nothing");
        require(store->counters().no_store_skips==no_store+1,"batch no-store counted");
        adapter.set_retention(true);
        if(scenario==5) adapter.request_capture(2); // off cadence, unchanged cold full-T boundary
        auto d=adapter.try_prepare_capture(session,tokens,producer,true,{producer,predictor,predictor},7,{},{},&tag);
        require(bool(d),"batch tagged snapshot prepared");
        require(d->publish,"requested boundary publishes fixed state without changing the producer plan");
        const auto before_waits=waits;
        PrefixAsyncCapture::before_writer(&other_tag,foreign);
        require(!d->poisoned,"another slot does not poison the snapshot");
        if(scenario==0 || scenario==3 || scenario==4) {
            PrefixAsyncCapture::before_writer(&tag,foreign);
            // Execute a genuinely foreign overwrite before the target snapshot reads.
            operations[foreign].push_back([&]{fixed=std::byte{99};return true;});pump(foreign);
        } else if(scenario==1) PrefixAsyncCapture::before_writer(&tag,producer);
        pump(producer);
        if(scenario==2) PrefixAsyncCapture::before_writer(&tag,foreign);
        d->submit_predictor(predictor);pump(predictor);pump(d->download);
        d->commit(true);
        if(scenario==3) d->commit(false);
        if(scenario==4) {adapter.before_target_reset();d->cancelled=true;d->commit(true);}
        PrefixAsyncCapture::reap();
        const bool poisoned=scenario==0 || scenario==3 || scenario==4;
        require(!PrefixAsyncCapture::slot && store->counters().inserted==(poisoned?0U:1U),"sticky tripwire prevents publication and retires");
        require(store->counters().capture_skips_tripwire==(poisoned?1U:0U) && waits==before_waits,"tripwire is once-only and never waits");
        require(store->counters().staging_bytes==0,"tripwire retirement releases staging accounting");
        // cx-revcache8: the writer tripwire withdraws the selected checkpoint by name.
        require(adapter.request().capture_refusal==(poisoned?"prefix-capture-writer-tripwire":""),
            "a tripwire-withdrawn selected checkpoint is a named capture refusal");
        if(poisoned) {
            const auto chain=d->row_chain.lock();
            require(chain && chain->empty(),"poisoned snapshot cannot publish private row segments");
            continue;
        }
        store->flush(); // Complete disk publication before the later deliberate RAM corruption.
        const auto digests=prefix_cache_block_digests(identity,tokens,2,1);
        const auto checkpoint=store->find_longest(identity,tokens,2,2);
        require(checkpoint && checkpoint->producer_certificate==adapter.execution_certificate(2),"batch certificate stored");
        // Another slot has the same identity but different live storage and predictor runtime.
        std::array<std::byte,8> other_rows{};std::byte other_fixed{};
        HipPrefixStateCacheSession other(store,id,2,2,ModelContract{},layout,memory);
        other.add_rows(reinterpret_cast<std::uintptr_t>(other_rows.data()),1,0);
        other.add_fixed_device(reinterpret_cast<std::uintptr_t>(&other_fixed),1);
        other.set_plan(config,8,true,2,batch);
        unsigned invalidations=0;bool target_m1_valid=true,predictor_m1_valid=true;
        other.set_before_restore_hook([&]{++invalidations;target_m1_valid=predictor_m1_valid=false;});
        other.set_restore_hook([&](std::uint64_t p){bridge_frontier=p;});
        other.bind_restore_runtime([&](std::uint64_t p){
            require(!target_m1_valid && !predictor_m1_valid,"M1 invalidates before rebound runtime frontier restore");
            slot_frontier=p;
        });
        other.set_retention(false); // no conversation: batch no-store still permits a validated hit
        SerialSessionContext fresh;fresh.state_layout_identity=1;
        require(other.begin_request(fresh,tokens)==2 && slot_frontier==2 && bridge_frontier==0 && other_fixed==std::byte{31},"slot-0 runtime hook rebound; cross-slot reuse");
        require(other.continuation()==qwen_full_t_continuation(config,8,2),"whole-prompt cold cursor installed");
        require(invalidations==1,"M1 pre-restore hook survives first runtime rebind");
        target_m1_valid=predictor_m1_valid=true;slot_frontier=0;
        other.bind_restore_runtime([&](std::uint64_t p){
            require(!target_m1_valid && !predictor_m1_valid,"M1 invalidation survives repeated named/slot runtime rebind");
            slot_frontier=p+1;
        });
        fresh={};fresh.state_layout_identity=1;
        require(other.begin_request(fresh,tokens)==2 && invalidations==2 && slot_frontier==3 && !bridge_frontier,
            "rebound restore retains independent M1 invalidation hook");
        fresh={};fresh.state_layout_identity=1;slot_frontier=0;
        other_rows.fill(std::byte{127});other_fixed=std::byte{127};
        copies_before_failure=1; // The row copy has already been queued when the fixed copy fails.
        bool reset=false;
        const auto fallback=other.begin_request(fresh,tokens,nullptr,[&] {
            require(other_rows[0]!=std::byte{127} && other_fixed==std::byte{127},
                "fallback drains the submitted DMA before resetting");
            other_rows.fill(std::byte{127});other_fixed=std::byte{127};reset=true;
        });
        copies_before_failure=UINT_MAX;
        require(reset && fallback==0 && fresh.health==SerialSessionHealth::ready && !fresh.next_position &&
            !fresh.arithmetic_lineage.tainted && !other.continuation() && !slot_frontier &&
            other.request().refusal=="prefix-restore-failed-recompute" && !other.request().restored_bytes,
            "recoverable copy failure leaves a fresh lane, publishes a receipt and skips the predictor restore");
        // cx-revcache2 HIGH 5: the predictor frontier commits inside the restore transaction. A recoverable failure
        // after the last target copy and before the predictor commit resets the target, re-invalidates the
        // predictor and recomputes with the receipt; no frontier is published.
        fresh={};fresh.state_layout_identity=1;slot_frontier=0;
        other.bind_restore_runtime([&](std::uint64_t){throw std::runtime_error("predictor frontier validation");});
        const auto invalidations_before=invalidations;bool target_reset=false;
        const auto predictor_fallback=other.begin_request(fresh,tokens,nullptr,[&]{target_reset=true;});
        require(predictor_fallback==0 && target_reset && invalidations==invalidations_before+2U &&
            fresh.health==SerialSessionHealth::ready && !fresh.next_position && !other.continuation() && !slot_frontier &&
            other.request().refusal=="prefix-restore-failed-recompute" && !other.request().restored_bytes,
            "predictor commit failure rolls back both owners and recomputes with a receipt");
        other.bind_restore_runtime([&](std::uint64_t p){slot_frontier=p;});
        // Restore is a zero-write miss during parked service admissions.
        other.set_plan(config,8,true,2,batch,false);fresh={};fresh.state_layout_identity=1;other_fixed=std::byte{77};
        const auto pending_ops=operations[reinterpret_cast<hipStream_t>(1)].size();
        require(other.begin_request(fresh,tokens)==0 && fresh.next_position==0 && other_fixed==std::byte{77} &&
            operations[reinterpret_cast<hipStream_t>(1)].size()==pending_ops,"service admission miss performs no writes");
        other.set_plan(config,8,true);fresh={};fresh.state_layout_identity=1;
        require(other.begin_request(fresh,tokens)==0 && !store->find_segment(prefix_cache_block_digests(single,tokens,2,1)[0]),"single route cannot share batch segments");
        // Corrupt proof fails before any restore enqueue or mutation.
        auto corrupt=std::const_pointer_cast<PrefixCacheCheckpoint>(checkpoint);corrupt->producer_certificate[4]^=1;
        other.set_plan(config,8,true,2,batch);fresh={};fresh.state_layout_identity=1;
        require(other.begin_request(fresh,tokens)==0 && other_fixed==std::byte{77},"batch corrupt proof is a zero-write miss");
        require(digests[0]==checkpoint->digest,"cross-slot token namespace stable");
        if(scenario==5) {
            auto restarted=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,tier,0},[](std::uint64_t n) {
                return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n?n:1]{},std::default_delete<std::byte[]>()),n};
            });
            std::array<std::byte,8> restored_rows{};restored_rows.fill(std::byte{77});
            std::byte restored_fixed{77};
            HipPrefixStateCacheSession restored(restarted,id,2,8,ModelContract{},layout,memory);
            restored.add_rows(reinterpret_cast<std::uintptr_t>(restored_rows.data()),1,0);
            restored.add_fixed_device(reinterpret_cast<std::uintptr_t>(&restored_fixed),1);
            restored.set_plan(config,8,true,2,batch);
            std::uint64_t frontier=0;restored.bind_restore_runtime([&](std::uint64_t p){frontier=p;});
            restored.set_retention(false);
            SerialSessionContext cold;cold.state_layout_identity=1;
            require(restored.begin_request(cold,tokens)==2 && frontier==2 && restored_fixed==std::byte{31},
                "fresh store certified adapter restores persisted fixed state and predictor hook");
            require(restored_rows[0]==rows[0] && restored_rows[1]==rows[1] && restored_rows[2]==std::byte{77} &&
                cold.state.valid==session.state.valid && cold.state.generations==session.state.generations &&
                cold.arithmetic_lineage.intervals==session.arithmetic_lineage.intervals &&
                cold.arithmetic_lineage.history_identity==session.arithmetic_lineage.history_identity &&
                cold.arithmetic_lineage.tainted==session.arithmetic_lineage.tainted &&
                cold.next_position==session.next_position && cold.committed_tokens==session.committed_tokens,
                "persisted adapter restores exact rows and complete committed metadata");
            require(restarted->counters().disk_hits==1 && restarted->counters().host_checkpoints==0,
                "fresh adapter restart is a disk-only no-store hit");
        }
    }
    std::filesystem::remove_all(tier);
    operations.clear();snapshot_shim=false;
    set_prefix_batch_certification_enabled(false);
}

// Compare the old combined boundary against the automatic two-part schedule.
// Deferred streams allow target writers/downloads to run while priming is still absent.
void split_snapshot_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    snapshot_shim=true;drain_error=copy_error=hipSuccess;
    const auto producer=reinterpret_cast<hipStream_t>(2),predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder order{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("split",5)));
    const std::vector<std::uint32_t> tokens(8,1);
    std::vector<std::byte> reference;
    std::vector<std::uint64_t> offsets;
    for(unsigned scenario=0;scenario<7;++scenario) {
        operations.clear();
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},hip_pinned_prefix_capture_buffer);
        SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
        SessionStateMemoryBinding memory;memory.layout_identity=1;
        HipPrefixStateCacheSession cache(store,id,2,2,ModelContract{},layout,memory);
        std::array<std::byte,8> target{},mtp{};
        std::array<std::byte,256> fixed{},held{};
        target[0]=std::byte{11};target[1]=std::byte{12};fixed.fill(std::byte{31});
        cache.add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        cache.add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed.data()),fixed.size());
        cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(held.data()),held.size(),"mtp.held");
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;config.priming=255;
        cache.set_plan(config,8,true);
        SerialSessionContext session;session.state_layout_identity=1;
        session.next_position=session.committed_tokens=2;
        session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
        const bool split=scenario!=0;
        if(split) cache.attach_capture_pool(true);
        else require(!cache.try_prepare_target_capture(session,tokens,producer,true,order) && operations.empty(),
            "explicit route declines target-only API without submissions");
        cache.set_retention(false);
        require(!cache.try_prepare_target_capture(session,tokens,producer,true,order) && operations.empty(),
            "split no-store performs no payload work");
        cache.set_retention(true);
        auto short_session=session;short_session.next_position=short_session.committed_tokens=1;
        require(!cache.try_prepare_target_capture(short_session,tokens,producer,true,order) && operations.empty(),
            "split partial-T path performs no payload work");
        const auto hot_calls=resource_calls, before_waits=waits;
        auto d=split?cache.try_prepare_target_capture(session,tokens,producer,true,order):
            HipPrefixStateCacheSession::Capture{};
        if(split) {
            require(bool(d) && resource_calls==hot_calls,"split prepares without HIP allocation");
            require(!d->metadata_complete && !d->submitted.load(),"target part has no complete certificate or publication handoff");
            if(scenario==5) {
                d->cancel_target();PrefixAsyncCapture::reap();
                require(PrefixAsyncCapture::slot && store->counters().pool_free_bytes<store->counters().pool_bytes,
                    "cancel between parts retains leases while target DMA is pending");
                pump(producer);pump(d->download);PrefixAsyncCapture::reap();d.reset();
                require(!PrefixAsyncCapture::slot && store->counters().pool_free_bytes==store->counters().pool_bytes,
                    "pending cancellation recycles only after target download finishes");
                continue;
            }
            pump(producer);pump(d->download);
            require(d->checkpoint->segments[0]->payload.data.get()[0]==std::byte{11} &&
                d->checkpoint->fixed.data.get()[0]==std::byte{31},"target D2H completes before predictor is submitted");
            target.fill(std::byte{99});fixed.fill(std::byte{99});
            PrefixAsyncCapture::reap();
            require(store->counters().inserted==0,"target completion alone never publishes");
            if(scenario==2) {
                d->cancel_target(); // cancellation between the two parts
            } else if(scenario==3 || scenario==4) {
                if(scenario==4) session.next_position=4;
                require(!cache.complete_target_capture(d,session,scenario==4,predictor),
                    "post-prime incomplete frontier or changed boundary refuses capture");
                require(cache.request().capture_refusal==
                    (scenario==4?"prefix-capture-boundary-uncertified":"prefix-capture-frontier-incomplete"),
                    "a withdrawn split checkpoint is a named capture refusal");
            }
            if(scenario>=2 && scenario<=4) {
                pump(d->download);PrefixAsyncCapture::reap();d.reset();
                require(!PrefixAsyncCapture::slot && store->counters().inserted==0 &&
                    store->counters().pool_free_bytes==store->counters().pool_bytes && store->counters().staging_bytes==0,
                    "cancelled/failed second part returns all pool credits after DMA");
                require(waits==before_waits,"cancelling split adds no host wait");
                continue;
            }
        }
        // The incumbent prime and held update finish at this boundary.
        mtp[0]=std::byte{21};held.fill(std::byte{41});session.execution_identity=17;
        if(split) require(cache.complete_target_capture(d,session,true,predictor),"complete predictor frontier accepted post-prime");
        else {
            d=cache.try_prepare_capture(session,tokens,producer,true,order);
            require(bool(d) && operations[d->download].empty(),"explicit combined path queues no download before predictor");
            d->submit_predictor(predictor);
        }
        pump(producer);pump(predictor);pump(d->download);
        require(store->counters().inserted==0,"both completed groups still need native commit");
        d->commit(true);PrefixAsyncCapture::reap();
        require(store->counters().inserted==1 && !PrefixAsyncCapture::slot,"complete split checkpoint published after commit");
        std::vector<std::byte> bytes=d->checkpoint->metadata;
        const auto& c=*d->checkpoint;
        const auto append=[&](const auto& value) {
            const auto span=std::as_bytes(std::span(&value,1));bytes.insert(bytes.end(),span.begin(),span.end());
        };
        for(auto word:c.producer_certificate) append(word);
        for(auto byte:c.identity.bytes) append(byte);
        for(auto byte:c.digest.bytes) append(byte);
        append(c.position);append(c.block_rows);
        for(const auto& segment:c.segments) {
            for(auto byte:segment->digest.bytes) append(byte);
            for(auto byte:segment->parent.bytes) append(byte);
            bytes.insert(bytes.end(),segment->payload.data.get(),segment->payload.data.get()+segment->payload.bytes);
        }
        bytes.insert(bytes.end(),c.fixed.data.get(),c.fixed.data.get()+c.fixed.bytes);
        std::vector<std::uint64_t> framing;
        for(const auto& slice:d->slices) {framing.push_back(slice.offset);framing.push_back(slice.bytes);framing.push_back(slice.predictor);}
        if(!split) {reference=bytes;offsets=framing;}
        else require(bytes==reference && offsets==framing,"split checkpoint bytes, offsets, digests, metadata and certificate equal pre-split boundary");
        require(waits==before_waits,"split completion adds no host wait");
    }
    snapshot_shim=false;operations.clear();
}

// cx-revcache8: every refusal of a selected asynchronous checkpoint is named on its request. One fresh adapter per
// case, because the first capture refusal of a request wins.
void named_capture_refusal_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    const bool shim=snapshot_shim;
    snapshot_shim=true;queued=false;drain_error=copy_error=hipSuccess;allocation_failure=stream_failure=false;
    const auto producer=reinterpret_cast<hipStream_t>(2), predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder ordered{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("named-refusal",13)));
    const std::vector<std::uint32_t> tokens(8,1);
    std::array<std::byte,8> target{},mtp{}; std::byte fixed{31},held{41};
    SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
    SessionStateMemoryBinding memory;memory.layout_identity=1;
    std::shared_ptr<PrefixStateCache> store;
    const auto make=[&](bool pool) {
        operations.clear();
        store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n]{},std::default_delete<std::byte[]>()),n};
        });
        auto adapter=std::make_unique<HipPrefixStateCacheSession>(store,id,2,2,ModelContract{},layout,memory);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&fixed),1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&held),1,"mtp.held");
        QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
        config.block.execution=1;config.block.kernel=2;config.priming=255;
        adapter->set_plan(config,8,true);
        if(pool) adapter->attach_capture_pool(true);
        return adapter;
    };
    SerialSessionContext session;session.state_layout_identity=1;
    session.next_position=session.committed_tokens=2;
    session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
    {
        // Producer completion pending at a selected boundary: the target state is not valid yet.
        auto adapter=make(true);
        require(!adapter->try_prepare_capture(session,tokens,producer,false,ordered) && operations.empty(),
            "failed target validation skips");
        require(adapter->request().capture_refusal=="prefix-capture-frontier-incomplete" && adapter->request().refusal.empty(),
            "an invalid target at a selected boundary is a named capture refusal");
    }
    {
        // The session is not at the boundary it reports (uncommitted rows).
        auto adapter=make(true);
        auto moved=session;moved.committed_tokens=1;
        require(!adapter->try_prepare_capture(moved,tokens,producer,true,ordered) && operations.empty(),
            "uncertified boundary skips before submission");
        require(adapter->request().capture_refusal=="prefix-capture-boundary-uncertified",
            "an uncertified selected boundary is a named capture refusal");
    }
    {
        // No-store is a configuration, not a refusal.
        auto adapter=make(true);
        adapter->set_retention(false);
        require(!adapter->try_prepare_capture(session,tokens,producer,false,ordered),"no-store skips");
        adapter->decline_incomplete_capture(session,tokens,UINT64_MAX);
        require(adapter->request().capture_refusal.empty(),"no-store names no capture refusal");
        adapter->set_retention(true);
        // The non-split tiled path does not offer an incomplete frontier for capture: named when selected.
        adapter->decline_incomplete_capture(session,tokens,UINT64_MAX);
        require(adapter->request().capture_refusal=="prefix-capture-frontier-incomplete" && operations.empty(),
            "an incomplete frontier at a selected boundary is a named capture refusal");
    }
    {
        // A boundary the store already holds loses nothing: no refusal is named.
        auto adapter=make(true);
        auto d=adapter->try_prepare_capture(session,tokens,producer,true,ordered);
        require(bool(d),"snapshot prepared");
        pump(producer);d->submit_predictor(predictor);pump(predictor);pump(d->download);
        d->commit(true);PrefixAsyncCapture::reap();d.reset();
        require(!PrefixAsyncCapture::slot && store->counters().inserted==1 && adapter->request().capture_refusal.empty(),
            "selected checkpoint captured");
        require(!adapter->try_prepare_capture(session,tokens,producer,false,ordered),"invalid target skips");
        adapter->decline_incomplete_capture(session,tokens,UINT64_MAX);
        require(adapter->request().capture_refusal.empty(),"an already stored checkpoint is not a refusal");
    }
    {
        // Dynamic staging (no pool): a stream creation OOM before the first DMA is named, not only counted.
        auto adapter=make(false);
        stream_failure=true;
        const auto failures=store->counters().capture_failures;
        require(!adapter->try_prepare_capture(session,tokens,producer,true,ordered) && operations.empty(),
            "stream OOM skips before submission");
        stream_failure=false;
        require(store->counters().capture_failures==failures+1 && !PrefixAsyncCapture::slot,"stream OOM counted, no slot held");
        require(adapter->request().capture_refusal=="prefix-capture-allocation-failed",
            "a stream creation OOM is a named capture refusal");
    }
    operations.clear();snapshot_shim=shim;
}

// cx-revcache9 HIGH 2 and item 3: the publication of an asynchronous capture after its fence is proven.
//  - Every host allocation of the reaper fails in turn (N = 0, 1, ...; one-shot): the reaper never throws, the capture
//    is retired and the global staging slot cleared, the checkpoint is either published or refused by name
//    (prefix-capture-allocation-failed), and the next capture of the same prompt publishes.
//  - A budget refusal decided after prompt completion (event still pending then) is named on the request's receipt
//    that the runner keeps until the completion (request_handle), not only on the snapshot taken at prompt end.
void publication_allocation_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    set_prefix_batch_certification_enabled(true);
    snapshot_shim=true;queued=false;drain_error=copy_error=hipSuccess;allocation_failure=false;copies_before_failure=UINT_MAX;
    const auto producer=reinterpret_cast<hipStream_t>(2), predictor=reinterpret_cast<hipStream_t>(3);
    const PrefixCaptureOrder ordered{producer,predictor,predictor};
    const auto id=sha256_bytes(std::as_bytes(std::span("publication",11)));
    const std::vector<std::uint32_t> tokens(8,1);
    std::array<std::byte,8> target{},mtp{}; std::byte fixed{31},held{41};
    SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=8;
    SessionStateMemoryBinding memory;memory.layout_identity=1;
    QwenTiledPlanConfig config;config.rows=2;config.block={2,QwenPlanOutput::terminal};
    config.block.execution=1;config.block.kernel=2;config.priming=255;
    SerialSessionContext session;session.state_layout_identity=1;
    session.next_position=session.committed_tokens=2;
    session.arithmetic_lineage=prepare_prefill_chunk_lineage(session.arithmetic_lineage,0,2,1,2,1);
    const auto make_store=[] {
        return std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{8192,{},0},[](std::uint64_t n) {
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[n]{},std::default_delete<std::byte[]>()),n};
        });
    };
    const auto make_adapter=[&](const std::shared_ptr<PrefixStateCache>& store) {
        auto adapter=std::make_unique<HipPrefixStateCacheSession>(store,id,2,2,ModelContract{},layout,memory);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(target.data()),1,0);
        adapter->add_rows(reinterpret_cast<std::uintptr_t>(mtp.data()),1,1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&fixed),1);
        adapter->add_fixed_device(reinterpret_cast<std::uintptr_t>(&held),1,"mtp.held");
        adapter->set_plan(config,8,true);
        adapter->attach_capture_pool(true);
        adapter->set_retention(true);
        return adapter;
    };
    // Prepares, submits and commits one selected capture; its completion event is left pending.
    const auto submit=[&](HipPrefixStateCacheSession& adapter) {
        operations.clear();
        auto d=adapter.try_prepare_capture(session,tokens,producer,true,ordered);
        require(bool(d),"publication: snapshot prepared");
        pump(producer);
        d->submit_predictor(predictor);
        pump(predictor);
        d->commit(true);
        return d;
    };
    bool injected=true;
    for(int n=0;injected;++n) {
        require(n<10000,"publication: the allocation loop terminates");
        auto store=make_store();
        auto adapter=make_adapter(store);
        auto d=submit(*adapter);
        pump(d->download);
        prefix_test_fail_after=n;
        bool threw=false;
        try {PrefixAsyncCapture::reap();} catch(...) {threw=true;}
        injected=prefix_test_fail_after<0;
        prefix_test_fail_after=-1;
        const auto refusal=adapter->request().capture_refusal;
        const bool published=store->counters().inserted==1U;
        require(!threw,"publication: a host allocation failure after a proven fence never escapes the reaper");
        require(!PrefixAsyncCapture::slot && store->counters().staging_bytes==0,
            "publication: a refused publication retires its capture and clears the staging slot");
        require(published ? refusal.empty() : refusal=="prefix-capture-allocation-failed",
            "publication: the checkpoint is published or refused by name (prefix-capture-allocation-failed)");
        d.reset();
        if(!published) {
            // Generation continues and the next capture of the same prompt publishes.
            auto next=make_adapter(store);
            auto again=submit(*next);
            pump(again->download);
            PrefixAsyncCapture::reap();
            require(store->counters().inserted==1U && next->request().capture_refusal.empty() && !PrefixAsyncCapture::slot,
                "publication: the capture after a refused publication publishes");
        }
    }
    // Every host allocation of the capture preparation fails in turn: before any snapshot copy is submitted the capture
    // is refused by name and generation continues; after submission the fail-stop contract applies (in this shim
    // only its own queue allocates there).
    injected=true;
    for(int n=0;injected;++n) {
        require(n<10000,"prepare: the allocation loop terminates");
        auto store=make_store();
        auto adapter=make_adapter(store);
        operations.clear();
        decltype(adapter->try_prepare_capture(session,tokens,producer,true,ordered)) d;
        bool threw=false;
        prefix_test_fail_after=n;
        try {d=adapter->try_prepare_capture(session,tokens,producer,true,ordered);} catch(const std::bad_alloc&) {threw=true;}
        injected=prefix_test_fail_after<0;
        prefix_test_fail_after=-1;
        const bool submitted=PrefixAsyncCapture::slot && PrefixAsyncCapture::slot->started;
        require(!threw || submitted,"prepare: a host allocation failure before submission never escapes the capture");
        if(threw) {PrefixAsyncCapture::slot.reset();operations.clear();continue;}
        if(!d) {
            require(adapter->request().capture_refusal=="prefix-capture-allocation-failed" && !PrefixAsyncCapture::slot,
                "prepare: an unsubmitted capture refused for host memory is named (prefix-capture-allocation-failed)");
            continue;
        }
        pump(producer);
        d->submit_predictor(predictor);
        pump(predictor);
        d->commit(true);
        pump(d->download);
        PrefixAsyncCapture::reap();
        require(store->counters().inserted==1U && !PrefixAsyncCapture::slot,"prepare: a prepared capture publishes");
    }
    {
        // Late budget refusal: the event is still pending when the prompt completes.
        auto store=make_store();
        auto adapter=make_adapter(store);
        auto d=submit(*adapter);
        PrefixAsyncCapture::reap();
        require(bool(PrefixAsyncCapture::slot),"late refusal: the download is still pending at prompt completion");
        const auto at_prompt_end=adapter->request().capture_refusal;
        const auto receipt=adapter->request_handle();
        prefix_test_refuse_metadata(*store);
        pump(d->download);
        PrefixAsyncCapture::reap();
        require(at_prompt_end.empty() && store->counters().inserted==0 && !PrefixAsyncCapture::slot,
            "late refusal: nothing was refused at prompt end and the publication is refused at the reap");
        require(receipt && receipt->capture_refusal=="prefix-capture-budget",
            "late refusal: a budget refusal decided after prompt completion is named on the request's kept receipt");
    }
    {
        // A selected capture cancelled at its commit, with no earlier refusal, is named on its request.
        auto store=make_store();
        auto adapter=make_adapter(store);
        operations.clear();
        auto d=adapter->try_prepare_capture(session,tokens,producer,true,ordered);
        require(bool(d),"commit: snapshot prepared");
        pump(producer);
        d->submit_predictor(predictor);
        pump(predictor);
        d->commit(false);
        pump(d->download);
        PrefixAsyncCapture::reap();
        require(adapter->request().capture_refusal=="prefix-capture-frontier-incomplete" &&
            store->counters().inserted==0 && !PrefixAsyncCapture::slot,
            "commit: a selected capture cancelled at commit is named (prefix-capture-frontier-incomplete)");
    }
    // cx-revcache10/11 receipt check: the request ends while its capture's download is still pending, and the publication
    // is refused at the reap (budget). The receipt read at prompt end holds no refusal yet. The request's terminal read
    // (PrefixAsyncCapture::terminal_refusal, bound by the batch's finish(Slot&), the single runner's and the CLI
    // follow-up's end) settles its own capture before reading the kept receipt, then completes through an HTTP-shaped
    // adapter (serve::deliver_completion). n = -1 runs without a
    // fault; then every host allocation from the request's end fails in turn (N = 0, 1, ...; one-shot): the request
    // ends exactly once, and its response names the refusal or is the reserved failure, never a silent success.
    {
        namespace serve=strix::serve;
        bool more=true;
        for(int n=-1;more;++n) {
            require(n<10000,"terminal settle: the allocation loop terminates");
            auto store=make_store();
            auto adapter=make_adapter(store);
            auto d=submit(*adapter);
            PrefixAsyncCapture::reap();
            require(bool(PrefixAsyncCapture::slot),"terminal settle: the download is still pending at the request's end");
            const auto receipt=adapter->request_handle();
            require(receipt->capture_refusal.empty(),"terminal settle: the prompt-end snapshot holds no refusal yet");
            prefix_test_refuse_metadata(*store);
            serve::ReservedCompletion<serve::GenerationStats> reserve;  // admission
            unsigned completions=0;
            serve::GenerationStats stats;
            std::string error;
            std::string_view refusal;
            bool escaped=false;
            prefix_test_fail_after=n;
            try {
                refusal=PrefixAsyncCapture::terminal_refusal(receipt.get());
                serve::deliver_completion(reserve,[&](serve::GenerationStats& s,std::string&) {
                    if(!refusal.empty()) s.engine_extra.emplace_back("state_cache_capture_refusal",serve::Json(refusal).dump());
                },[&](serve::GenerationStats s,std::string e) {++completions;stats=std::move(s);error=std::move(e);});
            } catch(const std::bad_alloc&) {escaped=true;}
            more=n<0 || prefix_test_fail_after<0;
            prefix_test_fail_after=-1;
            require(!escaped && completions==1U,"terminal settle: the request ends exactly once, whichever allocation fails");
            require(!PrefixAsyncCapture::slot && store->counters().inserted==0,
                "terminal settle: the request's own capture is resolved before its receipt is read");
            require(refusal=="prefix-capture-budget" || refusal=="prefix-capture-allocation-failed",
                "terminal settle: a publication refused after the request's last step is named on its receipt");
            const bool named=std::ranges::any_of(stats.engine_extra,[&](const auto& e) {
                return e.first=="state_cache_capture_refusal" && e.second=="\""+std::string(refusal)+"\"";});
            require(error.empty() ? named : error==serve::unavailable_completion_receipt && stats.error_status==500,
                "terminal settle: the response names the refusal, or is the reserved failure");
        }
    }
    snapshot_shim=false;operations.clear();
}

// cx-revcache9 HIGH 1: the terminal path of the private HTTP batch. Two retired requests and one that ran to its end
// complete through serve::deliver_completion with an adapter shaped like the HTTP one (JSON receipts, numbers, the
// completion error). Every host allocation from the start of the retirement fails in turn (N = 0, 1, ...; one-shot):
// each request ends exactly once (its ticket is never lost), every retired request ends as a failure (nonempty error,
// HTTP 500), the finished request ends with its full receipt or as the reserved failure, and retired lanes stay
// retired. The ticket model allocates nothing (as the shared native completion).
void terminal_completion_allocation_tests() {
    namespace serve=strix::serve;
    struct Result {std::string finish="length",error;std::string_view capture_refusal;std::uint64_t position=0;bool execution_failed=false;};
    struct Ticket {unsigned completions=0;serve::GenerationStats stats;std::string error;};
    struct Lane {
        bool poisoned=false,retired=false,due=false,active=true;
        Result result;
        std::function<void(const Result&)> on_finish;
        Ticket ticket;
    };
    bool injected=true;
    for(int n=0;injected;++n) {
        require(n<10000,"terminal: the allocation loop terminates");
        std::array<Lane,3> lanes{};
        lanes[0].poisoned=lanes[1].poisoned=true;
        lanes[2].result.capture_refusal="prefix-capture-budget";
        lanes[2].result.position=12;
        for(auto& lane:lanes) {
            // Admission: the reserve is allocated with the request, before any fault.
            auto reserve=std::make_shared<serve::ReservedCompletion<serve::GenerationStats>>();
            lane.on_finish=[&ticket=lane.ticket,reserve](const Result& r) {
                serve::deliver_completion(*reserve,[&](serve::GenerationStats& stats,std::string& error) {
                    stats.engine_extra.emplace_back("profile",serve::Json(std::string_view("fast")).dump());
                    if(!r.capture_refusal.empty())
                        stats.engine_extra.emplace_back("state_cache_capture_refusal",serve::Json(r.capture_refusal).dump());
                    stats.engine_extra.push_back({"final_state_position",std::to_string(r.position)});
                    stats.finish=r.finish;
                    if(r.finish=="execution_failure") stats.error_status=500;
                    error=serve::completion_error(stats,r.execution_failed,r.error);
                },[&ticket](serve::GenerationStats stats,std::string error) {
                    ++ticket.completions;ticket.stats=std::move(stats);ticket.error=std::move(error);
                });
            };
        }
        prefix_test_fail_after=n;
        try {
            strix::serve::retire_failed_slots(lanes,[](const Lane& l) noexcept {return l.poisoned && !l.retired;},
                [](Lane& l) noexcept {l.retired=l.due=true;l.active=false;},
                [](Lane& l) {
                    if(!l.due) return;
                    l.due=false;
                    auto finish=std::move(l.on_finish);
                    l.on_finish={};
                    strix::serve::end_failed_request([&l]() noexcept {l.result.execution_failed=true;},
                        [&l] {
                            l.result.finish="execution_failure";
                            l.result.error=std::string("prefix restore: fence indeterminate on a retired lane");
                        },
                        [&] {if(finish) finish(l.result);});
                });
        } catch(const std::bad_alloc&) {}
        // The request that ran to its end: its callback is taken out before it runs (finish(Slot&)).
        {
            auto finish=std::move(lanes[2].on_finish);
            lanes[2].on_finish={};
            try {if(finish) finish(lanes[2].result);} catch(const std::bad_alloc&) {}
        }
        injected=prefix_test_fail_after<0;
        prefix_test_fail_after=-1;
        for(const auto& lane:lanes) require(lane.ticket.completions==1U && !lane.on_finish,
            "terminal: every request ends exactly once, whichever allocation fails");
        for(std::size_t k=0;k<2;++k)
            require(lanes[k].retired && !lanes[k].ticket.error.empty() && lanes[k].ticket.stats.error_status==500 &&
                lanes[k].ticket.stats.finish=="execution_failure",
                "terminal: a retired request always ends as a failure (nonempty error, HTTP 500)");
        const auto& done=lanes[2].ticket;
        const bool receipt=std::ranges::any_of(done.stats.engine_extra,[](const auto& e) {
            return e.first=="state_cache_capture_refusal" && e.second=="\"prefix-capture-budget\"";});
        require(!lanes[2].retired && (done.error.empty() ? receipt && done.stats.finish=="length" :
            done.error==serve::unavailable_completion_receipt && done.stats.error_status==500),
            "terminal: a finished request ends with its named receipt, or as the reserved failure, never without it");
    }
}

// A synchronous capture (after_block, certified store) under host allocation failure: every allocation from the start
// of the capture fails in turn (N = 0, 1, ...; one-shot). Generation never fails, nothing unresolved is freed or
// quarantined, and the checkpoint is published or refused by name (prefix-capture-allocation-failed).
void sync_publication_allocation_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    const auto id=sha256_bytes(std::as_bytes(std::span("sync-publication",16)));
    SerialSessionStateLayout layout;layout.layout_identity=1;layout.context_tokens=2;
    SessionStateMemoryBinding memory;memory.layout_identity=1;
    bool injected=true;
    for(int n=0;injected;++n) {
        require(n<10000,"sync publication: the allocation loop terminates");
        queued=freed_pending=allocation_failure=false;calls=0;drain_error=copy_error=hipSuccess;copies_before_failure=UINT_MAX;
        pending_count=0;
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{4096,{},0},[](std::uint64_t bytes) {
            // Flags a freed buffer only if a queued copy still targets it (a buffer released before its first copy,
            // for example when its shared_ptr control block cannot be allocated, is no hazard).
            return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[bytes?bytes:1]{},[bytes](std::byte* p) {
                for(std::size_t k=0;k<pending_count;++k) {
                    const auto* d=static_cast<const std::byte*>(pending_destinations[k]);
                    if(d>=p && d<p+(bytes?bytes:1)) freed_pending=true;
                }
                delete[] p;
            }),bytes};
        });
        HipPrefixStateCacheSession capture(store,id,1,1,ModelContract{},layout,memory);
        capture.add_rows(1,1,0);capture.add_fixed_device(1,1);
        SerialSessionContext session;session.next_position=session.committed_tokens=1;session.state_layout_identity=1;
        const std::vector<std::uint32_t> tokens{1,2};
        const auto quarantined=PrefixDmaQuarantine::count.load();
        bool threw=false;
        prefix_test_fail_after=n;
        try {capture.after_block(session,tokens);} catch(...) {threw=true;}
        if(threw || freed_pending || PrefixDmaQuarantine::count.load()!=quarantined) {
            prefix_test_fail_after=-1;
            std::cerr<<"sync publication: n="<<n<<" threw="<<threw<<" freed_pending="<<freed_pending<<std::endl;
        }
        injected=prefix_test_fail_after<0;
        prefix_test_fail_after=-1;
        const auto refusal=capture.request().capture_refusal;
        const bool published=store->counters().inserted==1U;
        require(!threw && !freed_pending && PrefixDmaQuarantine::count.load()==quarantined,
            "sync publication: a host allocation failure never fails generation or frees an unresolved destination");
        require(published ? refusal.empty() : refusal=="prefix-capture-allocation-failed",
            "sync publication: the checkpoint is published or refused by name (prefix-capture-allocation-failed)");
    }
    queued=false;
}

void rtx_import_prefix_cache_tests() {
    using namespace strix;
    using namespace strix::decode_cli;
    queued=freed_pending=allocation_failure=false;calls=0;drain_error=copy_error=hipSuccess;copies_before_failure=UINT_MAX;
    snapshot_shim=true;
    const auto alloc=[](std::uint64_t bytes) {
        return PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[bytes?bytes:1]{},[](std::byte* p){delete[] p;}),bytes};
    };
    const auto id=sha256_bytes(std::as_bytes(std::span("rtx-import-cache",16)));
    SerialSessionStateLayout layout;layout.layout_identity=77;layout.context_tokens=16;
    SessionStateMemoryBinding memory;memory.layout_identity=77;
    std::array<std::byte,16*8> row_dev{};
    std::array<std::byte,32> fixed_dev{};
    const auto make_facts=[] {
        RtxStateImportFacts f;
        f.valid_union=PersistentState::none;
        return f;
    };
    const auto make_fresh=[] {
        SerialSessionContext s;
        s.state_layout_identity=77;s.execution_identity=11;s.runtime_compatibility_identity=22;
        return s;
    };
    const auto stage_import=[&](RtxStateImportRegistry& reg,const std::vector<std::uint32_t>& prefix,
                                std::uint8_t row_fill,std::uint8_t fixed_fill,
                                RtxStateProducer producer={101,202,303}) {
        const auto layout_ptr=reg.layout();
        RtxStateBeginRequest req;
        req.tokens=prefix;req.position=prefix.size();
        req.producer=producer;
        req.layout_identity=layout_ptr->layout_identity;
        const auto iid=reg.begin(req);
        const auto staging=reg.find(iid);
        std::vector<std::byte> rows_data(prefix.size()*8U,std::byte{row_fill});
        std::vector<std::byte> fixed_data(32U,std::byte{fixed_fill});
        RtxStateSegment segs[2]{staging->rows_segment(0,0,rows_data),staging->fixed_segment(0,0,fixed_data)};
        std::vector<std::byte> wire(rows_data);wire.insert(wire.end(),fixed_data.begin(),fixed_data.end());
        RtxStateChunkRecord rec;rec.seq=0;rec.digest=rtx_chunk_digest(wire);rec.wire_bytes=wire.size();
        staging->write_chunk(segs,rec);
        std::array<ModelContentIdentity,1> digests{rec.digest};
        reg.commit(iid,{1U,rows_data.size()+fixed_data.size(),rtx_manifest_digest(digests),false});
    };

    // 1) Turn 1 restores an eligible block-aligned RTX import AND inserts it into PrefixStateCache;
    //    Turn 2 hits PrefixStateCache directly without re-importing, and a pure-HIP session never sees it.
    {
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{64U<<10U,{},0},alloc);
        auto registry=std::make_shared<RtxStateImportRegistry>(alloc,2,0);
        HipPrefixStateCacheSession cache(store,id,4,4,ModelContract{},layout,memory);
        cache.add_rows(reinterpret_cast<std::uintptr_t>(row_dev.data()),8,0,"kv.L0");
        cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed_dev.data()),32,"recurrent_matrix");
        cache.set_rtx_facts(make_facts());
        const auto fresh=make_fresh();
        cache.enable_rtx_import(registry,fresh,true);
        std::uint64_t hooked_pos=0;
        cache.set_restore_hook([&](std::uint64_t p){hooked_pos=p;});

        const std::vector<std::uint32_t> turn1{10,11,12,13,14,15,16,17,99};
        const std::vector<std::uint32_t> prefix(turn1.begin(),turn1.begin()+8); // aligned to block_rows=4
        stage_import(*registry,prefix,0x5a,0xa5);
        require(registry->parked_prefix_length(turn1)==8U,"parked_prefix_length peeks without consuming");

        SerialSessionContext s1=fresh;
        row_dev.fill(std::byte{0});fixed_dev.fill(std::byte{0});
        const auto p1=cache.begin_request(s1,turn1);
        require(p1==8U && hooked_pos==8U,"turn 1 restored imported position 8");
        require(cache.request().rtx_import && cache.request().rtx_cached && !cache.request().rtx_cache_hit,
            "turn 1 committed imported state into HipPrefixStateCache");
        require(cache.request().captured_checkpoints==1U && store->counters().inserted==1U,
            "turn 1 recorded cached checkpoint in store");
        require(row_dev[0]==std::byte{0x5a} && row_dev[63]==std::byte{0x5a} && fixed_dev[0]==std::byte{0xa5},
            "turn 1 copied imported bytes to device");
        require(cache.rtx_cached_prefix_tokens(turn1)==8U,"thread-safe probe sees cached RTX prefix");
        require(registry->parked_prefix_length(turn1)==0U,"one-shot import was consumed");

        // Turn 2: extended prompt with no new RTX import parked -> hits PrefixStateCache!
        const std::vector<std::uint32_t> turn2{10,11,12,13,14,15,16,17,99,100,101};
        SerialSessionContext s2=fresh;
        row_dev.fill(std::byte{0});fixed_dev.fill(std::byte{0});hooked_pos=0;
        const auto p2=cache.begin_request(s2,turn2);
        require(p2==8U && hooked_pos==8U,"turn 2 restored position 8 from HipPrefixStateCache");
        require(cache.request().rtx_import && cache.request().rtx_cache_hit,
            "turn 2 reported rtx_cache_hit without re-importing");
        require(row_dev[0]==std::byte{0x5a} && row_dev[63]==std::byte{0x5a} && fixed_dev[0]==std::byte{0xa5},
            "turn 2 restored identical bytes from PrefixStateCache");

        // Isolation: a pure-HIP session without rtx_registry_ on the SAME store must NOT see the foreign entry.
        HipPrefixStateCacheSession pure_hip(store,id,4,4,ModelContract{},layout,memory);
        pure_hip.add_rows(reinterpret_cast<std::uintptr_t>(row_dev.data()),8,0,"kv.L0");
        pure_hip.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed_dev.data()),32,"recurrent_matrix");
        SerialSessionContext s3=fresh;
        require(pure_hip.begin_request(s3,turn2)==0U,"pure HIP session never matches foreign RTX cache identity");
    }

    // 2) Eligibility guards: non-block-aligned position, retain=false (no_store), and tiny budget never fail Turn 1.
    {
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{64U<<10U,{},0},alloc);
        auto registry=std::make_shared<RtxStateImportRegistry>(alloc,2,0);
        HipPrefixStateCacheSession cache(store,id,4,4,ModelContract{},layout,memory);
        cache.add_rows(reinterpret_cast<std::uintptr_t>(row_dev.data()),8,0,"kv.L0");
        cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed_dev.data()),32,"recurrent_matrix");
        cache.set_rtx_facts(make_facts());
        const auto fresh=make_fresh();
        cache.enable_rtx_import(registry,fresh,true);

        // Unaligned position 5 (% 4 != 0): restores cleanly, not inserted into cache.
        const std::vector<std::uint32_t> unaligned{1,2,3,4,5,6};
        stage_import(*registry,{1,2,3,4,5},0x11,0x22);
        SerialSessionContext s_un=fresh;
        require(cache.begin_request(s_un,unaligned)==5U && !cache.request().rtx_cached && store->counters().inserted==0U,
            "unaligned import restores without caching");

        // no_store (retain=false): restores cleanly, not inserted into cache.
        const std::vector<std::uint32_t> aligned{1,2,3,4,5};
        stage_import(*registry,{1,2,3,4},0x33,0x44);
        cache.set_retention(false);
        SerialSessionContext s_ns=fresh;
        require(cache.begin_request(s_ns,aligned)==4U && !cache.request().rtx_cached && store->counters().inserted==0U,
            "no_store import restores without caching");
    }
    {
        // Tiny budget (16 bytes): reserve fails cleanly, Turn 1 still restores without throwing.
        auto tiny=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{16U,{},0},alloc);
        auto registry=std::make_shared<RtxStateImportRegistry>(alloc,2,0);
        HipPrefixStateCacheSession cache(tiny,id,4,4,ModelContract{},layout,memory);
        cache.add_rows(reinterpret_cast<std::uintptr_t>(row_dev.data()),8,0,"kv.L0");
        cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed_dev.data()),32,"recurrent_matrix");
        cache.set_rtx_facts(make_facts());
        const auto fresh=make_fresh();
        cache.enable_rtx_import(registry,fresh,true);
        const std::vector<std::uint32_t> tiny_prompt{1,2,3,4,5};
        stage_import(*registry,{1,2,3,4},0x77,0x88);
        SerialSessionContext s_tiny=fresh;
        require(cache.begin_request(s_tiny,tiny_prompt)==4U && cache.request().rtx_import && !cache.request().rtx_cached,
            "budget-full import restores cleanly without throwing");
    }

    // 3) Producer isolation (P1-4): [0,2T) from Producer A then [0,4T) from Producer B must NEVER
    //    mix A's [0,2T) segments with B's [2T,4T) segments/fixed state. Same producer DOES reuse segments.
    {
        auto store=std::make_shared<PrefixStateCache>(PrefixStateCachePolicy{256U<<10U,{},0},alloc);
        auto registry=std::make_shared<RtxStateImportRegistry>(alloc,2,0,4);
        std::array<std::byte,128> row16{}; // 16 rows * 8 bytes
        std::array<std::byte,32> fixed16{};
        SerialSessionStateLayout layout16;layout16.layout_identity=77;layout16.context_tokens=32;
        SessionStateMemoryBinding mem16;mem16.layout_identity=77;
        HipPrefixStateCacheSession cache(store,id,4,4,ModelContract{},layout16,mem16);
        cache.add_rows(reinterpret_cast<std::uintptr_t>(row16.data()),8,0,"kv.L0");
        cache.add_fixed_device(reinterpret_cast<std::uintptr_t>(fixed16.data()),32,"recurrent_matrix");
        cache.set_rtx_facts(make_facts());
        const auto fresh=make_fresh();
        cache.enable_rtx_import(registry,fresh,true);

        const std::vector<std::uint32_t> prompt_long{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,99};
        const std::vector<std::uint32_t> prefix_2t(prompt_long.begin(),prompt_long.begin()+8);
        const std::vector<std::uint32_t> prefix_4t(prompt_long.begin(),prompt_long.begin()+16);
        const RtxStateProducer prod_a{101,202,303};
        const RtxStateProducer prod_b{999,202,303}; // differs in numerical identity

        // Import [0,2T) from Producer A (0x11 / 0x22).
        stage_import(*registry,prefix_2t,0x11,0x22,prod_a);
        SerialSessionContext sa=fresh;
        row16.fill(std::byte{0});fixed16.fill(std::byte{0});
        require(cache.begin_request(sa,prompt_long)==8U && cache.request().rtx_cached,
            "producer A [0,2T) imported and cached");

        // Import [0,4T) from Producer B (0x77 / 0x88): must NOT reuse Producer A's [0,2T) segments!
        stage_import(*registry,prefix_4t,0x77,0x88,prod_b);
        SerialSessionContext sb=fresh;
        row16.fill(std::byte{0});fixed16.fill(std::byte{0});
        require(cache.begin_request(sb,prompt_long)==16U && cache.request().rtx_cached,
            "producer B [0,4T) imported and cached");
        require(cache.request().captured_segment_bytes==16U*8U,
            "producer B captured all 4 segments without reusing producer A's segments");

        // Turn 2: restore from cache -> must get pure Producer B state (all 16 rows == 0x77, fixed == 0x88)!
        SerialSessionContext s_hit=fresh;
        row16.fill(std::byte{0});fixed16.fill(std::byte{0});
        require(cache.begin_request(s_hit,prompt_long)==16U && cache.request().rtx_cache_hit,
            "turn 2 hits producer B [0,4T) checkpoint");
        require(row16[0]==std::byte{0x77} && row16[63]==std::byte{0x77} && row16[64]==std::byte{0x77} &&
                row16[127]==std::byte{0x77} && fixed16[0]==std::byte{0x88},
            "cached state has pure producer B rows (no hybrid from producer A)");
        require(s_hit.arithmetic_lineage.intervals.size()==1U &&
                s_hit.arithmetic_lineage.intervals[0].numerical_plan_identity==999U,
            "cached lineage matches producer B");

        // Same producer A importing [0,4T) DOES reuse its own [0,2T) segments (only 2 new blocks captured).
        stage_import(*registry,prefix_4t,0x11,0x22,prod_a);
        SerialSessionContext sa2=fresh;
        require(cache.begin_request(sa2,prompt_long)==16U && cache.request().rtx_cached,
            "producer A [0,4T) imported and cached");
        require(cache.request().captured_segment_bytes==8U*8U,
            "same producer reuses its own [0,2T) segments and captures only [2T,4T)");

        // 4) Thread-safe rtx_cached_prefix_tokens (P2 data race): concurrent set_request_prefill on engine thread
        //    must not race with rtx_cached_prefix_tokens on HTTP threads.
        std::atomic<bool> done{false};
        RequestPrefillPolicy policy;
        policy.option_mask=1U;
        std::thread writer([&] {
            for (int i=0; i<2000; ++i) {
                cache.set_request_prefill((i & 1) ? &policy : nullptr);
            }
            cache.set_request_prefill(nullptr);
            done.store(true,std::memory_order_release);
        });
        while (!done.load(std::memory_order_acquire)) {
            require(cache.rtx_cached_prefix_tokens(prompt_long)==16U,
                "concurrent rtx_cached_prefix_tokens stays race-free and exact");
        }
        writer.join();
    }
    snapshot_shim=false;
    queued=false;
}
