#include "strix/serial_prefix_cache.hpp"
#include "strix/known_prefix_prefill.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace strix {

SerialPrefixProducerRecipe::SerialPrefixProducerRecipe(std::uint64_t serial,std::uint64_t kernel,
    std::uint64_t state,std::uint64_t state_reduction,std::uint64_t terminal,std::uint64_t terminal_reduction,
    std::uint32_t rows,std::uint64_t maximum_position)
    :serial_(serial),kernel_(kernel),state_(state),state_reduction_(state_reduction),terminal_(terminal),
     terminal_reduction_(terminal_reduction),maximum_position_(maximum_position),rows_(rows) {
    if(!serial_ || !kernel_ || !state_ || !state_reduction_ || !terminal_ || !terminal_reduction_ || rows_<2U || !maximum_position_)
        throw std::invalid_argument("prefix producer recipe requires validated nonzero plans and geometry");
}
SerialPrefixProducerRecipe SerialPrefixProducerRecipe::known_window(const CompiledSerialExecution& serial,
    const CompiledKnownPrefixWindow& state,const CompiledKnownPrefixWindow& terminal) {
    validate_compiled_known_prefix_window(state,serial);validate_compiled_known_prefix_window(terminal,serial);
    if(state.logical_rows!=terminal.logical_rows || state.output_policy!=KnownWindowOutputPolicy::state_only ||
        terminal.output_policy!=KnownWindowOutputPolicy::terminal_row)
        throw std::invalid_argument("prefix producer recipe requires matching state-only and terminal window plans");
    return {serial.execution_identity,serial.kernel_plan_identity,state.window_execution_identity,state.window_kernel_plan_identity,
        terminal.window_execution_identity,terminal.window_kernel_plan_identity,state.logical_rows,serial.max_position_embeddings};
}
SerialPrefixProducerRecipe SerialPrefixProducerRecipe::known_prefill(const CompiledSerialExecution& serial,
    const CompiledKnownPrefixPrefill& state,const CompiledKnownPrefixPrefill& terminal) {
    validate_compiled_known_prefix_prefill(state,serial);validate_compiled_known_prefix_prefill(terminal,serial);
    if(state.logical_rows!=terminal.logical_rows || state.output_policy!=KnownWindowOutputPolicy::state_only ||
        terminal.output_policy!=KnownWindowOutputPolicy::terminal_row)
        throw std::invalid_argument("prefix producer recipe requires matching state-only and terminal prefill plans");
    return {serial.execution_identity,serial.kernel_plan_identity,state.prefill_execution_identity,state.prefill_kernel_plan_identity,
        terminal.prefill_execution_identity,terminal.prefill_kernel_plan_identity,state.logical_rows,serial.max_position_embeddings};
}
std::uint64_t SerialPrefixProducerRecipe::maximum_history_intervals(std::uint64_t n) const {
    if(!n || n>maximum_position_) throw std::invalid_argument("prefix recipe metadata bound exceeds admitted model positions");
    return n/rows_+(n%rows_!=0U?1U:0U);
}
bool SerialPrefixProducerRecipe::matches_history(const ArithmeticLineage& history,std::uint64_t n) const noexcept {
    if(!n || n>maximum_position_ || !arithmetic_lineage_valid(history,n)) return false;
    const auto chunks=n/rows_,tail=n%rows_;
    if(history.intervals.size()!=chunks+(tail?1U:0U)) return false;
    for(std::uint64_t i=0;i<chunks;++i) {
        const auto& r=history.intervals[static_cast<std::size_t>(i)];
        const auto terminal=tail==0U && i+1U==chunks;
        if(r.begin!=i*rows_ || r.end!=(i+1U)*rows_ || r.producer!=ArithmeticProducer::prefill_chunk ||
            r.numerical_plan_identity!=(terminal?terminal_:state_) ||
            r.reduction_plan_identity!=(terminal?terminal_reduction_:state_reduction_) ||
            r.state_update_identity!=(terminal?terminal_:state_)) return false;
    }
    if(tail) {
        const auto& r=history.intervals.back();
        if(r.begin!=chunks*rows_ || r.end!=n || r.producer!=ArithmeticProducer::serial_row ||
            r.numerical_plan_identity!=serial_ || r.reduction_plan_identity!=kernel_ || r.state_update_identity!=serial_) return false;
    }
    return true;
}

SerialPrefixCacheEntry
SerialPrefixCacheEntry::capture(
    const ModelContract& model,
    std::span<const std::uint32_t> prefix_tokens,
    const SerialSessionContext& session,
    const SerialSessionStateLayout& state_layout,
    const SessionStateMemoryBinding& state_memory,
    RuntimeMemoryAllocator& allocator,
    AllocationGenerationSource& generations,
    SessionSnapshotTransferBackend& backend,
    std::uint64_t alignment, std::optional<SerialPrefixGreedyFrontier> greedy_frontier,
    SessionSnapshotPolicy policy) {
    if (session.health !=
            SerialSessionHealth::ready) {
        throw std::invalid_argument(
            "serial prefix cache capture requires a ready session");
    }
    if (prefix_tokens.empty()) {
        throw std::invalid_argument(
            "serial prefix cache capture requires a non-empty prefix");
    }
    if (session.execution_identity == 0 ||
        session.runtime_compatibility_identity == 0 ||
        session.state_layout_identity == 0 ||
        session.state_layout_identity !=
            state_layout.layout_identity) {
        throw std::invalid_argument(
            "serial prefix cache capture requires matching session identities");
    }
    if (session.next_position !=
            prefix_tokens.size() ||
        session.committed_tokens !=
            prefix_tokens.size()) {
        throw std::invalid_argument(
            "serial prefix cache capture requires a fully committed prefix");
    }

    if(greedy_frontier && (!greedy_frontier->model_content.valid() ||
        greedy_frontier->vocabulary_size!=model.vocab_size || greedy_frontier->pending_token>=model.vocab_size))
        throw std::invalid_argument("serial prefix greedy frontier has invalid model, vocabulary or token");

    validate_session_snapshot_policy(policy);
    SerialSessionSnapshotRequest request;
    request.policy = policy;
    request.compiled_execution_identity =
        session.execution_identity;
    request.runtime_compatibility_identity =
        session.runtime_compatibility_identity;
    request.next_position =
        session.next_position;
    request.committed_tokens =
        session.committed_tokens;
    request.state =
        session.state;
    request.alignment =
        alignment;

    auto snapshot =
        build_serial_session_snapshot_plan(
            model,
            state_layout,
            request);
    const bool occupied_kv = policy == SessionSnapshotPolicy::occupied_kv_v1;
    auto prefix =
        make_serial_prefix_snapshot(
            prefix_tokens,
            snapshot,
            session.arithmetic_lineage,
            occupied_kv);
    auto memory =
        SessionSnapshotMemoryOwner::allocate(
            snapshot,
            allocator,
            generations);

    capture_serial_prefix_snapshot(
        prefix,
        session,
        state_layout,
        state_memory,
        memory.binding(),
        backend,
        occupied_kv ? &model : nullptr);

    SerialPrefixCacheEntry entry;
    entry.prefix_ =
        std::move(prefix);
    entry.greedy_frontier_=std::move(greedy_frontier);
    entry.memory_ =
        std::move(memory);
    return entry;
}

void SerialPrefixCacheEntry::restore(
    SerialSessionContext& session,
    const ModelContract& model,
    const SerialSessionStateLayout& state_layout,
    const SessionStateMemoryBinding& state_memory,
    SessionSnapshotTransferBackend& backend,
    std::span<const std::uint32_t> requested_prefix,
    const ArithmeticLineage* requested_history) const {
    if (!valid()) {
        throw std::logic_error(
            "serial prefix cache entry is not initialized");
    }

    if (!try_restore(session, model, state_layout, state_memory, backend, requested_prefix, requested_history)) {
        throw std::invalid_argument("serial prefix cache miss for requested tokens/runtime/arithmetic history");
    }
}

bool SerialPrefixCacheEntry::matches(
    std::span<const std::uint32_t> requested_prefix,
    std::uint64_t execution_identity,
    std::uint64_t runtime_compatibility_identity,
    std::uint64_t state_layout_identity,
    const ArithmeticLineage* requested_history) const noexcept {
    return valid() && serial_prefix_snapshot_matches(prefix_, requested_prefix,
        execution_identity, runtime_compatibility_identity, state_layout_identity, requested_history);
}

bool SerialPrefixCacheEntry::try_restore(
    SerialSessionContext& session, const ModelContract& model,
    const SerialSessionStateLayout& state_layout, const SessionStateMemoryBinding& state_memory,
    SessionSnapshotTransferBackend& backend, std::span<const std::uint32_t> requested_prefix,
    const ArithmeticLineage* requested_history) const {
    if (!matches(requested_prefix, session.execution_identity, session.runtime_compatibility_identity,
                 session.state_layout_identity, requested_history)) { return false; }
    restore_serial_prefix_snapshot(session, model, state_layout, state_memory, memory_.binding(),
                                  backend, requested_prefix, prefix_, requested_history);
    return true;
}

namespace {
session::Policy serial_retention(std::size_t max_entries, std::uint64_t max_bytes) {
    if (!max_entries || !max_bytes)
        throw std::invalid_argument("serial prefix cache requires nonzero entry and snapshot budgets");
    session::Policy policy;
    policy.max_entries = max_entries;
    policy.max_bytes = max_bytes;
    policy.pin_leases = true;
    return policy;
}
} // namespace

SerialPrefixCache::SerialPrefixCache(std::size_t max_entries, std::uint64_t snapshot_byte_budget)
    : byte_budget_(snapshot_byte_budget), cache_(serial_retention(max_entries, snapshot_byte_budget)) {}

std::shared_ptr<const SerialPrefixCacheEntry> SerialPrefixCache::find(
    std::span<const std::uint32_t> tokens, std::uint64_t execution,
    std::uint64_t compatibility, std::uint64_t layout, const ArithmeticLineage* history) {
    return std::static_pointer_cast<const SerialPrefixCacheEntry>(cache_.lookup_owned([&](const void* value) {
        const auto& entry = *static_cast<const SerialPrefixCacheEntry*>(value);
        return entry.matches(tokens, execution, compatibility, layout, history) ? 1U : 0U;
    }));
}

std::shared_ptr<const SerialPrefixCacheEntry> SerialPrefixCache::find_longest_greedy(
    std::span<const std::uint32_t> requested,const ModelContentIdentity& content,std::uint64_t vocabulary,
    std::uint64_t execution,std::uint64_t compatibility,std::uint64_t layout) {
    if(!content.valid() || !vocabulary || requested.empty()) return {};
    return std::static_pointer_cast<const SerialPrefixCacheEntry>(cache_.lookup_owned([&](const void* value) -> std::uint64_t {
        const auto& entry = *static_cast<const SerialPrefixCacheEntry*>(value);
        const auto n = entry.prefix().prefix_tokens.size();
        const auto& frontier = entry.greedy_frontier();
        if(n>requested.size() || !frontier || frontier->model_content!=content ||
            frontier->vocabulary_size!=vocabulary || frontier->pending_token>=vocabulary ||
            !arithmetic_lineage_serial_only(entry.prefix().arithmetic_lineage,execution,static_cast<std::uint64_t>(n)) ||
            !entry.matches(requested.first(n),execution,compatibility,layout)) return 0;
        return n;
    }));
}

std::shared_ptr<const SerialPrefixCacheEntry> SerialPrefixCache::find_exact_greedy(
    std::span<const std::uint32_t> tokens,const ModelContentIdentity& content,std::uint64_t vocabulary,
    std::uint64_t execution,std::uint64_t compatibility,std::uint64_t layout,const SerialPrefixProducerRecipe& recipe) {
    if(!content.valid() || !vocabulary || tokens.empty() || recipe.execution_identity()!=execution) return {};
    return std::static_pointer_cast<const SerialPrefixCacheEntry>(cache_.lookup_owned([&](const void* value) {
        const auto& entry = *static_cast<const SerialPrefixCacheEntry*>(value);
        const auto& frontier = entry.greedy_frontier();
        if(entry.prefix().prefix_tokens.size()!=tokens.size() || !frontier || frontier->model_content!=content ||
            frontier->vocabulary_size!=vocabulary || frontier->pending_token>=vocabulary ||
            !recipe.matches_history(entry.prefix().arithmetic_lineage,static_cast<std::uint64_t>(tokens.size()))) return 0U;
        // Recorded history is admissible here ONLY after the independent,
        // compiled-plan-derived recipe above proves every interval and cut.
        return entry.matches(tokens,execution,compatibility,layout,&entry.prefix().arithmetic_lineage) ? 1U : 0U;
    }));
}

SerialPrefixCacheAdmission SerialPrefixCache::insert(
    SerialPrefixCacheEntry entry, std::shared_ptr<const void> actual_owner) {
    struct CandidateLifetime {
        std::shared_ptr<const void> owner;
        SerialPrefixCacheEntry& snapshot;
        ~CandidateLifetime() { snapshot = SerialPrefixCacheEntry{}; }
    } candidate_lifetime{actual_owner, entry};
    // Keep the allocator alive while discarding a rejected candidate as well.
    // Function-parameter destruction order must not decide resource lifetime.
    if (!entry.valid() || !actual_owner)
        throw std::invalid_argument("serial prefix cache insertion requires a valid snapshot and actual owner");
    const auto& prefix = entry.prefix();
    if (find(prefix.prefix_tokens, prefix.snapshot.compiled_execution_identity,
        prefix.snapshot.runtime_compatibility_identity, prefix.snapshot.state_layout_identity,
        &prefix.arithmetic_lineage)) return SerialPrefixCacheAdmission::already_present;
    const auto& memory = entry.memory();
    if (memory.device_section_bytes > std::numeric_limits<std::uint64_t>::max() - memory.host_section_bytes)
        return SerialPrefixCacheAdmission::snapshot_budget_exceeded;
    const auto bytes = memory.device_section_bytes + memory.host_section_bytes;
    if (bytes > byte_budget_) return SerialPrefixCacheAdmission::snapshot_budget_exceeded;
    struct RetainedEntry {
        // Destruction releases the snapshot before its allocator/resource owner.
        std::shared_ptr<const void> owner;
        SerialPrefixCacheEntry entry;
        RetainedEntry(std::shared_ptr<const void> value, SerialPrefixCacheEntry snapshot)
            : owner(std::move(value)), entry(std::move(snapshot)) {}
    };
    auto retained = std::make_shared<RetainedEntry>(std::move(actual_owner), std::move(entry));
    auto handle = std::shared_ptr<const SerialPrefixCacheEntry>(retained, &retained->entry);
    if (!cache_.admit_owned(std::move(handle), bytes)) return SerialPrefixCacheAdmission::pinned_capacity;
    return SerialPrefixCacheAdmission::inserted;
}

std::size_t SerialPrefixCache::evict_unpinned() noexcept {
    return cache_.evict_unpinned_owned();
}

}  // namespace strix
