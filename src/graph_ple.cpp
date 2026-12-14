#include "strix/graph_ple.hpp"
#include "strix/ple_table.hpp"
#include <array>
#include <limits>
#include <stdexcept>

namespace strix {
namespace {
struct Range { std::uintptr_t base; std::uint64_t bytes; };
void check(Range r, std::uint64_t bytes, std::uint64_t alignment) {
    if (!r.base || r.base % alignment || r.bytes < bytes ||
        r.bytes > std::numeric_limits<std::uintptr_t>::max() - r.base)
        throw std::invalid_argument("graph PLE range is invalid");
}
}
void validate_graph_ple_bindings(const PleHistoryHashContract& h, std::uint32_t vocabulary,
    std::uint64_t context, const RuntimeTensorBinding& table,
    const GraphDynamicArguments& args, const ExecutionMemoryBinding& status,
    const ExecutionBufferAddress& gathered, const ExecutionMemoryBinding& previous,
    const ExecutionMemoryBinding& next, std::uint32_t table_type, bool resident_history) {
    const auto table_row_bytes = ple_resident_row_bytes(table_type, h.head_dim);
    if (!table_row_bytes)
        throw std::invalid_argument("graph PLE resident gather admits BF16, Q8_0, Q5_1 or IQ4_NL tables only");
    if (h.ngram_size < 2 || h.ngram_size > PleHistoryHashContract::maximum_ngram ||
        !h.heads_per_ngram || h.head_count != (h.ngram_size - 1) * h.heads_per_ngram ||
        h.head_count > PleHistoryHashContract::maximum_heads || !h.head_dim || h.head_dim > 256 ||
        h.row_bytes != static_cast<std::uint64_t>(h.head_dim) * 2 || !vocabulary ||
        h.eos_token_id >= vocabulary || !context || !h.minimum_table_rows ||
        h.minimum_table_rows > std::numeric_limits<std::uint64_t>::max() / h.row_bytes ||
        h.minimum_table_rows > std::numeric_limits<std::uint64_t>::max() / table_row_bytes)
        throw std::invalid_argument("graph PLE hash geometry is invalid");
    for (std::uint32_t i = 0; i < h.head_count; ++i)
        if (!h.head_vocab_sizes[i] || h.head_offsets[i] >= h.minimum_table_rows ||
            h.head_vocab_sizes[i] > h.minimum_table_rows - h.head_offsets[i])
            throw std::invalid_argument("graph PLE head table range is invalid");
    const auto execution = args.memory.execution_identity;
    if (args != bind_graph_inputs(graph_input_layout(1), args.memory) ||
        (table.storage != RuntimeTensorStorage::resident && table.storage != RuntimeTensorStorage::repacked_cache) ||
        !table.allocation_generation || !gathered.allocation_generation || !gathered.use.generation ||
        !execution || status.execution_identity != execution || previous.execution_identity != execution ||
        next.execution_identity != execution || !status.allocation_generation ||
        !previous.allocation_generation || !next.allocation_generation)
        throw std::invalid_argument("graph PLE resource identity is invalid");
    const std::array<Range, 6> ranges{{{table.address, table.bytes},
        {args.memory.arena_base, args.memory.arena_bytes}, {status.arena_base, status.arena_bytes},
        {gathered.address, gathered.bytes}, {previous.arena_base, previous.arena_bytes},
        {next.arena_base, next.arena_bytes}}};
    check(ranges[0], h.minimum_table_rows * table_row_bytes, 2);
    check(ranges[1], graph_input_layout(1).bytes, 8);
    check(ranges[2], 4, 4);
    check(ranges[3], h.head_count * h.row_bytes, 2);
    check(ranges[4], (h.ngram_size - 1ULL) * 4, 4);
    check(ranges[5], (h.ngram_size - 1ULL) * 4, 4);
    // Device-resident history: one buffer that the history kernel advances in place after the gather has
    // read it. It must be exactly one binding; any other overlap of the two views stays refused.
    if (resident_history && (previous.arena_base != next.arena_base || previous.arena_bytes != next.arena_bytes ||
            previous.allocation_generation != next.allocation_generation))
        throw std::invalid_argument("graph PLE resident history must be one in-place binding");
    for (std::size_t i = 0; i < ranges.size(); ++i)
        for (std::size_t j = i + 1; j < ranges.size(); ++j)
            if (!(resident_history && i == 4 && j == 5) &&
                ranges[i].base < ranges[j].base + ranges[j].bytes &&
                ranges[j].base < ranges[i].base + ranges[i].bytes)
                throw std::invalid_argument("graph PLE views must be disjoint");
}

ple_device::GraphModeDecision assess_graph_ple_mode(const ExecutionRuntimeResources& resources,
    const PleHistoryHashContract& model_contract, bool launcher_device_path, bool host_prefix_allowed) {
    ple_device::GraphModeInput in;
    in.host_prefix_allowed = host_prefix_allowed;
    in.host_lookup = resources.ple_embedding_lookup != nullptr;
    in.host_contract = resources.ple_history_hash_contract != nullptr;
    in.host_prefetch = resources.ple_prefetch != nullptr;
    in.prefetch_active = resources.ple_prefetch != nullptr && resources.ple_prefetch->active;
    in.launcher_device_path = launcher_device_path;
    in.head_dim = model_contract.head_dim;
    in.model_contract_identity = ple_history_hash_contract_identity(model_contract);
    if (in.host_contract)
        in.host_contract_identity = ple_history_hash_contract_identity(*resources.ple_history_hash_contract);
    if (resources.model_manifest && resources.model_weights) {
        const auto& tensors = resources.model_manifest->tensors;
        std::size_t tables = 0;
        for (std::size_t index = 0; index < tensors.size(); ++index) {
            if (tensors[index].role != TensorRole::ngram_table) continue;
            ++tables;
            const auto& manifest = tensors[index];
            in.table_type = manifest.ggml_type;
            // A table of another width or with too few rows is reported as a format the device cannot gather.
            if (manifest.dimensions.size() != 2 || manifest.dimensions[0] != model_contract.head_dim ||
                manifest.dimensions[1] < model_contract.minimum_table_rows)
                in.head_dim = 0;
            for (const auto& binding : resources.model_weights->tensors)
                if (binding.tensor_index == index)
                    in.table_resident = binding.address != 0 && binding.allocation_generation != 0 &&
                        (binding.storage == RuntimeTensorStorage::resident ||
                         binding.storage == RuntimeTensorStorage::repacked_cache);
        }
        if (tables != 1) in.table_resident = false;
    }
    return ple_device::graph_mode(in);
}

ExecutionRuntimeResources graph_ple_device_view(const ExecutionRuntimeResources& resources) {
    auto view = resources;
    view.ple_embedding_lookup = nullptr;
    view.ple_history_hash_contract = nullptr;
    view.ple_prefetch = nullptr;
    return view;
}
}
