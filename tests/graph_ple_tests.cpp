#include "strix/graph_ple.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/ple_table.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix;

static_assert(ple_resident_row_bytes(30U, 16U) == 32U && ple_resident_row_bytes(8U, 64U) == 68U);
static_assert(!ple_resident_row_bytes(8U, 16U) && ple_resident_row_bytes(7U, 64U) == 48U &&
              !ple_resident_row_bytes(7U, 16U) &&
              ple_resident_row_bytes(20U, 64U) == 36U && ple_stored_row_bytes(20U, 64U) == 36U);

// Host emulation of the device hash + gather kernel body (src/hip_ple_launcher.hip) for one row set:
// the same n-gram cut, mixing, head row and table addressing. Returns false where the kernel sets
// its status (invalid input or a non-finite Q8_0 / Q5_1 block header).
bool resident_gather(const PleHistoryHashContract& h, std::uint32_t type, std::span<const std::byte> table,
    std::uint32_t token, std::uint64_t position, std::span<const std::uint32_t> previous,
    std::uint32_t vocabulary, std::span<std::uint16_t> gathered) {
    std::uint64_t values[8]{token};
    bool cut = false;
    for (std::uint32_t shift = 1; shift < h.ngram_size; ++shift) {
        const auto value = position == 0 ? h.eos_token_id : previous[h.ngram_size - 1U - shift];
        if (value >= vocabulary) return false;
        cut = cut || value == h.eos_token_id;
        values[shift] = cut ? h.eos_token_id : value;
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(table.data());
    for (std::uint32_t element = 0; element < h.head_count * h.head_dim; ++element) {
        const auto head = element / h.head_dim;
        const auto ngram = head / h.heads_per_ngram + 2U;
        auto mixed = values[0] * h.multipliers[0];
        for (std::uint32_t shift = 1; shift < ngram; ++shift) mixed ^= values[shift] * h.multipliers[shift];
        const auto row = mixed % h.head_vocab_sizes[head] + h.head_offsets[head];
        const auto feature = element % h.head_dim;
        if (type == 30U) {
            const auto* word = bytes + (row * h.head_dim + feature) * 2U;
            gathered[element] = static_cast<std::uint16_t>(word[0] | (word[1] << 8U));
        } else if (type == 7U) {
            const auto* block = bytes + (row * (h.head_dim / 32U) + feature / 32U) * 24U;
            if (!weight::ggml_exact::q5_1_finite(block)) return false;
            gathered[element] =
                numeric::bf16_bits::float_to_bf16(weight::ggml_exact::q5_1_value(block, feature % 32U));
        } else {
            const auto* block = bytes + (row * (h.head_dim / 32U) + feature / 32U) * 34U;
            if ((weight::ggml_exact::load16(block) & 0x7c00U) == 0x7c00U) return false;
            gathered[element] =
                numeric::bf16_bits::float_to_bf16(weight::ggml_exact::q8_0_value(block, feature % 32U));
        }
    }
    return true;
}

std::vector<std::uint16_t> file_lookup(const PleHistoryHashContract& h, const PleHistoryHashResult& hash,
    const ManifestTensor& manifest, const RuntimeTensorBinding& mapping) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(h.head_count) * h.head_dim);
    FileMappedPleEmbeddingLookupBackend backend;
    const PleEmbeddingLookupRequest request{std::span<const std::uint64_t>(hash.row_ids.data(), hash.row_count),
        h.row_bytes, &manifest, &mapping};
    backend.finish(backend.start(request), std::as_writable_bytes(std::span(out)));
    return out;
}

// The resident gather of a Q8_0 or Q5_1 table gives the host file lookup's bits for the same token
// history: hash rows (hash_ple_token) and decoded BF16 rows (FileMappedPleEmbeddingLookupBackend).
void resident_matches_file_lookup(std::uint32_t type) {
    const std::size_t block_bytes = type == 7U ? 24U : 34U, headers = type == 7U ? 2U : 1U;
    PleHistoryHashContract h;
    h.ngram_size = 3; h.heads_per_ngram = 2; h.head_count = 4; h.head_dim = 64; h.row_bytes = 128;
    h.eos_token_id = 1;
    h.multipliers[0] = 0x9e3779b1ULL; h.multipliers[1] = 0x85ebca77ULL; h.multipliers[2] = 0xc2b2ae3dULL;
    const std::array<std::uint64_t, 4> vocab{5, 7, 3, 6};
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        h.head_offsets[i] = offset; h.head_vocab_sizes[i] = vocab[i]; offset += vocab[i];
    }
    h.minimum_table_rows = offset;
    std::vector<std::byte> table(static_cast<std::size_t>(h.minimum_table_rows * ple_resident_row_bytes(type, h.head_dim)));
    for (std::size_t block = 0; block < table.size() / block_bytes; ++block) {
        for (std::size_t header = 0; header < headers; ++header) {  // finite fp16 scale (and Q5_1 minimum, both signs)
            const auto bits = static_cast<std::uint16_t>((0x2c00U + (block * 0x95U + header * 0x331U) % 0x2400U) |
                                                         ((block + header) % 3U == 0U ? 0x8000U : 0U));
            table[block * block_bytes + header * 2U] = static_cast<std::byte>(bits & 255U);
            table[block * block_bytes + header * 2U + 1U] = static_cast<std::byte>(bits >> 8U);
        }
        for (std::size_t e = headers * 2U; e < block_bytes; ++e)
            table[block * block_bytes + e] = static_cast<std::byte>((e * 29U + block * 53U) % 256U);
    }
    ManifestTensor manifest;
    manifest.name = "per_layer_token_embd.weight";
    manifest.role = TensorRole::ngram_table;
    manifest.ggml_type = type;
    manifest.dimensions = {h.head_dim, h.minimum_table_rows};
    manifest.byte_size = table.size();
    RuntimeTensorBinding mapping;
    mapping.storage = RuntimeTensorStorage::file_mapped;
    mapping.address = reinterpret_cast<std::uintptr_t>(table.data());
    mapping.bytes = table.size();
    mapping.allocation_generation = 1;
    struct Case { std::uint32_t token; std::uint64_t position; std::array<std::uint32_t, 2> previous; };
    const std::array<Case, 5> cases{{{4, 0, {0, 0}}, {9, 3, {7, 2}}, {2, 5, {1, 8}}, {11, 6, {5, 1}}, {1, 7, {3, 3}}}};
    for (const auto& c : cases) {
        auto previous = c.previous;
        if (c.position == 0) previous.fill(h.eos_token_id);
        const auto hash = hash_ple_token(h, c.token, previous);
        if (hash.row_count != h.head_count) throw std::runtime_error("PLE hash row count differs from the head count");
        const auto file = file_lookup(h, hash, manifest, mapping);
        std::vector<std::uint16_t> resident(file.size());
        if (!resident_gather(h, type, table, c.token, c.position, c.previous, 16, resident) || resident != file)
            throw std::runtime_error("resident Q8_0 / Q5_1 PLE gather differs from the file lookup");
    }
    // A non-finite block scale fails both routes: the file lookup throws, the resident gather sets status.
    const std::array<std::uint32_t, 2> history{7, 2};
    const auto hash = hash_ple_token(h, 9, history);
    // For Q5_1 the non-finite header is the block minimum (bytes 2..3); for Q8_0 the scale.
    table[static_cast<std::size_t>(hash.row_ids[0] * ple_resident_row_bytes(type, h.head_dim)) + headers * 2U - 1U] =
        static_cast<std::byte>(0x7cU);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(h.head_count) * h.head_dim);
    if (resident_gather(h, type, table, 9, 3, history, 16, out))
        throw std::runtime_error("resident PLE gather accepted a non-finite block header");
    bool thrown = false;
    try { (void)file_lookup(h, hash, manifest, mapping); } catch (const std::invalid_argument&) { thrown = true; }
    if (!thrown) throw std::runtime_error("file PLE lookup accepted a non-finite block header");
}

// Captured-graph PLE mode over real resources: the owner's host lookup members are admitted only when the
// captured step can run on the device, and the graph view drops exactly those members.
void graph_mode_over_resources() {
    PleHistoryHashContract h;
    h.ngram_size = 3; h.heads_per_ngram = 1; h.head_count = 2; h.head_dim = 64; h.row_bytes = 128; h.eos_token_id = 1;
    h.multipliers[0] = 3; h.multipliers[1] = 5; h.multipliers[2] = 7;
    h.head_offsets[0] = 0; h.head_vocab_sizes[0] = 11; h.head_offsets[1] = 11; h.head_vocab_sizes[1] = 13;
    h.minimum_table_rows = 24;
    ModelManifest manifest;
    manifest.tensors.resize(2);
    manifest.tensors[1].name = "per_layer_token_embd.weight";
    manifest.tensors[1].role = TensorRole::ngram_table;
    manifest.tensors[1].ggml_type = 7;
    manifest.tensors[1].dimensions = {h.head_dim, h.minimum_table_rows};
    ModelRuntimeBinding weights;
    weights.tensors.push_back(RuntimeTensorBinding{1, RuntimeTensorStorage::resident, 0x1000, 24U * 48U, 1, 0});
    ExecutionRuntimeResources resources;
    resources.model_manifest = &manifest;
    resources.model_weights = &weights;
    using ple_device::GraphMode;
    const auto mode = [&](bool launcher) { return assess_graph_ple_mode(resources, h, launcher).mode; };
    const auto expect = [](bool ok, const char* what) { if (!ok) throw std::runtime_error(what); };
    expect(mode(false) == GraphMode::omitted && mode(true) == GraphMode::omitted, "no host members: incumbent admission");
    FileMappedPleEmbeddingLookupBackend backend;
    PleEmbeddingLookupPrefetchState prefetch;
    resources.ple_embedding_lookup = &backend;
    expect(mode(false) == GraphMode::refused, "host lookup without the device path stays refused");
    expect(mode(true) == GraphMode::device, "host lookup with a resident Q5_1 table runs on the device");
    resources.ple_history_hash_contract = &h;
    resources.ple_prefetch = &prefetch;
    expect(mode(true) == GraphMode::device, "the model's own contract and an idle prefetch are admitted");
    auto other = h;
    other.multipliers[1] = 9;
    resources.ple_history_hash_contract = &other;
    expect(mode(true) == GraphMode::refused, "a different hash contract is refused");
    resources.ple_history_hash_contract = &h;
    prefetch.active = true;
    expect(mode(true) == GraphMode::refused, "a lookup in flight is refused");
    prefetch.active = false;
    weights.tensors[0].storage = RuntimeTensorStorage::file_mapped;
    expect(mode(true) == GraphMode::refused, "a mapped table is refused");
    weights.tensors[0].storage = RuntimeTensorStorage::repacked_cache;
    expect(mode(true) == GraphMode::device, "a stable repacked table is admitted");
    weights.tensors[0].allocation_generation = 0;
    expect(mode(true) == GraphMode::refused, "an unowned table binding is refused");
    weights.tensors[0].allocation_generation = 1;
    manifest.tensors[1].ggml_type = 20;
    expect(mode(true) == GraphMode::device, "IQ4_NL is a device format");
    manifest.tensors[1].ggml_type = 8;
    expect(mode(true) == GraphMode::device, "Q8_0 is a device format");
    manifest.tensors[1].dimensions = {h.head_dim, h.minimum_table_rows - 1U};
    expect(mode(true) == GraphMode::refused, "a table with too few rows is refused");
    manifest.tensors[1].dimensions = {32U, h.minimum_table_rows};
    expect(mode(true) == GraphMode::refused, "a table of another width is refused");
    manifest.tensors[1].dimensions = {h.head_dim, h.minimum_table_rows};
    manifest.tensors[0].role = TensorRole::ngram_table;
    expect(mode(true) == GraphMode::refused, "two n-gram tables are refused");
    manifest.tensors[0].role = TensorRole::unknown;
    weights.tensors[0].tensor_index = 0;
    expect(mode(true) == GraphMode::refused, "an unbound table is refused");
    weights.tensors[0].tensor_index = 1;
    expect(mode(true) == GraphMode::device, "restored");

    const auto view = graph_ple_device_view(resources);
    expect(!view.ple_embedding_lookup && !view.ple_history_hash_contract && !view.ple_prefetch,
           "the graph view drops the host lookup members");
    expect(view.model_manifest == &manifest && view.model_weights == &weights &&
           view.scratch == resources.scratch && view.session_state_layout == resources.session_state_layout &&
           view.session_state_memory == resources.session_state_memory && view.tensor_access == resources.tensor_access,
           "the graph view keeps every other binding");
    expect(resources.ple_embedding_lookup == &backend && resources.ple_prefetch == &prefetch,
           "the owner keeps its eager fallback");
    expect(assess_graph_ple_mode(view, h, true).mode == GraphMode::omitted, "the view is the incumbent admission");

    // Host-prefix admission (STRIX_SERIAL_GRAPH_HOST_PREFIX): where the device mode has no gather, over the
    // same resources. The default argument keeps every decision above.
    const auto split = [&](bool launcher) { return assess_graph_ple_mode(resources, h, launcher, true).mode; };
    expect(split(true) == GraphMode::device, "a device table keeps the device mode");
    expect(split(false) == GraphMode::host_prefix, "no launcher device path: the eager host prefix");
    manifest.tensors[1].ggml_type = 21;
    expect(split(true) == GraphMode::host_prefix && mode(true) == GraphMode::refused,
           "unsupported device table uses the host prefix when allowed");
    prefetch.active = true;
    expect(split(true) == GraphMode::host_prefix, "the eager PLE step consumes the lookup in flight");
    prefetch.active = false;
    resources.ple_history_hash_contract = &other;
    expect(split(true) == GraphMode::refused, "a different hash contract is refused");
    resources.ple_history_hash_contract = &h;
    manifest.tensors[1].ggml_type = 8;
    expect(assess_graph_ple_mode(view, h, true, true).mode == GraphMode::omitted, "the view stays the incumbent admission");
}
}  // namespace

int main() try {
    using namespace strix;
    PleHistoryHashContract h;
    h.ngram_size = 3; h.heads_per_ngram = 1; h.head_count = 2;
    h.head_dim = 16; h.row_bytes = 32; h.eos_token_id = 1;
    h.head_offsets[0] = 0; h.head_vocab_sizes[0] = 11;
    h.head_offsets[1] = 11; h.head_vocab_sizes[1] = 13; h.minimum_table_rows = 24;
    RuntimeTensorBinding table{0, RuntimeTensorStorage::resident, 0x1000, 768, 1, 0};
    auto args = bind_graph_inputs(graph_input_layout(1), ExecutionMemoryBinding{7, 0x2000, 16, 2});
    ExecutionMemoryBinding status{7, 0x3000, 4, 3}, previous{7, 0x4000, 8, 4}, next{7, 0x5000, 8, 5};
    ExecutionBufferAddress gathered;
    gathered.address = 0x6000; gathered.bytes = 64; gathered.allocation_generation = 6; gathered.use.generation = 1;
    auto validate = [&] { validate_graph_ple_bindings(h, 64, 128, table, args, status, gathered, previous, next); };
    validate();
    auto rejects = [&](const std::function<void()>& mutate, const std::function<void()>& restore) {
        mutate(); bool rejected = false;
        try { validate(); } catch (const std::exception&) { rejected = true; }
        restore(); if (!rejected) throw std::runtime_error("invalid graph PLE binding accepted");
    };
    rejects([&]{ table.storage = RuntimeTensorStorage::file_mapped; }, [&]{ table.storage = RuntimeTensorStorage::resident; });
    rejects([&]{ table.bytes = 767; }, [&]{ table.bytes = 768; });
    rejects([&]{ next.arena_base = previous.arena_base; }, [&]{ next.arena_base = 0x5000; });
    rejects([&]{ status.execution_identity = 8; }, [&]{ status.execution_identity = 7; });
    rejects([&]{ previous.allocation_generation = 0; }, [&]{ previous.allocation_generation = 4; });
    rejects([&]{ gathered.bytes = 63; }, [&]{ gathered.bytes = 64; });
    rejects([&]{ h.head_vocab_sizes[1] = 14; }, [&]{ h.head_vocab_sizes[1] = 13; });
    rejects([&]{ h.eos_token_id = 64; }, [&]{ h.eos_token_id = 1; });
    rejects([&]{ args.position_offset = 0; }, [&]{ args.position_offset = 8; });
    // A 16-feature head cannot hold a whole quantized block.
    auto validate_type = [&](std::uint32_t type) {
        validate_graph_ple_bindings(h, 64, 128, table, args, status, gathered, previous, next, type);
    };
    auto refuses = [&](std::uint32_t type) {
        bool rejected = false;
        try { validate_type(type); } catch (const std::exception&) { rejected = true; }
        if (!rejected) throw std::runtime_error("graph PLE admitted an unsupported table format");
    };
    for (const std::uint32_t type : {8U, 7U, 20U, 0U}) refuses(type);
    // Q8_0 with whole blocks: 24 rows x 34 bytes; gathered rows stay BF16 (2 heads x 64 bytes).
    h.head_dim = 32; h.row_bytes = 64; gathered.bytes = 128; table.bytes = 24U * 34U;
    validate_type(8U);
    refuses(30U);  // BF16 needs 24 x 64 bytes
    table.bytes = 24U * 34U - 1U; refuses(8U); table.bytes = 24U * 34U;
    gathered.bytes = 127; refuses(8U); gathered.bytes = 128;
    validate_type(7U);  // Q5_1: 24 rows x 24 bytes fit the same view
    table.bytes = 24U * 24U; validate_type(7U); refuses(8U);
    table.bytes = 24U * 24U - 1U; refuses(7U);
    table.bytes = 24U * 18U; validate_type(20U);
    --table.bytes; refuses(20U);
    table.bytes = 24U * 64U;
    validate_type(30U);
    validate_type(8U);  // a larger resident view still holds the Q8_0 rows
    // Device-resident history: exactly one in-place binding is admitted, and only when asked for.
    auto validate_history = [&](bool resident) {
        validate_graph_ple_bindings(h, 64, 128, table, args, status, gathered, previous, next, 30U, resident);
    };
    auto history_refuses = [&](bool resident) {
        bool rejected = false;
        try { validate_history(resident); } catch (const std::exception&) { rejected = true; }
        if (!rejected) throw std::runtime_error("graph PLE admitted an invalid history binding");
    };
    history_refuses(true);  // two disjoint views are not a resident history
    const auto disjoint_next = next;
    next = previous;
    validate_history(true);
    history_refuses(false);  // the incumbent form keeps input and output disjoint
    next.allocation_generation = previous.allocation_generation + 1U; history_refuses(true);
    next = previous; next.arena_base += 4U; history_refuses(true);  // partial overlap
    next = disjoint_next;
    validate_history(false);
    resident_matches_file_lookup(8U);
    resident_matches_file_lookup(7U);
    graph_mode_over_resources();
    std::cout << "graph PLE preflight and resident Q8_0 / Q5_1 table tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}
