#include "strix/ple_embedding_lookup.hpp"
#include "strix/iq4_nl.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/ple_reclaim.hpp"
#include "strix/ple_paged.hpp"
#include "strix/env_flags.hpp"
#include "strix/mapped_model_file.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <vector>
#include <limits>
#include <new>
#if defined(__linux__)
#include <sys/resource.h>
#endif
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strix {
namespace {

constexpr std::uint64_t mask64 = std::numeric_limits<std::uint64_t>::max();
constexpr std::uint64_t splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t splitmix_m1 = 0xBF58476D1CE4E5B9ULL;
constexpr std::uint64_t splitmix_m2 = 0x94D049BB133111EBULL;
[[maybe_unused]] constexpr std::uint64_t prime_1 = 10007ULL;

std::uint64_t splitmix64(std::uint64_t value) noexcept {
    value = (value + splitmix_gamma) & mask64;
    value = ((value ^ (value >> 30U)) * splitmix_m1) & mask64;
    value = ((value ^ (value >> 27U)) * splitmix_m2) & mask64;
    return (value ^ (value >> 31U)) & mask64;
}

bool is_prime(std::uint64_t value) {
    if (value < 2) {
        return false;
    }
    if ((value % 2ULL) == 0ULL) {
        return value == 2;
    }
    for (std::uint64_t divisor = 3;
         divisor <= value / divisor;
         divisor += 2) {
        if ((value % divisor) == 0ULL) {
            return false;
        }
    }
    return true;
}

std::uint64_t next_prime(std::uint64_t value) {
    if (value == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("PLE prime search overflow");
    }
    ++value;
    while (!is_prime(value)) {
        if (value == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("PLE prime search overflow");
        }
        ++value;
    }
    return value;
}

std::uint64_t checked_add(
    std::uint64_t left,
    std::uint64_t right) {
    if (right >
        std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error("PLE hash addition overflow");
    }
    return left + right;
}

}  // namespace

PleHistoryHashContract build_ple_history_hash_contract(
    const ModelContract& model) {
    if (const auto error = model.validate();
        !error.empty()) {
        throw std::invalid_argument(error);
    }

    const auto head_count64 =
        model.ple_head_count();
    if (model.ngram_size >
            PleHistoryHashContract::maximum_ngram ||
        head_count64 >
            PleHistoryHashContract::maximum_heads ||
        model.ngram_size < 2) {
        throw std::invalid_argument(
            "PLE hash geometry exceeds fixed runtime bounds");
    }

    PleHistoryHashContract contract;
    contract.ngram_size =
        static_cast<std::uint32_t>(
            model.ngram_size);
    contract.heads_per_ngram =
        static_cast<std::uint32_t>(
            model.heads_per_ngram);
    contract.head_count =
        static_cast<std::uint32_t>(
            head_count64);
    contract.head_dim =
        static_cast<std::uint32_t>(
            model.ple_head_dim());
    contract.eos_token_id =
        static_cast<std::uint32_t>(
            model.ple_eos_token_id);
    contract.row_bytes =
        model.ple_row_bytes_bf16();

    const auto maximum =
        static_cast<std::uint64_t>(
            std::numeric_limits<std::int64_t>::max());
    const auto multiplier_max =
        maximum /
        std::max<std::uint64_t>(
            model.vocab_size,
            1ULL);
    const auto half_bound =
        std::max<std::uint64_t>(
            1ULL,
            multiplier_max / 2ULL);

    const auto base_seed =
        model.ngram_hash_seed;
    for (std::uint32_t index = 0;
         index < contract.ngram_size;
         ++index) {
        const auto value =
            base_seed +
            splitmix_gamma *
                static_cast<std::uint64_t>(
                    index + 1U);
        contract.multipliers[index] =
            2ULL *
                (splitmix64(value) %
                 half_bound) +
            1ULL;
    }

    auto prime =
        model.ngram_vocab_size_base - 1ULL;
    std::uint64_t offset = 0;
    for (std::uint32_t head = 0;
         head < contract.head_count;
         ++head) {
        prime =
            next_prime(prime);
        contract.head_vocab_sizes[head] =
            prime;
        contract.head_offsets[head] =
            offset;
        offset =
            checked_add(
                offset,
                prime);
    }
    contract.minimum_table_rows =
        offset;
    return contract;
}

PleHistoryHashResult hash_ple_token(
    const PleHistoryHashContract& contract,
    std::uint32_t token_id,
    std::span<const std::uint32_t> previous_context) {
    if (contract.ngram_size < 2 ||
        contract.head_count == 0 ||
        contract.head_count >
            PleHistoryHashContract::maximum_heads ||
        previous_context.size() !=
            static_cast<std::size_t>(
                contract.ngram_size - 1U)) {
        throw std::invalid_argument(
            "PLE token hash context does not match contract");
    }

    std::array<std::uint64_t, PleHistoryHashContract::maximum_ngram> context{};
    context[0] =
        token_id;

    bool cut = false;
    for (std::uint32_t shift = 1;
         shift < contract.ngram_size;
         ++shift) {
        const auto source_index =
            previous_context.size() -
            static_cast<std::size_t>(
                shift);
        const auto token =
            previous_context[
                source_index];
        cut =
            cut ||
            token ==
                contract.eos_token_id;
        context[shift] =
            cut
                ? contract.eos_token_id
                : token;
    }

    PleHistoryHashResult result;
    result.row_count =
        contract.head_count;
    result.context_count =
        contract.ngram_size - 1U;

    for (std::uint32_t ngram = 2;
         ngram <= contract.ngram_size;
         ++ngram) {
        std::uint64_t mixed =
            context[0] *
            contract.multipliers[0];
        for (std::uint32_t position = 1;
             position < ngram;
             ++position) {
            mixed ^=
                context[position] *
                contract.multipliers[position];
        }

        const auto start =
            (ngram - 2U) *
            contract.heads_per_ngram;
        for (std::uint32_t slot = 0;
             slot <
                contract.heads_per_ngram;
             ++slot) {
            const auto head =
                start + slot;
            result.row_ids[head] =
                mixed %
                    contract.head_vocab_sizes[
                        head] +
                contract.head_offsets[
                    head];
        }
    }

    for (std::uint32_t index = 0;
         index + 1U <
            result.context_count;
         ++index) {
        result.next_context[index] =
            previous_context[
                previous_context.size() -
                result.context_count +
                index +
                1U];
    }
    if (result.context_count != 0) {
        result.next_context[
            result.context_count - 1U] =
            token_id;
    }

    return result;
}

void hash_ple_tokens(const PleHistoryHashContract& contract, std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> previous, std::span<PleHistoryHashResult> out) {
    if (contract.ngram_size < 2 || contract.ngram_size > PleHistoryHashContract::maximum_ngram ||
        previous.size() != contract.ngram_size - 1U || out.size() != tokens.size())
        throw std::invalid_argument("PLE parallel hash geometry mismatch");
    const auto workers = std::min<std::size_t>(8U, tokens.size());
    std::vector<std::exception_ptr> errors(workers);
    const auto hash = [&](std::size_t worker) {
        try {
            const auto first = tokens.size() * worker / workers, last = tokens.size() * (worker + 1U) / workers;
            std::array<std::uint32_t, PleHistoryHashContract::maximum_ngram - 1U> context{};
            for (std::size_t i = 0; i < previous.size(); ++i)
                context[i] = first + i < previous.size() ? previous[first + i] : tokens[first + i - previous.size()];
            for (auto r = first; r < last; ++r) {
                out[r] = hash_ple_token(contract, tokens[r], std::span<const std::uint32_t>(context.data(), previous.size()));
                std::copy_n(out[r].next_context.begin(), previous.size(), context.begin());
            }
        } catch (...) { errors[worker] = std::current_exception(); }
    };
    // The guard also joins partial construction if thread creation refuses (no std::jthread: node libstdc++ lacks its
    // stop-token waits).
    std::vector<std::thread> threads;
    struct JoinAll { std::vector<std::thread>& t; ~JoinAll() { for (auto& x : t) if (x.joinable()) x.join(); } } join_all{threads};
    for (std::size_t t = 1; t < workers; ++t) threads.emplace_back(hash, t);
    if (workers) hash(0);
    for (auto& thread : threads) thread.join();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

std::uint64_t ple_history_hash_contract_identity(
    const PleHistoryHashContract& contract) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix = [&](std::uint64_t value) {
        for (unsigned shift = 0; shift < 64; shift += 8) {
            hash ^= (value >> shift) & 0xffULL;
            hash *= 1099511628211ULL;
        }
    };
    mix(contract.ngram_size);
    mix(contract.heads_per_ngram);
    mix(contract.head_count);
    mix(contract.head_dim);
    mix(contract.eos_token_id);
    mix(contract.row_bytes);
    mix(contract.minimum_table_rows);
    for (const auto value : contract.multipliers) mix(value);
    for (const auto value : contract.head_offsets) mix(value);
    for (const auto value : contract.head_vocab_sizes) mix(value);
    return hash;
}

void start_ple_embedding_lookup_prefetch(
    const PleHistoryHashContract& contract,
    std::uint32_t ple_step_id,
    std::uint32_t input_token_id,
    std::uint64_t position,
    const ModelManifest& manifest,
    const ModelRuntimeBinding& weights,
    const ExecutionTensorAccessPlan& tensor_access,
    const SerialSessionStateLayout& state_layout,
    const SessionStateMemoryBinding& state_memory,
    PleEmbeddingLookupBackend& backend,
    PleEmbeddingLookupPrefetchState& prefetch,
    bool preissue) {
    if (prefetch.active) {
        throw std::logic_error("PLE prefetch already active");
    }
    if (backend.implementation_identity() == 0 ||
        ple_history_hash_contract_identity(contract) == 0) {
        throw std::invalid_argument(
            "PLE prefetch requires initialized backend/hash contract");
    }

    const auto* access =
        find_execution_tensor_access(tensor_access, ple_step_id, 0);
    if (access == nullptr ||
        access->op != SerialOp::ple ||
        access->tensor_indices.size() != 1) {
        throw std::invalid_argument(
            "PLE prefetch cannot resolve unique n-gram table");
    }
    const auto tensor_index = access->tensor_indices.front();
    if (tensor_index >= manifest.tensors.size()) {
        throw std::out_of_range(
            "PLE prefetch table index exceeds manifest");
    }
    const auto* runtime =
        find_runtime_tensor_binding(weights, tensor_index);
    if (runtime == nullptr) {
        throw std::invalid_argument(
            "PLE prefetch table runtime binding is missing");
    }

    const auto ngram =
        resolve_session_state(
            state_layout,
            state_memory,
            SessionStateComponent::ngram_history);
    const auto context_count =
        static_cast<std::size_t>(contract.ngram_size - 1U);
    if (ngram.storage != SessionStateStorage::host ||
        ngram.address == 0 ||
        ngram.bytes < context_count * sizeof(std::uint32_t)) {
        throw std::invalid_argument(
            "PLE prefetch requires host n-gram history");
    }

    std::array<
        std::uint32_t,
        PleHistoryHashContract::maximum_ngram - 1> previous{};
    if (position == 0) {
        std::fill_n(
            previous.begin(),
            context_count,
            contract.eos_token_id);
    } else {
        std::memcpy(
            previous.data(),
            reinterpret_cast<const void*>(ngram.address),
            context_count * sizeof(std::uint32_t));
    }

    const auto hashed =
        hash_ple_token(
            contract,
            input_token_id,
            std::span<const std::uint32_t>(
                previous.data(), context_count));

    PleEmbeddingLookupRequest request;
    request.row_ids =
        std::span<const std::uint64_t>(
            hashed.row_ids.data(), hashed.row_count);
    request.row_bytes = contract.row_bytes;
    request.table_manifest = &manifest.tensors[tensor_index];
    request.table_runtime = runtime;

    const auto handle = backend.start(request);
    if (handle == 0) {
        throw std::runtime_error(
            "PLE prefetch backend returned zero handle");
    }
    if (hashed.row_count != 0 &&
        contract.row_bytes >
            std::numeric_limits<std::uint64_t>::max() /
                hashed.row_count) {
        backend.cancel(handle);
        throw std::overflow_error(
            "PLE prefetch byte count overflow");
    }

    prefetch.handle = handle;
    prefetch.backend_identity = backend.implementation_identity();
    prefetch.input_token_id = input_token_id;
    prefetch.position = position;
    prefetch.lookup_bytes =
        static_cast<std::uint64_t>(hashed.row_count) *
        contract.row_bytes;
    prefetch.hash = hashed;
    prefetch.active = true;
    // Pre-issue: start this step's reads now, while the host still enqueues the work ahead of the PLE op.
    // Only reads move earlier; the lookup above and its later finish() are unchanged.
    if (auto* mapped = dynamic_cast<FileMappedPleEmbeddingLookupBackend*>(&backend);
        preissue && mapped && FileMappedPleEmbeddingLookupBackend::preissue_enabled())
        mapped->preissue(std::span<const std::uint64_t>(hashed.row_ids.data(), hashed.row_count));
}

PleHistoryHashResult finish_ple_embedding_lookup_prefetch(
    std::uint32_t input_token_id,
    std::uint64_t position,
    PleEmbeddingLookupBackend& backend,
    PleEmbeddingLookupPrefetchState& prefetch,
    std::span<std::byte> destination) {
    if (!prefetch.active ||
        prefetch.handle == 0 ||
        prefetch.backend_identity != backend.implementation_identity() ||
        prefetch.input_token_id != input_token_id ||
        prefetch.position != position ||
        prefetch.lookup_bytes > destination.size()) {
        throw std::invalid_argument(
            "PLE prefetch does not match active token/backend");
    }

    const auto handle = prefetch.handle;
    const auto hash = prefetch.hash;
    try {
        backend.finish(
            handle,
            destination.first(
                static_cast<std::size_t>(prefetch.lookup_bytes)));
    } catch (...) {
        backend.cancel(handle);
        prefetch = {};
        throw;
    }
    prefetch = {};
    return hash;
}

void cancel_ple_embedding_lookup_prefetch(
    PleEmbeddingLookupBackend& backend,
    PleEmbeddingLookupPrefetchState& prefetch) noexcept {
    if (prefetch.active && prefetch.handle != 0) {
        backend.cancel(prefetch.handle);
    }
    prefetch = {};
}

}  // namespace strix


namespace strix {
namespace {

constexpr std::uint64_t file_mapped_ple_backend_identity =
    0x504c45464d415002ULL;

std::uint64_t checked_add_lookup(
    std::uint64_t left,
    std::uint64_t right) {
    if (right >
        std::numeric_limits<std::uint64_t>::max() -
            left) {
        throw std::overflow_error(
            "PLE lookup addition overflow");
    }
    return left + right;
}

std::uint64_t checked_mul_lookup(
    std::uint64_t left,
    std::uint64_t right) {
    if (left != 0 &&
        right >
            std::numeric_limits<std::uint64_t>::max() /
                left) {
        throw std::overflow_error(
            "PLE lookup multiplication overflow");
    }
    return left * right;
}

}  // namespace

bool stage_file_mapped_iq4_nl_raw(const PleEmbeddingLookupRequest& request, std::size_t heads, std::size_t stride,
                                 std::span<std::byte> destination) {
    if (!request.table_manifest || !request.table_runtime || request.table_manifest->ggml_type != 20U) return false;
    const auto& tensor = *request.table_manifest;
    const auto& runtime = *request.table_runtime;
    const auto* reclaim = ple_reclaim::active();
    if ((reclaim && reclaim->rolling()) || runtime.storage != RuntimeTensorStorage::file_mapped) return false;
    // The device half stores are one element per thread. Keep the source
    // head and the anchor index within the same existing staging stride.
    constexpr std::size_t max_slots = 1024U * 1024U;
    if (!heads || heads > PleHistoryHashContract::maximum_heads || request.row_ids.empty() ||
        request.row_ids.size() > max_slots || request.row_ids.size() % heads ||
        request.row_bytes < 64U || request.row_bytes > 512U || request.row_bytes % 64U ||
        stride % alignof(std::uint32_t) || stride < heads * (request.row_bytes + sizeof(std::uint32_t)) ||
        request.row_ids.size() / heads > destination.size() / stride) return false;
    if (tensor.role != TensorRole::ngram_table || tensor.dimensions.size() != 2U ||
        tensor.dimensions[0] != request.row_bytes / 2U || !runtime.address ||
        runtime.bytes < tensor.byte_size || runtime.bytes > UINTPTR_MAX - runtime.address)
        throw std::invalid_argument("invalid mapped IQ4_NL staging source");
    const auto blocks = static_cast<std::size_t>(tensor.dimensions[0] / iq4_nl::block_elements);
    const auto packed_bytes = blocks * iq4_nl::block_bytes;
    if (tensor.dimensions[1] > tensor.byte_size / packed_bytes)
        throw std::invalid_argument("short mapped IQ4_NL staging source");

    std::vector<std::pair<std::uint64_t, std::uint32_t>> order;
    try {
        order.reserve(request.row_ids.size());
        for (std::size_t slot = 0; slot < request.row_ids.size(); ++slot)
            order.emplace_back(request.row_ids[slot], static_cast<std::uint32_t>(slot));
    } catch (const std::bad_alloc&) {
        return false;
    }
    std::ranges::sort(order);
    const auto* table = reinterpret_cast<const std::byte*>(runtime.address);
    const auto validate = [&](std::uint64_t id) {
        if (id >= tensor.dimensions[1]) throw std::out_of_range("PLE row id exceeds table row count");
        const auto* source = table + id * packed_bytes;
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::span<const std::byte, iq4_nl::block_bytes> packed(source + b * iq4_nl::block_bytes,
                iq4_nl::block_bytes);
            if ((iq4_nl::scale_bits(packed) & 0x7c00U) == 0x7c00U)
                throw std::invalid_argument("IQ4_NL PLE scale must be finite");
        }
    };
    for (std::size_t i = 0; i < order.size(); ++i)
        if (!i || order[i].first != order[i - 1U].first) validate(order[i].first);
    const auto row_bytes = static_cast<std::size_t>(request.row_bytes);
    std::uint32_t anchor = 0U;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto [id, slot] = order[i];
        auto* row = destination.data() + slot / heads * stride;
        const auto head = slot % heads;
        if (!i || id != order[i - 1U].first) {
            anchor = slot;
            std::memcpy(row + head * row_bytes, table + id * packed_bytes, packed_bytes);
        }
        std::memcpy(row + heads * row_bytes + head * sizeof(anchor), &anchor, sizeof(anchor));
    }
    return true;
}

bool gather_file_mapped_iq4_nl_unique(const PleEmbeddingLookupRequest& request, std::size_t heads, std::size_t stride,
                                    std::span<std::byte> destination, std::size_t workers, std::uint64_t* major_faults) {
    constexpr std::size_t scratch_limit = 16U * 1024U * 1024U;
    if (!request.table_manifest || request.table_manifest->ggml_type != 20U) return false;
    const auto* reclaim = ple_reclaim::active();
    if (reclaim && reclaim->rolling()) return false;
    if (!heads || heads > PleHistoryHashContract::maximum_heads || !request.row_bytes ||
        request.row_bytes > stride / heads || request.row_ids.size() % heads || !workers || workers > 8U)
        throw std::invalid_argument("invalid unique PLE gather geometry");
    const auto rows = request.row_ids.size() / heads;
    if (rows > destination.size() / stride)
        throw std::invalid_argument("unique PLE gather destination is undersized");
    // Bound payload and index storage with the original occurrence count.
    if (request.row_bytes > scratch_limit || request.row_ids.size() > scratch_limit / (request.row_bytes + 3U * sizeof(std::uint64_t)) ||
        request.row_ids.empty()) return false;
    std::vector<std::uint64_t> unique;
    std::vector<std::size_t> order;
    std::vector<std::byte> decoded;
    try {
        unique.assign(request.row_ids.begin(), request.row_ids.end());
        std::ranges::sort(unique);
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        if (unique.size() == request.row_ids.size()) return false;
        order.reserve(request.row_ids.size());
        for (auto id : request.row_ids)
            order.push_back(static_cast<std::size_t>(std::ranges::lower_bound(unique, id) - unique.begin()));
        decoded.resize(unique.size() * static_cast<std::size_t>(request.row_bytes));
    } catch (const std::bad_alloc&) {
        return false;
    }

    const auto row_bytes = static_cast<std::size_t>(request.row_bytes);
    constexpr auto batch = static_cast<std::size_t>(PleHistoryHashContract::maximum_heads);
    workers = std::min(workers, (unique.size() + batch - 1U) / batch);
    std::array<std::exception_ptr, 8> errors{};
    std::array<std::uint64_t, 8> faults{};
    const auto gather = [&](std::size_t worker) {
        try {
            FileMappedPleEmbeddingLookupBackend backend;
            for (std::size_t first = worker * batch; first < unique.size(); first += workers * batch) {
                auto selected = request;
                selected.row_ids = std::span<const std::uint64_t>(unique).subspan(first, std::min(batch, unique.size() - first));
                const auto handle = backend.start(selected);
                backend.finish(handle, std::span(decoded).subspan(first * row_bytes, selected.row_ids.size() * row_bytes));
            }
#if defined(__linux__)
            rusage usage{};
            if (major_faults && getrusage(RUSAGE_THREAD, &usage) == 0)
                faults[worker] = static_cast<std::uint64_t>(usage.ru_majflt);
#endif
        } catch (...) { errors[worker] = std::current_exception(); }
    };
    {
        std::vector<std::thread> threads;
        struct Join { std::vector<std::thread>& threads; ~Join() { for (auto& thread : threads) thread.join(); } } join{threads};
        threads.reserve(workers - 1U);
        for (std::size_t worker = 1U; worker < workers; ++worker) threads.emplace_back(gather, worker);
        gather(0U);
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    if (major_faults) for (const auto count : faults) *major_faults += count;
    for (std::size_t slot = 0; slot < order.size(); ++slot)
        std::memcpy(destination.data() + slot / heads * stride + slot % heads * row_bytes,
                    decoded.data() + order[slot] * row_bytes, row_bytes);
    return true;
}

std::uint64_t
FileMappedPleEmbeddingLookupBackend::implementation_identity() const noexcept {
    return file_mapped_ple_backend_identity;
}

namespace {
struct PagedIoCounters {
    std::atomic<std::uint64_t> batches{0}, rows{0}, bytes{0}, row_ns_total{0}, row_ns_max{0};
    std::atomic<std::uint64_t> wait_ns_total{0}, waits{0}, inflight{0}, peak_inflight{0}, readers{0};
    std::atomic<std::uint64_t> row_ns_log2[ple_paged_io_latency_buckets]{};
};
PagedIoCounters& paged_io_counters() {
    static PagedIoCounters counters;
    return counters;
}
std::atomic<int> paged_io_forced{-1};
void raise_to(std::atomic<std::uint64_t>& target, std::uint64_t value) {
    auto seen = target.load(std::memory_order_relaxed);
    while (seen < value && !target.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {}
}
std::uint64_t elapsed_ns(std::chrono::steady_clock::time_point since) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - since).count());
}
void print_paged_io_at_exit() {
    const auto stats = paged_ple_io_stats();
    if (stats.batches) std::fprintf(stderr, "%s\n", format_paged_ple_io_stats(stats).c_str());
}
void arm_paged_io_report() {
    static const bool armed = [] { return std::atexit(print_paged_io_at_exit) == 0; }();
    (void)armed;
}
}  // namespace

bool ple_paged_io_stats_from(const char* value) {
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::invalid_argument("STRIX_PLE_IO_STATS expects 0 or 1");
}

bool ple_paged_io_stats_enabled() {
    const auto forced = paged_io_forced.load(std::memory_order_relaxed);
    if (forced >= 0) return forced != 0;
    static const bool enabled = ple_paged_io_stats_from(envcfg::lookup_unrecorded(ple_paged_io_stats_switch));
    return enabled;
}

void force_paged_ple_io_stats(bool enabled) { paged_io_forced.store(enabled ? 1 : 0, std::memory_order_relaxed); }

PagedPleIoStats paged_ple_io_stats() {
    auto& c = paged_io_counters();
    PagedPleIoStats stats;
    stats.batches = c.batches.load(std::memory_order_relaxed);
    stats.rows = c.rows.load(std::memory_order_relaxed);
    stats.bytes = c.bytes.load(std::memory_order_relaxed);
    stats.row_ns_total = c.row_ns_total.load(std::memory_order_relaxed);
    stats.row_ns_max = c.row_ns_max.load(std::memory_order_relaxed);
    stats.wait_ns_total = c.wait_ns_total.load(std::memory_order_relaxed);
    stats.waits = c.waits.load(std::memory_order_relaxed);
    stats.peak_inflight = c.peak_inflight.load(std::memory_order_relaxed);
    stats.readers = c.readers.load(std::memory_order_relaxed);
    for (unsigned b = 0; b < ple_paged_io_latency_buckets; ++b) stats.row_ns_log2[b] = c.row_ns_log2[b].load(std::memory_order_relaxed);
    return stats;
}

void reset_paged_ple_io_stats() {
    auto& c = paged_io_counters();
    for (auto* v : {&c.batches, &c.rows, &c.bytes, &c.row_ns_total, &c.row_ns_max, &c.wait_ns_total, &c.waits,
                    &c.peak_inflight, &c.readers}) v->store(0, std::memory_order_relaxed);
    for (auto& v : c.row_ns_log2) v.store(0, std::memory_order_relaxed);
}

std::string format_paged_ple_io_stats(const PagedPleIoStats& stats) {
    std::string line = "ple-paged-io/v1 readers=" + std::to_string(stats.readers) +
        " batches=" + std::to_string(stats.batches) + " rows=" + std::to_string(stats.rows) +
        " bytes=" + std::to_string(stats.bytes) + " row_ns_total=" + std::to_string(stats.row_ns_total) +
        " row_ns_max=" + std::to_string(stats.row_ns_max) + " wait_ns_total=" + std::to_string(stats.wait_ns_total) +
        " waits=" + std::to_string(stats.waits) + " peak_inflight=" + std::to_string(stats.peak_inflight) + " row_ns_log2=";
    for (unsigned b = 0; b < ple_paged_io_latency_buckets; ++b) {
        if (b) line += ',';
        line += std::to_string(stats.row_ns_log2[b]);
    }
    return line;
}

bool ple_paged_from(const char* value) {
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::invalid_argument("STRIX_PLE_PAGED expects 0 or 1");
}

bool ple_paged_enabled() {
    static const bool enabled = ple_paged_from(envcfg::lookup_unrecorded(ple_paged_switch));
    return enabled;
}

const ManifestTensor& paged_ple_table(const ModelManifest& manifest) {
    const ManifestTensor* result = nullptr;
    for (const auto& tensor : manifest.tensors) {
        if (tensor.role != TensorRole::ngram_table) continue;
        if (result) throw std::invalid_argument("STRIX_PLE_PAGED requires one n-gram table");
        result = &tensor;
    }
    if (!result) throw std::invalid_argument("STRIX_PLE_PAGED requires one n-gram table");
    return *result;
}

PagedPleInterior paged_ple_interior(
    const ManifestTensor& table, std::uint64_t file_bytes, std::uint64_t page) {
    const auto row_bytes = table.dimensions.size() == 2 ? ple_stored_row_bytes(table.ggml_type, table.dimensions[0]) : 0U;
    if (!row_bytes || table.role != TensorRole::ngram_table ||
        table.residency != ResidencyPolicy::file_backed_candidate || !table.byte_size ||
        checked_mul_lookup(row_bytes, table.dimensions[1]) != table.byte_size ||
        table.absolute_offset > file_bytes || table.byte_size > file_bytes - table.absolute_offset)
        throw std::invalid_argument("STRIX_PLE_PAGED requires a file-mapped BF16, IQ4_NL or Q5_1 n-gram table");
    const auto interior = ple_reclaim::reclaim_intervals(table.absolute_offset, table.byte_size, page, {});
    if (interior.empty()) throw std::invalid_argument("PLE paged: table has no complete file pages");
    const auto& range = interior.front();
    return {range.begin, range.end - range.begin};
}

std::uint64_t prepare_paged_ple_table(const MappedModelFile& file, const ManifestTensor& table,
    const RuntimeTensorBinding& binding, std::span<const ple_reclaim::RegisteredBacking> registered) {
#if defined(__linux__)
    const auto page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) throw std::runtime_error("PLE paged: cannot determine page size");
    const auto page = static_cast<std::uint64_t>(page_size);
    const auto interior = paged_ple_interior(table, file.bytes(), page);
    if (binding.storage != RuntimeTensorStorage::file_mapped || binding.bytes < table.byte_size ||
        binding.address != file.base_address() + table.absolute_offset)
        throw std::invalid_argument("STRIX_PLE_PAGED requires an unpromoted table from the active model mapping");
    file.validate_unchanged();
    const auto backing = file.file_backing_identity();
    const ple_reclaim::DiscardRange discard{
        file.base_address() + interior.offset, interior.bytes, backing[0], backing[1], interior.offset};
    const auto set = std::span(&discard, 1U);
    ple_reclaim::validate_discard_set(page, set, set, registered);
    if (::madvise(reinterpret_cast<void*>(discard.address), static_cast<std::size_t>(discard.bytes), MADV_RANDOM) != 0 ||
        ::madvise(reinterpret_cast<void*>(discard.address), static_cast<std::size_t>(discard.bytes), MADV_DONTNEED) != 0)
        throw std::runtime_error("PLE paged: cannot advise the table interior");
    if (file.drop_page_cache(discard.file_offset, discard.bytes) != 0)
        throw std::runtime_error("PLE paged: cannot advise away clean table pages");
    return discard.bytes;
#else
    (void)file;
    (void)table;
    (void)binding;
    (void)registered;
    throw std::invalid_argument("STRIX_PLE_PAGED requires Linux file residency support");
#endif
}

// A batch retains one token's raw rows. Workers copy into disjoint destinations
// so the caller can keep using the same ordered BF16 expansion and GPU staging.
struct FileMappedPleEmbeddingLookupBackend::PagedRead {
    explicit PagedRead(const Pending& pending)
        : table(reinterpret_cast<const std::byte*>(pending.table_address)),
          row_bytes(static_cast<std::size_t>(pending.stored_row_bytes)),
          ids(pending.row_ids),
          bytes(static_cast<std::size_t>(checked_mul_lookup(pending.row_count, pending.stored_row_bytes))),
          count(pending.row_count), remaining(count), stats(ple_paged_io_stats_enabled()) {}

    void wait() {
        std::unique_lock lock(mutex);
        if (remaining == 0) return;
        const auto since = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        done.wait(lock, [this] { return remaining == 0; });
        if (!stats) return;
        auto& c = paged_io_counters();
        c.wait_ns_total.fetch_add(elapsed_ns(since), std::memory_order_relaxed);
        c.waits.fetch_add(1, std::memory_order_relaxed);
    }

    struct Pool;
    const std::byte* table;
    std::size_t row_bytes;
    std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> ids;
    std::vector<std::byte> bytes;
    const std::size_t count;
    std::size_t next = 0, remaining;
    const bool stats; // STRIX_PLE_IO_STATS at submission
    std::mutex mutex;
    std::condition_variable done;
};

struct FileMappedPleEmbeddingLookupBackend::PagedRead::Pool {
    static Pool& shared(unsigned requested) {
        const auto limit = requested ? requested :
            std::clamp(std::thread::hardware_concurrency(), 1U, ple_paged_max_readers);
        static std::mutex pool_mutex;
        static std::array<std::unique_ptr<Pool>, ple_paged_max_readers + 1U> pools;
        const std::lock_guard lock(pool_mutex);
        if (!pools[limit]) pools[limit] = std::make_unique<Pool>(limit);
        return *pools[limit];
    }

    explicit Pool(unsigned limit) {
        workers.reserve(limit);
        try {
            for (unsigned i = 0; i < limit; ++i) workers.emplace_back([this] { run(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Pool() { stop(); }

    void submit(const std::shared_ptr<PagedRead>& batch) {
        if (batch->stats) {
            arm_paged_io_report();
            auto& c = paged_io_counters();
            c.batches.fetch_add(1, std::memory_order_relaxed);
            c.rows.fetch_add(batch->count, std::memory_order_relaxed);
            c.bytes.fetch_add(batch->bytes.size(), std::memory_order_relaxed);
            c.readers.store(workers.size(), std::memory_order_relaxed);
        }
        {
            const std::lock_guard lock(mutex);
            queue.push_back(batch);
        }
        ready.notify_all();
    }

private:
    static void copy_row(PagedRead& batch, std::size_t index) {
        std::memcpy(batch.bytes.data() + index * batch.row_bytes,
            batch.table + static_cast<std::size_t>(batch.ids[index]) * batch.row_bytes, batch.row_bytes);
    }

    void stop() {
        {
            const std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& worker : workers) worker.join();
    }

    void run() {
        for (;;) {
            std::shared_ptr<PagedRead> batch;
            std::size_t index;
            {
                std::unique_lock lock(mutex);
                ready.wait(lock, [this] { return stopping || !queue.empty(); });
                if (queue.empty()) return;
                batch = queue.front();
                index = batch->next++;
                if (batch->next == batch->count) queue.pop_front();
            }
            if (batch->stats) {
                auto& c = paged_io_counters();
                raise_to(c.peak_inflight, c.inflight.fetch_add(1, std::memory_order_relaxed) + 1U);
                const auto since = std::chrono::steady_clock::now();
                copy_row(*batch, index);
                const auto ns = elapsed_ns(since);
                c.inflight.fetch_sub(1, std::memory_order_relaxed);
                c.row_ns_total.fetch_add(ns, std::memory_order_relaxed);
                raise_to(c.row_ns_max, ns);
                const auto bucket = std::min<unsigned>(ns ? static_cast<unsigned>(std::bit_width(ns)) - 1U : 0U,
                    ple_paged_io_latency_buckets - 1U);
                c.row_ns_log2[bucket].fetch_add(1, std::memory_order_relaxed);
            } else copy_row(*batch, index);
            {
                const std::lock_guard lock(batch->mutex);
                if (--batch->remaining == 0) batch->done.notify_all();
            }
        }
    }

    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::shared_ptr<PagedRead>> queue;
    std::vector<std::thread> workers;
    bool stopping = false;
};

PleEmbeddingLookupHandle
FileMappedPleEmbeddingLookupBackend::start(
    const PleEmbeddingLookupRequest& request) {
    if (pending_.active) {
        throw std::logic_error(
            "file-mapped PLE backend already has an active lookup");
    }
    if (request.row_ids.empty() ||
        request.row_ids.size() >
            PleHistoryHashContract::maximum_heads ||
        request.row_bytes == 0 ||
        request.table_manifest == nullptr ||
        request.table_runtime == nullptr) {
        throw std::invalid_argument(
            "file-mapped PLE lookup request is incomplete");
    }

    const auto& manifest =
        *request.table_manifest;
    const auto& runtime =
        *request.table_runtime;

    if (manifest.role !=
            TensorRole::ngram_table ||
        manifest.dimensions.size() != 2 ||
        manifest.dimensions[0] == 0 ||
        manifest.dimensions[1] == 0) {
        throw std::invalid_argument(
            "PLE lookup table manifest has invalid geometry");
    }
    const auto stored_row_bytes = ple_stored_row_bytes(manifest.ggml_type, manifest.dimensions[0]);
    if (!stored_row_bytes)
        throw std::invalid_argument("PLE lookup requires complete BF16, IQ4_NL, Q5_1 or Q8_0 table rows");
    if (request.row_bytes != checked_mul_lookup(manifest.dimensions[0], 2ULL))
        throw std::invalid_argument("PLE lookup output row size does not match BF16 activation geometry");
    if (runtime.storage !=
            RuntimeTensorStorage::file_mapped ||
        runtime.address == 0 ||
        runtime.bytes < manifest.byte_size) {
        throw std::invalid_argument(
            "file-mapped PLE backend requires a host-readable file mapping");
    }
    if (runtime.bytes > std::numeric_limits<std::uintptr_t>::max() - runtime.address) {
        throw std::overflow_error("PLE mapping address range overflows the host address space");
    }

    const auto minimum_bytes =
        checked_mul_lookup(
            manifest.dimensions[1],
            stored_row_bytes);
    if (runtime.bytes < minimum_bytes || manifest.byte_size < minimum_bytes) {
        throw std::invalid_argument(
            "PLE file mapping is smaller than declared table rows");
    }

    for (const auto row :
         request.row_ids) {
        if (row >=
            manifest.dimensions[1]) {
            throw std::out_of_range(
                "PLE row id exceeds table row count");
        }
    }

    if (next_handle_ == 0) {
        throw std::overflow_error(
            "PLE lookup handle space exhausted");
    }

    pending_.handle =
        next_handle_++;
    pending_.table_address =
        runtime.address;
    pending_.table_bytes =
        runtime.bytes;
    pending_.row_bytes =
        request.row_bytes;
    pending_.stored_row_bytes = stored_row_bytes;
    pending_.ggml_type = manifest.ggml_type;
    pending_.row_count =
        static_cast<std::uint32_t>(
            request.row_ids.size());
    std::copy(
        request.row_ids.begin(),
        request.row_ids.end(),
        pending_.row_ids.begin());
    pending_.mapping_generation = runtime.allocation_generation;
    pending_.residency = residency_;
    const auto* rolling_source = ple_reclaim::active();
    pending_.rolling_source = rolling_source && rolling_source->rolling() ? reinterpret_cast<std::uintptr_t>(rolling_source) : 0U;
    pending_.residency_epoch = residency_ ? residency_->epoch() : 0U;
    if (page_heads_ && !paged_source_ && !rolling_source && !residency_ && !prompt_view_ &&
        manifest.residency == ResidencyPolicy::file_backed_candidate) {
        const auto total = checked_mul_lookup(pending_.row_count, stored_row_bytes);
        if (total > std::numeric_limits<std::size_t>::max()) throw std::overflow_error("PLE paged gather exceeds host extent");
        auto batch = std::make_shared<PagedRead>(pending_);
        PagedRead::Pool::shared(inflight_ios_).submit(batch);
        paged_read_ = std::move(batch);
    }
    pending_.active = true;
    return pending_.handle;
}

void FileMappedPleEmbeddingLookupBackend::finish(
    PleEmbeddingLookupHandle handle,
    std::span<std::byte> destination) {
    // A pre-issue of this lookup never outlives finish(), on every exit path.
    struct JoinPreissue {
        FileMappedPleEmbeddingLookupBackend& backend;
        ~JoinPreissue() { backend.join_preissue(); }
    } join_preissue_on_exit{*this};
    if (!pending_.active ||
        handle == 0 ||
        handle != pending_.handle) {
        throw std::invalid_argument(
            "PLE lookup handle is not active");
    }

    const auto required =
        checked_mul_lookup(
            pending_.row_count,
            pending_.row_bytes);
    if (destination.size() <
        required) {
        throw std::invalid_argument(
            "PLE lookup destination is undersized");
    }

    auto* const row_source = ple_reclaim::active();
    if (pending_.rolling_source && pending_.rolling_source != reinterpret_cast<std::uintptr_t>(row_source))
        throw std::runtime_error("PLE O_DIRECT: lookup outlived its rolling source binding");
    if (row_source && row_source->rolling() && pending_.residency && !pending_.residency->owned_sources())
        throw std::runtime_error("PLE O_DIRECT: unowned turn cannot bypass the rolling source");
    if (prompt_view_) {
        const bool valid = pending_.residency
            ? pending_.residency->owns_prompt_view(*prompt_view_, pending_.table_address,
                pending_.mapping_generation, pending_.residency_epoch, prompt_offset_)
            : row_source && row_source->rolling() && pending_.rolling_source &&
                row_source->owns_prompt_source(*prompt_view_, prompt_table_, prompt_offset_);
        if (!valid || pending_.table_address != prompt_table_)
            throw std::runtime_error("PLE O_DIRECT: prompt view does not match its active source");
    }
    const bool owned = paged_source_ ||
        (pending_.residency ? pending_.residency->owned_sources() : (row_source && row_source->rolling()));
    if (paged_read_) paged_read_->wait();
    const auto copy = [&] {
    for (std::uint32_t index = 0;
         index < pending_.row_count;
         ++index) {
        const auto offset =
            checked_mul_lookup(
                pending_.row_ids[index],
                pending_.stored_row_bytes);
        if (offset >
                pending_.table_bytes ||
            pending_.stored_row_bytes >
                pending_.table_bytes -
                    offset) {
            throw std::out_of_range(
                "PLE lookup row range exceeds mapped table");
        }
        auto* output = destination.data() + static_cast<std::size_t>(
            checked_mul_lookup(index, pending_.row_bytes));
        thread_local std::vector<std::byte> stored;
        const std::byte* input;
        if (owned) {
            stored.resize(static_cast<std::size_t>(pending_.stored_row_bytes));
            if (prompt_view_) prompt_view_->copy(prompt_offset_ + offset, stored);
            else if (pending_.residency) pending_.residency->read_row(pending_.row_ids[index], stored);
            else if (paged_source_) paged_source_->read_row(pending_.row_ids[index], stored);
            else row_source->read_row(pending_.table_address, pending_.row_ids[index], stored);
            input = stored.data();
        } else if (paged_read_) {
            input = paged_read_->bytes.data() + index * paged_read_->row_bytes;
        } else {
            input = reinterpret_cast<const std::byte*>(pending_.table_address) + static_cast<std::size_t>(offset);
        }
        if (pending_.ggml_type == 30) {
            std::memcpy(output, input, static_cast<std::size_t>(pending_.row_bytes));
            continue;
        }
        if (pending_.ggml_type == 7U || pending_.ggml_type == 8U) {  // Q5_1 / Q8_0: ggml reference decode, BF16 RNE
            thread_local std::vector<std::uint16_t> decoded_row;
            decoded_row.resize(static_cast<std::size_t>(pending_.row_bytes / 2U));
            thread_local std::vector<float> values;
            values.resize(decoded_row.size());
            ggml_dequant::dequantize_row(pending_.ggml_type, {input, static_cast<std::size_t>(pending_.stored_row_bytes)}, values);
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (!std::isfinite(values[i]))
                    throw std::invalid_argument("Q5_1 / Q8_0 PLE scale and minimum must be finite");
                const auto bits = std::bit_cast<std::uint32_t>(values[i]);
                decoded_row[i] = static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
            }
            std::memcpy(output, decoded_row.data(), static_cast<std::size_t>(pending_.row_bytes));
            continue;
        }
        // Only selected IQ4_NL rows are decoded. Storage remains quantized;
        // the existing activation contract is BF16, rounded to nearest-even.
        // The row is decoded into host-cached memory and copied once: the destination is
        // often a mapped, uncached staging buffer where 2-byte stores are slow.
        const auto blocks = pending_.stored_row_bytes / iq4_nl::block_bytes;
        thread_local std::vector<std::byte> decoded;
        std::array<float, iq4_nl::block_elements> values;
        if (decoded.size() < pending_.row_bytes) decoded.resize(static_cast<std::size_t>(pending_.row_bytes));
        auto* const final_output = output;
        output = decoded.data();
        for (std::uint64_t block = 0; block < blocks; ++block) {
            const std::span<const std::byte, iq4_nl::block_bytes> packed(
                input + static_cast<std::size_t>(block * iq4_nl::block_bytes),
                iq4_nl::block_bytes);
            if ((iq4_nl::scale_bits(packed) & 0x7c00U) == 0x7c00U) {
                throw std::invalid_argument("IQ4_NL PLE scale must be finite");
            }
            iq4_nl::dequantize_block(packed, values);
            for (std::size_t element = 0; element < iq4_nl::block_elements; ++element) {
                const auto bits = std::bit_cast<std::uint32_t>(values[element]);
                const auto bf16 = static_cast<std::uint16_t>(
                    (bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
                const auto column = block * iq4_nl::block_elements + element;
                std::memcpy(output + static_cast<std::size_t>(column * 2U), &bf16, sizeof(bf16));
            }
        }
        std::memcpy(final_output, decoded.data(), static_cast<std::size_t>(pending_.row_bytes));
    }

    };
    if (prompt_view_) copy();
    else if (pending_.residency)
        pending_.residency->source(pending_.table_address, pending_.mapping_generation,
            std::span<const std::uint64_t>(pending_.row_ids.data(), pending_.row_count), copy, pending_.residency_epoch);
    else if (paged_source_)
        paged_source_->source(pending_.table_address, pending_.mapping_generation,
            std::span<const std::uint64_t>(pending_.row_ids.data(), pending_.row_count), copy);
    else if (auto* reclaim = ple_reclaim::active(); reclaim && reclaim->rolling())
        reclaim->source_copy(pending_.table_address,
            std::span<const std::uint64_t>(pending_.row_ids.data(), pending_.row_count), copy);
    else copy();
    paged_read_.reset();
    pending_ = {};
}

struct FileMappedPleEmbeddingLookupBackend::PreissueWorker {
    std::mutex mutex;
    std::condition_variable wake;
    std::thread thread;
    std::function<void()> job;
    bool stop = false, busy = false;
    ~PreissueWorker() {
        { const std::lock_guard lock(mutex); stop = true; }
        wake.notify_all();
        if (thread.joinable()) thread.join();
    }
    void wait() noexcept {
        std::unique_lock lock(mutex);
        wake.wait(lock, [this] { return !busy; });
    }
    void submit(std::function<void()> work) {
        std::unique_lock lock(mutex);
        wake.wait(lock, [this] { return !busy; });
        if (!thread.joinable()) thread = std::thread([this] { run(); });
        job = std::move(work); busy = true;
        lock.unlock();
        wake.notify_all();
    }
    void run() noexcept {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [this] { return stop || static_cast<bool>(job); });
            if (stop && !job) return;
            auto work = std::move(job); job = nullptr;
            lock.unlock();
            try { work(); } catch (...) {}
            work = nullptr;   // release the captured source before the caller can observe completion
            lock.lock();
            busy = false;
            wake.notify_all();
        }
    }
};

namespace {
const char* preissue_environment(const char* name) noexcept {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)  // getenv: read once, before the first lookup
#endif
    return std::getenv(name);
#ifdef _MSC_VER
#pragma warning(pop)
#endif
}
}  // namespace

bool FileMappedPleEmbeddingLookupBackend::preissue_enabled_from(const char* preissue, const char* defaults, const char* baseline) noexcept {
    if ((baseline && std::strcmp(baseline, "1") == 0) || (defaults && defaults[0] == '0')) return false;
    return !(preissue && std::strcmp(preissue, "0") == 0);
}

bool FileMappedPleEmbeddingLookupBackend::preissue_enabled() noexcept {
    static const bool on = preissue_enabled_from(preissue_environment("STRIX_PLE_PREISSUE"),
        preissue_environment("STRIX_QPF2K_DEFAULTS"), preissue_environment("STRIX_BASELINE"));
    return on;
}

struct PagedPleSource::Impl {
    static constexpr std::uint64_t page = ple_paged_page_bytes;
    static constexpr std::size_t row_limit = ple_paged_cache_pages / 2U; // a row can straddle two pages
    std::shared_ptr<ple_reclaim::DirectPageCache> cache;
    std::shared_ptr<ple_reclaim::ResidencyManager::Turn> turn;
    std::uintptr_t table;
    std::uint64_t generation;
    std::mutex mutex;
    std::condition_variable wake;
    std::vector<std::uint64_t> queued;
    std::thread worker;
    std::size_t active_rows = 0;
    bool stop = false;

    Impl(std::shared_ptr<const MappedModelFile> mapping, const ManifestTensor& manifest,
        const RuntimeTensorBinding& binding, unsigned inflight_ios)
        : table(binding.address), generation(binding.allocation_generation) {
        if (!mapping || manifest.dimensions.size() != 2U || binding.storage != RuntimeTensorStorage::file_mapped ||
            manifest.absolute_offset > mapping->bytes() || manifest.byte_size > mapping->bytes() - manifest.absolute_offset ||
            table != mapping->base_address() + manifest.absolute_offset)
            throw std::invalid_argument("paged PLE requires its live file mapping");
        const auto row_bytes = ple_stored_row_bytes(manifest.ggml_type, manifest.dimensions[0]);
        if (!row_bytes || row_bytes > page || manifest.byte_size / row_bytes != manifest.dimensions[1] ||
            manifest.byte_size % row_bytes)
            throw std::invalid_argument("paged PLE requires complete rows of at most one page");
        const auto bytes = ple_paged_cache_bytes;
        cache = std::make_shared<ple_reclaim::DirectPageCache>(mapping->open_direct_read_only(), mapping->bytes(), page,
            bytes, ple_reclaim::DirectPageCache::Read{}, ple_reclaim::DirectPageCache::TestRing{}, false, inflight_ios);
        ple_reclaim::RollingPages::Io io;
        io.evict = [reader = cache](auto pages) { reader->erase(pages); };
        io.resident = [reader = cache] { return reader->stats().used_bytes; };
        io.reclaimable = [](auto) { return true; };
        io.prepare = [reader = cache](auto pages) {
            const auto background = ple_reclaim::DirectReadScope::background();
            (void)reader->ensure(pages, background, !background);
        };
        io.owned = cache;
        const auto backing = mapping->file_backing_identity();
        auto manager = std::make_shared<ple_reclaim::ResidencyManager>(
            std::to_string(backing[0]) + ":" + std::to_string(backing[1]) + ":" + std::to_string(manifest.absolute_offset),
            table, generation, 1U, page, manifest.absolute_offset, row_bytes, manifest.dimensions[1], 1U, bytes, bytes, 1U,
            std::move(io));
        turn = manager->begin(std::move(mapping));
    }

    ~Impl() {
        {
            const std::lock_guard lock(mutex);
            stop = true;
        }
        wake.notify_all();
        if (worker.joinable()) worker.join();
        if (ple_paged_io_stats_enabled()) {
            const auto stats = cache->stats();
            std::fprintf(stderr, "ple-paged-direct/v1 backend=%s fallback_errno=%d reads=%llu bytes=%llu hits=%llu "
                "peak_inflight=%llu cache_bytes=%llu hidden_wait_ns=%llu exposed_wait_ns=%llu\n",
                cache->reader(), cache->fallback_errno(), static_cast<unsigned long long>(stats.reads),
                static_cast<unsigned long long>(stats.bytes), static_cast<unsigned long long>(stats.hits),
                static_cast<unsigned long long>(stats.peak_inflight), static_cast<unsigned long long>(stats.peak_owned_bytes),
                static_cast<unsigned long long>(stats.hidden_wait_ns), static_cast<unsigned long long>(stats.exposed_wait_ns));
        }
    }

    // Reserve room for read leases before calling the shared LRU. A warm batch
    // and concurrent demand readers cannot exhaust its slots with pinned pages.
    void source(std::uintptr_t address, std::uint64_t allocation, std::span<const std::uint64_t> ids,
        const std::function<void()>& copy) {
        if (ids.size() > row_limit) throw std::invalid_argument("paged PLE source batch exceeds the cache");
        {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return active_rows + ids.size() <= row_limit; });
            active_rows += ids.size();
        }
        const auto release = [&] {
            {
                const std::lock_guard lock(mutex);
                active_rows -= ids.size();
            }
            wake.notify_all();
        };
        try { turn->source(address, allocation, ids, copy); }
        catch (...) { release(); throw; }
        release();
    }

    void run() noexcept {
        std::unique_lock lock(mutex);
        while (!stop) {
            wake.wait(lock, [&] { return stop || !queued.empty(); });
            if (stop) break;
            auto ids = std::move(queued);
            queued.clear();
            lock.unlock();
            const ple_reclaim::DirectReadScope background(true);
            try { source(table, generation, ids, [] {}); } catch (...) {}
            lock.lock();
        }
    }
};

PagedPleSource::PagedPleSource(std::shared_ptr<const MappedModelFile> mapping, const ManifestTensor& manifest,
    const RuntimeTensorBinding& binding, unsigned inflight_ios)
    : impl_(std::make_unique<Impl>(std::move(mapping), manifest, binding, inflight_ios)) {}
PagedPleSource::~PagedPleSource() = default;
const char* PagedPleSource::reader() const noexcept { return impl_->cache->reader(); }
void PagedPleSource::source(std::uintptr_t table, std::uint64_t generation, std::span<const std::uint64_t> rows,
    const std::function<void()>& copy) { impl_->source(table, generation, rows, copy); }
void PagedPleSource::read_row(std::uint64_t row, std::span<std::byte> destination) const {
    impl_->turn->read_row(row, destination);
}
void PagedPleSource::warm(std::span<const std::uint64_t> rows) noexcept {
    if (rows.empty()) return;
    try {
        const std::lock_guard lock(impl_->mutex);
        const auto room = Impl::row_limit / 2U - impl_->queued.size();
        const auto count = std::min(room, rows.size());
        if (!count) return;
        if (!impl_->worker.joinable()) impl_->worker = std::thread([owner = impl_.get()] { owner->run(); });
        impl_->queued.insert(impl_->queued.end(), rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(count));
        impl_->wake.notify_all();
    } catch (...) {} // advisory I/O only
}

FileMappedPleEmbeddingLookupBackend::FileMappedPleEmbeddingLookupBackend() : FileMappedPleEmbeddingLookupBackend(ple_paged_enabled()) {}
FileMappedPleEmbeddingLookupBackend::FileMappedPleEmbeddingLookupBackend(bool page_heads, unsigned inflight_ios,
    std::shared_ptr<PagedPleSource> paged_source)
    : paged_source_(std::move(paged_source)), page_heads_(page_heads), inflight_ios_(inflight_ios) {
    if (inflight_ios > ple_paged_max_readers) throw std::invalid_argument("paged PLE reader cap exceeds maximum");
}
FileMappedPleEmbeddingLookupBackend::~FileMappedPleEmbeddingLookupBackend() {
    join_preissue();
    if (paged_read_) paged_read_->wait();
}

void FileMappedPleEmbeddingLookupBackend::preissue(std::span<const std::uint64_t> rows) noexcept {
    try {
        if (!preissue_route_ || !pending_.active || rows.empty() || prompt_view_) return;
        // The same source finish() will use; non-owned (mmap) sources gain nothing and are left alone.
        auto turn = pending_.residency;
        auto* const active = turn ? nullptr : ple_reclaim::active();
        if (turn ? !turn->owned_sources() : !(active && active->rolling() && pending_.rolling_source)) return;
        // The helper owns what it reads through (the turn, or the rolling source), never a borrowed pointer.
        std::shared_ptr<ple_reclaim::Prefetcher> source;
        if (!turn && !(source = active->weak_from_this().lock())) return;
        const auto table = pending_.table_address;
        const auto generation = pending_.mapping_generation;
        std::vector<std::uint64_t> ids(rows.begin(), rows.end());
        if (!preissue_) preissue_ = std::make_unique<PreissueWorker>();
        preissue_->submit([turn = std::move(turn), source = std::move(source), table, generation, ids = std::move(ids)] {
            // Background scope: these joins are not demand waits.
            const ple_reclaim::DirectReadScope scope(true);
            if (turn) (void)turn->warm(table, generation, ids);
            else source->source_copy(table, ids, [] {});
        });
    } catch (...) {}
}

void FileMappedPleEmbeddingLookupBackend::join_preissue() noexcept {
    if (preissue_) preissue_->wait();
}

void FileMappedPleEmbeddingLookupBackend::cancel(
    PleEmbeddingLookupHandle handle) noexcept {
    join_preissue();
    if (pending_.active &&
        handle != 0 &&
        handle == pending_.handle) {
        if (paged_read_) {
            paged_read_->wait();
            paged_read_.reset();
        }
        pending_ = {};
    }
}

std::uint64_t PlannedPleEmbeddingLookupBackend::cache_reservation_bytes(PlannedPleEmbeddingLookupPolicy policy) {
    if ((policy.cache_capacity_rows == 0) != (policy.cache_byte_budget == 0))
        throw std::invalid_argument("PLE row cache requires both capacity and byte budget");
    if (policy.cache_capacity_rows > std::numeric_limits<std::size_t>::max() / sizeof(CacheSlot) ||
        policy.cache_byte_budget > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("PLE row cache reservation exceeds native extent");
    return checked_add_lookup(policy.cache_byte_budget,
        checked_mul_lookup(policy.cache_capacity_rows, sizeof(CacheSlot)));
}
PlannedPleCacheStats PlannedPleEmbeddingLookupBackend::cache_stats() const noexcept { return cache_counters_; }
void PlannedPleEmbeddingLookupBackend::cache_count(std::uint64_t& counter) noexcept {
    if (counter == std::numeric_limits<std::uint64_t>::max()) cache_counters_.saturated = true;
    else ++counter;
}
void PlannedPleEmbeddingLookupBackend::cache_touch(std::size_t slot) noexcept {
    const auto previous = cache_slots_[slot].valid ? cache_slots_[slot].age : cache_rows_;
    for (auto& other : cache_slots_)
        if (other.valid && other.age < previous) ++other.age;
    cache_slots_[slot].age = 0;
}
void PlannedPleEmbeddingLookupBackend::cache_admit(const PleEmbeddingLookupRequest& request) {
    if (!policy_.cache_capacity_rows) return;
    const auto& m = *request.table_manifest;
    const auto& r = *request.table_runtime;
    if (!r.allocation_generation) throw std::invalid_argument("PLE row cache requires a live table allocation generation");
    if (request.row_bytes > policy_.cache_byte_budget)
        throw std::invalid_argument("PLE row cache byte budget cannot retain one complete row");
    const bool same = cache_manifest_ == &m && cache_runtime_ == &r && cache_row_bytes_ == request.row_bytes &&
        cache_offset_ == m.absolute_offset && cache_table_bytes_ == m.byte_size && cache_table_rows_ == m.dimensions[1] &&
        cache_binding_.tensor_index == r.tensor_index && cache_binding_.storage == r.storage &&
        cache_binding_.address == r.address && cache_binding_.bytes == r.bytes &&
        cache_binding_.allocation_generation == r.allocation_generation && cache_binding_.owner_node == r.owner_node;
    if (same) return;
    if (cache_manifest_) cache_count(cache_counters_.invalidations);
    for (auto& slot : cache_slots_) slot = {};
    cache_counters_.resident_rows = 0;
    cache_manifest_ = &m; cache_runtime_ = &r; cache_binding_ = r;
    cache_row_bytes_ = request.row_bytes; cache_offset_ = m.absolute_offset;
    cache_table_bytes_ = m.byte_size; cache_table_rows_ = m.dimensions[1];
    cache_rows_ = std::min(policy_.cache_capacity_rows, policy_.cache_byte_budget / cache_row_bytes_);
}
void PlannedPleEmbeddingLookupBackend::cache_insert(std::uint64_t row, const std::byte* bytes) noexcept {
    std::size_t chosen = 0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(cache_rows_); ++i) {
        if (cache_slots_[i].valid && cache_slots_[i].row == row) { cache_touch(i); return; }
        if (!cache_slots_[i].valid) { chosen = i; break; }
        if (cache_slots_[i].age > cache_slots_[chosen].age) chosen = i;
    }
    auto& slot = cache_slots_[chosen];
    if (slot.valid) cache_count(cache_counters_.evicted);
    else ++cache_counters_.resident_rows;
    cache_touch(chosen);
    std::memcpy(cache_bytes_.data() + chosen * static_cast<std::size_t>(cache_row_bytes_), bytes,
        static_cast<std::size_t>(cache_row_bytes_));
    slot.row = row; slot.valid = true;
    cache_count(cache_counters_.inserted);
}

PlannedPleEmbeddingLookupBackend::PlannedPleEmbeddingLookupBackend(
    SparseLookupIoSource& source,
    PlannedPleEmbeddingLookupPolicy policy, std::shared_ptr<const void> source_owner)
    : source_(&source),
      policy_(policy), source_owner_(std::move(source_owner)) {
    if (policy_.cpu_helper_threads > 8U)
        throw std::invalid_argument("planned PLE CPU helper budget must be zero or 1..8");
    if (policy_.cache_capacity_rows && (!source_owner_ || !policy_.cache_model_content.valid()))
        throw std::invalid_argument("PLE row cache requires retained immutable source and model content identity");
    const auto reservation = cache_reservation_bytes(policy_);
    cache_slots_.resize(static_cast<std::size_t>(policy_.cache_capacity_rows));
    cache_bytes_.resize(static_cast<std::size_t>(policy_.cache_byte_budget));
    cache_counters_.reserved_bytes = reservation;
    if (policy_.max_inflight_ios == 0) {
        throw std::invalid_argument(
            "planned PLE lookup requires non-zero inflight depth");
    }
}

std::uint64_t
PlannedPleEmbeddingLookupBackend::implementation_identity() const noexcept {
    constexpr std::uint64_t base =
        0x504c45504c414e31ULL;
    const auto legacy = base ^
           (policy_.max_rows_per_io << 17U) ^
           (policy_.max_inflight_ios << 33U);
    if (!policy_.cpu_helper_threads && !policy_.cache_capacity_rows) return legacy;
    auto hash = legacy;
    for (const auto value : {0x504c454350554231ULL, static_cast<unsigned long long>(policy_.cpu_helper_threads)})
        for (unsigned shift = 0; shift < 64; shift += 8)
            hash = (hash ^ ((value >> shift) & 255ULL)) * 1099511628211ULL;
    if (policy_.cache_capacity_rows)
        for (const auto value : {0x504c45524f574331ULL, static_cast<unsigned long long>(policy_.cache_capacity_rows),
                static_cast<unsigned long long>(policy_.cache_byte_budget)})
            for (unsigned shift = 0; shift < 64; shift += 8)
                hash = (hash ^ ((value >> shift) & 255ULL)) * 1099511628211ULL;
    if (policy_.cache_capacity_rows)
        for (const auto byte : policy_.cache_model_content.bytes)
            hash = (hash ^ byte) * 1099511628211ULL;
    return hash ? hash : 1;
}

PleEmbeddingLookupHandle
PlannedPleEmbeddingLookupBackend::start(
    const PleEmbeddingLookupRequest& request) {
    if (pending_.active) {
        throw std::logic_error(
            "planned PLE backend already has an active lookup");
    }
    if (source_ == nullptr ||
        request.row_ids.empty() ||
        request.row_ids.size() >
            PleHistoryHashContract::maximum_heads ||
        request.row_bytes == 0 ||
        request.table_manifest == nullptr ||
        request.table_runtime == nullptr) {
        throw std::invalid_argument(
            "planned PLE lookup request is incomplete");
    }

    const auto& manifest =
        *request.table_manifest;
    const auto& runtime =
        *request.table_runtime;

    if (manifest.role !=
            TensorRole::ngram_table ||
        manifest.dimensions.size() < 2 ||
        manifest.dimensions[0] == 0 ||
        manifest.dimensions[1] == 0 ||
        manifest.ggml_type != 30) {
        throw std::invalid_argument(
            "planned PLE lookup requires a BF16 n-gram table");
    }

    const auto expected_row_bytes =
        checked_mul_lookup(
            manifest.dimensions[0],
            2ULL);
    if (request.row_bytes !=
        expected_row_bytes) {
        throw std::invalid_argument(
            "planned PLE row size does not match table geometry");
    }
    if (!runtime_tensor_file_backed(
            runtime.storage) ||
        runtime.bytes <
            manifest.byte_size) {
        throw std::invalid_argument(
            "planned PLE lookup requires a file-backed tensor binding");
    }

    const auto minimum_bytes =
        checked_mul_lookup(
            manifest.dimensions[1],
            request.row_bytes);
    if (manifest.byte_size <
        minimum_bytes) {
        throw std::invalid_argument(
            "planned PLE tensor is smaller than declared rows");
    }

    for (const auto row :
         request.row_ids) {
        if (row >=
            manifest.dimensions[1]) {
            throw std::out_of_range(
                "planned PLE row id exceeds table row count");
        }
    }

    cache_admit(request);
    std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> missing_rows{};
    std::array<std::size_t, PleHistoryHashContract::maximum_heads> cached_slots{};
    cached_slots.fill(std::numeric_limits<std::size_t>::max());
    std::size_t missing_count = 0;
    for (std::size_t output = 0; output < request.row_ids.size(); ++output) {
        if (policy_.cache_capacity_rows) {
            for (std::size_t slot = 0; slot < static_cast<std::size_t>(cache_rows_); ++slot)
                if (cache_slots_[slot].valid && cache_slots_[slot].row == request.row_ids[output]) {
                    cached_slots[output] = slot;
                    break;
                }
        }
        if (cached_slots[output] == std::numeric_limits<std::size_t>::max()) {
            missing_rows[missing_count++] = request.row_ids[output];
            if (policy_.cache_capacity_rows) cache_count(cache_counters_.misses);
        } else cache_count(cache_counters_.hits);
    }
    SparseLookupRequest sparse_request;
    sparse_request.table_rows =
        manifest.dimensions[1];
    sparse_request.row_bytes =
        request.row_bytes;
    sparse_request.cache_capacity_rows = 0;
    sparse_request.max_rows_per_io =
        policy_.max_rows_per_io;
    sparse_request.max_inflight_ios =
        policy_.max_inflight_ios;
    sparse_request.row_ids = std::span<const std::uint64_t>(missing_rows).first(missing_count);

    SparseLookupPlan plan;
    if (missing_count) plan = build_sparse_lookup_plan(sparse_request);
    for (auto& operation :
         plan.io_plan) {
        if (operation.byte_offset >
                manifest.byte_size ||
            operation.byte_count >
                manifest.byte_size -
                    operation.byte_offset) {
            throw std::out_of_range(
                "planned PLE I/O exceeds tensor range");
        }
        operation.byte_offset =
            checked_add_lookup(
                manifest.absolute_offset,
                operation.byte_offset);
    }

    if (next_handle_ == 0) {
        throw std::overflow_error(
            "planned PLE lookup handle space exhausted");
    }

    const auto handle =
        next_handle_++;
    auto* source =
        source_;
    const auto helper_threads = policy_.cpu_helper_threads;
    std::future<ReadResult> future;
    if (missing_count) future = std::async(
            std::launch::async,
            [work = std::move(plan), source, helper_threads]() mutable {
                auto execution = helper_threads
                    ? execute_sparse_lookup_io_plan(work, *source, helper_threads)
                    : execute_sparse_lookup_io_plan(work, *source);
                return ReadResult{std::move(work.io_plan), std::move(execution)};
            });

    pending_.cached_slots = cached_slots;
    pending_.cache_enabled = policy_.cache_capacity_rows != 0;
    pending_.handle =
        handle;
    pending_.row_bytes =
        request.row_bytes;
    pending_.row_count =
        static_cast<std::uint32_t>(
            request.row_ids.size());
    std::copy(
        request.row_ids.begin(),
        request.row_ids.end(),
        pending_.row_ids.begin());
    pending_.future =
        std::move(future);
    pending_.active = true;
    return handle;
}

void PlannedPleEmbeddingLookupBackend::finish(
    PleEmbeddingLookupHandle handle,
    std::span<std::byte> destination) {
    if (!pending_.active ||
        handle == 0 ||
        handle != pending_.handle) {
        throw std::invalid_argument(
            "planned PLE lookup handle is not active");
    }

    const auto required =
        checked_mul_lookup(
            pending_.row_count,
            pending_.row_bytes);
    if (destination.size() <
        required) {
        throw std::invalid_argument(
            "planned PLE lookup destination is undersized");
    }

    auto current =
        std::move(pending_);
    pending_ = {};

    const auto result = current.future.valid() ? current.future.get() : ReadResult{};
    const auto& execution = result.execution;
    if (execution.operation_payloads.size() != result.io_plan.size()) {
        throw std::logic_error(
            "planned PLE execution payload count mismatch");
    }

    for (std::uint32_t output_row = 0;
         output_row < current.row_count;
         ++output_row) {
        const auto row =
            current.row_ids[output_row];
        const std::byte* source_row = nullptr;
        const auto cached = current.cached_slots[output_row];
        if (current.cache_enabled && cached != std::numeric_limits<std::size_t>::max())
            source_row = cache_bytes_.data() + cached * static_cast<std::size_t>(current.row_bytes);

        for (std::size_t operation_index = 0;
             source_row == nullptr && operation_index < result.io_plan.size();
             ++operation_index) {
            const auto& operation = result.io_plan[operation_index];
            if (row <
                    operation.first_row ||
                row >=
                    operation.first_row +
                        operation.row_count) {
                continue;
            }

            const auto within_rows =
                row -
                operation.first_row;
            const auto within_bytes =
                checked_mul_lookup(
                    within_rows,
                    current.row_bytes);
            const auto& payload =
                execution.operation_payloads[
                    operation_index];
            if (within_bytes >
                    payload.size() ||
                current.row_bytes >
                    payload.size() -
                        static_cast<std::size_t>(
                            within_bytes)) {
                throw std::logic_error(
                    "planned PLE payload is missing requested row bytes");
            }

            source_row =
                payload.data() +
                static_cast<std::size_t>(
                    within_bytes);
            break;
        }

        if (source_row == nullptr) {
            throw std::logic_error(
                "planned PLE requested row has no owning I/O operation");
        }

        std::memcpy(
            destination.data() +
                static_cast<std::size_t>(
                    checked_mul_lookup(
                        output_row,
                        current.row_bytes)),
            source_row,
            static_cast<std::size_t>(
                current.row_bytes));
    }
    if (current.cache_enabled)
        for (std::uint32_t row = 0; row < current.row_count; ++row)
            cache_insert(current.row_ids[row], destination.data() +
                static_cast<std::size_t>(row * current.row_bytes));
}

void PlannedPleEmbeddingLookupBackend::cancel(
    PleEmbeddingLookupHandle handle) noexcept {
    if (!pending_.active ||
        handle == 0 ||
        handle != pending_.handle) {
        return;
    }

    auto cancelled =
        std::move(pending_);
    pending_ = {};
    // std::future from std::launch::async joins on destruction. The source
    // contract has no cancellation primitive yet, so cancel is fail-closed:
    // results are discarded and no exception escapes this noexcept boundary.
    static_cast<void>(cancelled);
}

}  // namespace strix
