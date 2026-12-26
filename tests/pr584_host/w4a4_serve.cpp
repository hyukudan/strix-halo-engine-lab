// Exercise DS41's D1 admission and actual allocation calls with synthetic
// HIP/MemAvailable counters. Reserve address space only. The fake enqueues
// mark layers and owned slots to check reuse without device arithmetic.
#include "strix/deepseek41_prefill.hpp"
#include "strix/deepseek41_serve_sched.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/ds41_engram.hpp"
#include "strix/ds41_attention.hpp"
#include "strix/exec/arena.hpp"
#include "strix/ds41_dense_geometry.hpp"
#include "strix/ds41_expert_tp.hpp"
#include "strix/ds41_w4a4_cache.hpp"
#include "strix/hip_ds41_prefill.hpp"
#include "strix/levers.hpp"
#include "strix/moe/expert_gemm_override.hpp"
#include "strix/profile/decline.hpp"
#include "w4a4_plan.inc"
#include "moe_core/routed_iu4a4.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <bit>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#undef small
#else
#include <sys/mman.h>
#endif

namespace ds41 = strix::ds41;
namespace cache = ds41::w4a4_cache;
using strix::host_memory::kGiB;
using strix::host_memory::kMiB;

void require(bool ok, const char* message) {
    if (!ok) throw std::logic_error(message);
}

struct Memory {
    std::uint64_t device = 0, host = 0, live = 0, peak = 0;
    unsigned attempts = 0, fail = 0, pressure_at = 0;
    std::uint64_t remaining = 0, page = 1;
    bool query_error = false, unknown_device = false;
    int error = 0;
    std::map<void*, std::size_t> allocations;

    // Bound addresses by the request, while free counters track the
    // independently rounded backing of each live allocation.
    std::uint64_t backing(std::size_t n) const { return (n + page - 1U) / page * page; }
    void reset(std::uint64_t hip, std::uint64_t available, std::uint64_t granule = 1U) {
        require(allocations.empty() && !live && !error, "leak or pending error between runs");
        page = granule;
        device = hip;
        host = available;
        peak = attempts = fail = pressure_at = 0;
        query_error = unknown_device = false;
    }
    bool contains(const void* p, std::size_t n) const {
        const auto address = reinterpret_cast<std::uintptr_t>(p);
        for (auto [base, bytes] : allocations) {
            const auto start = reinterpret_cast<std::uintptr_t>(base);
            if (n <= bytes && address >= start && address - start <= bytes - n) return true;
        }
        return false;
    }
    std::uint64_t free(std::uint64_t limit) const { return limit > live ? limit - live : 0U; }
} pool;

using hipStream_t = void*;
using hipEvent_t = void*;
constexpr int hipSuccess = 0, hipErrorOutOfMemory = 2, hipDeviceAttributeIntegrated = 1;
constexpr int hipMemcpyDeviceToHost = 1, hipMemcpyHostToDevice = 2;
int hipGetLastError() { return std::exchange(pool.error, 0); }
int hipGetDevice(int* d) { *d = 0; return 0; }
int hipDeviceGetAttribute(int* v, int, int) {
    if (pool.unknown_device) return pool.error = 7;
    *v = 1;
    return 0;
}
int hipMemGetInfo(std::size_t* room, std::size_t* total) {
    if (pool.query_error) return pool.error = 7;
    *room = pool.free(pool.device);
    *total = 128U * kGiB;
    return 0;
}
strix::host_memory::Reading snapshot() { return {128U * kGiB, kMiB, pool.free(pool.host), true}; }
int hipMalloc(void** p, std::size_t bytes) {
    if (++pool.attempts == pool.fail) return pool.error = hipErrorOutOfMemory;
    const auto charge = pool.backing(bytes);
    require(charge <= pool.free(std::min(pool.host, pool.device)) &&
            pool.free(std::min(pool.host, pool.device)) - charge >= 4U * kGiB, "allocation consumed the UMA reserve");
#ifdef _WIN32
    *p = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE);
    require(*p && VirtualAlloc(*p, 1, MEM_COMMIT, PAGE_READWRITE), "test address reservation");
#else
    *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    require(*p != MAP_FAILED, "test address reservation");
#endif
    pool.allocations.emplace(*p, bytes);
    pool.live += charge;
    pool.peak = std::max(pool.peak, pool.live);
    if (pool.pressure_at == pool.attempts) pool.host = pool.live + pool.remaining;
    return 0;
}
int hipFree(void* p) {
    if (!p) return 0;
    const auto bytes = pool.allocations.at(p);
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, bytes);
#endif
    pool.live -= pool.backing(bytes);
    pool.allocations.erase(p);
    return 0;
}
int hipMemset(void* p, int v, std::size_t n) { std::memset(p, v, n); return 0; }
int hipMemsetAsync(void* p, int v, std::size_t n, hipStream_t) { return hipMemset(p, v, n); }
int hipMemcpyAsync(void* p, const void* src, std::size_t n, int, hipStream_t) { std::memcpy(p, src, n); return 0; }
int hipStreamSynchronize(hipStream_t) { return 0; }
int hipEventCreate(hipEvent_t*) { return 0; }
int hipEventDestroy(hipEvent_t) { return 0; }
int hipEventRecord(hipEvent_t, hipStream_t) { return 0; }
int hipEventElapsedTime(float*, hipEvent_t, hipEvent_t) { return 0; }
void check(int status, const char* message) { if (status) throw std::runtime_error(message); }
#include "shared_dev.inc"
#include "w4a4_temp.inc"

namespace strix::ds41 {
#include "w4a4_moe.inc"
}
namespace strix::hip_ggml {
constexpr unsigned type_iq2_xxs = 16U, type_q2_k = 10U;
}
namespace strix::moe_core::grouped_iu4a4_csr::hip {
struct StoredMatrix { const std::uint8_t* base; std::size_t expert_bytes, row_bytes; };
struct StoredExperts { StoredMatrix gate, up, down; unsigned gate_up_type, down_type; };
unsigned searches = 0;
std::optional<unsigned> traced_base;
std::optional<std::size_t> expected_down_row_bytes;
std::optional<unsigned> expected_inter;
bool fail_next = false;
std::vector<std::pair<unsigned, unsigned>> ranges;
void commit_page(void* p) {
#ifdef _WIN32
    require(VirtualAlloc(p, 1, MEM_COMMIT, PAGE_READWRITE) != nullptr, "test page commit");
#else
    (void)p;
#endif
}
int enqueue_stream_gguf_steps(StoredExperts w, unsigned experts, unsigned hidden, unsigned inter, bool full,
                              rot::WeightRule, rot::WeightRule, float* table, hipStream_t) {
    if (expected_down_row_bytes) require(w.down.row_bytes == *expected_down_row_bytes, "wrong down row stride");
    if (expected_inter) require(inter == *expected_inter, "wrong intermediate width");
    require(pool.contains(table, step_table_floats(experts, hidden, inter, full) * sizeof(float)), "step table overflow");
    ++searches;
    commit_page(table);
    *table = *w.gate.base;
    return 0;
}
int enqueue_stream_gguf(StoredExperts w, unsigned experts, unsigned hidden, unsigned inter, bool full, const float* table,
                        std::uint8_t* codes, hipStream_t, rot::WeightRule, rot::WeightRule) {
    if (expected_down_row_bytes) require(w.down.row_bytes == *expected_down_row_bytes, "wrong down row stride");
    if (expected_inter) require(inter == *expected_inter, "wrong intermediate width");
    require(w.down.expert_bytes == std::size_t{hidden} * w.down.row_bytes &&
            w.gate.expert_bytes == std::size_t{inter} * w.gate.row_bytes, "wrong expert byte stride");
    require(pool.contains(codes, stream_layout(experts, hidden, inter, full).bytes) &&
            pool.contains(table, step_table_floats(experts, hidden, inter, full) * sizeof(float)), "image overflow");
    require(*table == *w.gate.base && *w.gate.base == *w.up.base && *w.up.base == *w.down.base,
            "encoding with another image's steps or the wrong local weights");
    *codes = *w.gate.base;
    return 0;
}
}
namespace strix::moe_core::routed_iu4a4 {
struct Buffers { unsigned* plan; std::uint8_t* workspace; float* slots; unsigned* status; };
struct A8Rows { const std::int8_t* codes; const float* deltas; unsigned hidden; };
unsigned gate_only_passes = 0;
template<unsigned E, unsigned K>
int trace_pass(const unsigned* ids, unsigned n, unsigned cap, Owned owned, csr::Image image, Buffers b, bool full) {
    using S = Sizes<E, K>;
    require((image.down_steps != nullptr) == full && (image.down_codes != nullptr) == full, "wrong projection image");
    if (!full) ++gate_only_passes;
    csr::hip::ranges.emplace_back(owned.first, owned.end);
    require(owned.count() == image.experts, "wrong local image extent");
    if (std::exchange(csr::hip::fail_next, false)) *b.status |= kPlanFailed;
    const auto offset = csr::hip::traced_base ? owned.first - *csr::hip::traced_base : 0U;
    require(*image.gate_up_steps == *image.gate_up_codes && *image.gate_up_codes == ((*ids + offset) & 0xFFU), "stale table or code hit");
    require(n <= cap && b.workspace == reinterpret_cast<std::uint8_t*>(b.plan) + S::plan(cap) &&
            b.workspace + S::workspace(cap, image.hidden, image.intermediate) <= reinterpret_cast<std::uint8_t*>(b.slots),
            "shared scratch overlapped live slots");
    if (csr::hip::traced_base) {
        for (std::size_t s = 0; s < std::size_t{n} * K; ++s) {
            if (!owned.holds(ids[s])) continue;
            auto& marker = b.slots[s * (full ? image.hidden : image.intermediate)];
            require(marker == -1.0F, "raw slot written twice");
            marker = static_cast<float>(*image.gate_up_codes + owned.local(ids[s]));
        }
    }
    return 0;
}
template<unsigned E, unsigned K, class Act>
int enqueue_owned(const unsigned* ids, unsigned n, unsigned cap, Owned owned, A8Rows, Act, csr::Image image, Buffers b, hipStream_t) {
    return trace_pass<E, K>(ids, n, cap, owned, image, b, true);
}
template<unsigned E, unsigned K, class Act>
int enqueue_owned_gate_up(const unsigned* ids, unsigned n, unsigned cap, Owned owned, A8Rows, Act, csr::Image image, Buffers b, hipStream_t) {
    return trace_pass<E, K>(ids, n, cap, owned, image, b, false);
}
}
namespace w4a4 {
struct Act { float limit; };
#include "w4a4_routed.inc"
}

constexpr unsigned prompt = 31U * 1024U, threshold = 8192U;
const auto extra = cache::a8_layers("1-3,36-38").value();
using Mask = std::vector<std::uint8_t>;
struct Rank {
    strix::deepseek41::PrefillOptions options;
    strix::deepseek41::TargetModel model;
    bool overlap = true;
    std::size_t engram_pinned_bytes = 0;
    Rank() {
        namespace spec = cache::model;
        options.world = 2;
        options.max_positions = 36864;
        options.draft_rows = 128;
        options.moe_chunk_rows = 4096;
        model.config.hidden_size = spec::dims::hidden;
        model.config.hc_mult = spec::extras::hc_mult;
        model.config.moe_intermediate_size = spec::dims::intermediate;
        model.config.num_attention_heads = spec::dims::n_heads;
        model.config.head_dim = spec::dims::head_dim;
        model.config.q_lora_rank = spec::attention::q_lora_rank;
        model.config.o_lora_rank = spec::attention::o_lora_rank;
        model.config.o_groups = spec::attention::o_groups;
        model.config.num_hidden_layers = spec::dims::layers;
        model.config.num_experts_per_tok = spec::moe::num_experts_per_tok;
        model.config.n_routed_experts = spec::moe::n_routed_experts;
        model.engram.max_ngram_size = spec::extras::engram_max_ngram_size;
        model.engram.n_heads = spec::extras::engram_n_heads;
        for (auto l : spec::extras::engram_layer_ids) model.engram.layer_ids.push_back(static_cast<unsigned>(l));
    }
    struct { unsigned expert_split = 192; } plan;
    bool moe_window_auto = true, moe_persist = true, expert_tp = false, external_moe_only = false;
    unsigned split_min_rows = 0, expert_first = 0, expert_end = 192, cache_limit = 64;
    unsigned w4a4_pair_min_rows = 0;
    std::uint64_t w4a4_pair_mask = 0, w4a4_pair_down = 0;
    void* moe_tail = nullptr;
    std::uint64_t moe_tail_bytes = 0;
    hipStream_t stream = nullptr;
    std::array<std::uint8_t, 40> labels{};
    Dev<float> sh_gate, sh_up, streams[2];
    std::unique_ptr<ds41::PrefillMoe> moe;
    std::unique_ptr<w4a4::Routed> w4a4_routed;
    static unsigned prefill_moe_window_cap() { return 16384U; }
    static bool prefill_moe_pass_window() { return true; }
    unsigned w4a4_cache_layers() const { return cache_limit; }
    ds41::PrefillMoeWeights moe_weights(unsigned) const {
        ds41::PrefillMoeWeights w;
        w.gate = w.up = w.down = this;
        w.hidden = w4a4::kHidden;
        w.inter = w4a4_inter();
        w.down_width = expert_tp ? (ds41::expert_tp::half + 255U) / 256U * 256U : 0U;
        return w;
    }
#include "w4a4_admission.inc"

    Mask layers(cache::A8Override excluded = extra, unsigned rows = prompt) const {
        return cache::layer_mask(planned_layer_rows(rows), threshold, excluded);
    }
};

struct Exchange {
    bool peer_ok = true;
    unsigned votes = 0;
    void exchange_host(std::span<const std::byte>, std::span<std::byte> in, strix::dist::Tag) {
        const std::uint64_t ok = peer_ok ? 1U : 0U;
        std::memcpy(in.data(), &ok, sizeof(ok));
        ++votes;
    }
};

// Feed the pair vote another rank's capacities and allocation outcome.
struct Admission {
    Rank& m;
    Mask mask;
    cache::Window w4a4_window;
    std::string w4a4_memory;
    cache::Vote w4a4_vote;
    Exchange exchange;

    explicit Admission(Rank& rank, cache::A8Override excluded = extra, unsigned rows = prompt)
        : m(rank), mask(m.layers(excluded, rows)) {
        w4a4_memory = m.check_w4a4(mask, rows, w4a4_window);
        if (w4a4_memory.empty()) w4a4_vote = {threshold, w4a4_window.rows, m.w4a4_cache_fit(mask, w4a4_window)};
    }
    bool commit(cache::Vote other, std::optional<std::uint64_t> peer_down = {}) {
        using Vote = cache::Vote;
        constexpr bool d1_w4a4 = true;
        constexpr auto w4a4_min = threshold;
        struct { Exchange* communicator; } o{&exchange};
        const auto bits = cache::layer_bits(mask);
        const auto down = cache::down_a8_bits(mask);
        const std::array<std::uint64_t, 6> mine{0, 0, w4a4_vote.word(), bits, 0, down},
                                           peer{0, 0, other.word(), bits, 0, peer_down.value_or(down)};
        const auto& w4a4_mask = mask;
#include "w4a4_vote.inc"
        require(m.w4a4_pair_mask == (w4a4_pair ? bits : 0U), "vote published the wrong execution mask");
        require(m.w4a4_pair_down == (w4a4_pair ? down : 0U), "vote published the wrong projection mask");
        return w4a4_pair;
    }
    bool commit() { return commit(w4a4_vote); }
};

void fit() {
    pool.reset(12U * kGiB, 12U * kGiB);
    {
        ds41::PrefillMoeWeights w;
        w.hidden = 5120U;
        w.inter = 1152U;
        w.down_width = 1280U;
        w.external_slots = true;
        ds41::PrefillMoe slots(w, 6U, 384U, 384U, 256U, 0U, 384U, 0U, true);
        require(slots.scratch_bytes() == 31464448U && slots.slot_workspace_bytes() == 0U &&
                pool.allocations.size() == 1U, "external slots allocated incumbent scratch");
        ds41::PrefillMoe mixed(w, 6U, 384U, 384U, 4096U);
        require(mixed.scratch_bytes() == 574480128U, "mixed layers lost incumbent scratch");
    }
    // At these boundaries raw byte sums fit. Rounding each allocation
    // separately used to cause a decline during the second vote.
    for (auto page : {4096U, 65536U, 2097152U}) {
        for (auto mib : {12295U, 13312U, 13552U, 14336U, 15360U}) {
            const auto free = mib * kMiB;
            pool.reset(free, free, page);
            Rank rank;
            Admission a(rank);
            require(a.commit() && pool.peak + a.w4a4_window.staging + 4U * kGiB <= free,
                    "rounded cold plan lost W4A4 or consumed reserve");
            Admission warm(rank);
            require(warm.commit() && pool.peak + warm.w4a4_window.staging + 4U * kGiB <= free,
                    "rounded warm plan lost W4A4 or consumed reserve");
        }
    }
    // At request entry the model, drafter, KV for ctx 36864 and other
    // service allocations have already reduced MemAvailable.
    constexpr auto initial = 112U * kGiB, model = 80U * kGiB, drafter = 96U * kGiB / 10U;
    for (unsigned g = 12; g <= 20; ++g) {
        // The drafter and the smallest KV/service charge total exactly
        // 12 GiB. Keep the fractional byte rounding on the same side.
        const auto kv_and_service = 12U * kGiB - drafter + (20U - g) * kGiB;
        const auto available = initial - model - drafter - kv_and_service;
        require(available == g * kGiB, "incorrect request headroom");
        for (bool hip_limits : {false, true}) {
            pool.reset(hip_limits ? available : 32U * kGiB, hip_limits ? 32U * kGiB : available, 2U * kMiB);
            Rank rank;
            if (hip_limits) { rank.options.rank = 1; rank.expert_first = 192; rank.expert_end = 384; }
            Admission a(rank);
            const auto v = a.w4a4_vote;
            require(a.commit() && a.exchange.votes == 1, "cold pair failed admission");
            require(rank.w4a4_pair_mask == 0xFFFF0U && a.w4a4_window.tables == 16U, "cone or A8 exclusions miscounted");
            const auto& routed = *rank.w4a4_routed;
            require(routed.steps().held == 16U && routed.cached_layers(a.mask) == v.codes, "allocation differed from vote");
            for (unsigned l = 0; l < 40; ++l) require(routed.holds(l) == (l >= 4 && l < 20), "excluded layer charged");
            require(rank.moe && rank.moe->chunk_rows() == v.rows && rank.moe->has_joint(), "deferred MoE allocation");
            const auto expected = available - 4U * kGiB - a.w4a4_window.cache_budget + v.codes * routed.cache_bytes();
            const auto payload = std::uint64_t{prompt / 2U} * 48U * 264U;
            const auto metadata = pool.backing(std::uint64_t{prompt + 1U} * 48U * 8U) +
                                  pool.backing(prompt / 2U * 48U * sizeof(ds41::EngramRowRequest));
            const auto staged = pool.backing(payload) + metadata;
            require(a.w4a4_window.staging == staged && pool.live + staged == expected &&
                    pool.peak == pool.live, "admission missed bytes or allocated a second workspace");
            require(v.rows == (g == 12 ? 6144U : g == 13 ? 11264U : 16384U) &&
                    v.codes == (g < 18 ? 0U : 1U), "unexpected cold capacity");
            rank.engram_pinned_bytes = payload;
            require(rank.pending_engram_bytes(prompt) == metadata, "retained host payload charged twice");
            std::cout << g << " GiB rows=" << v.rows << " codes=" << v.codes << " peak_with_staging=" << expected << '\n';
        }
    }
    // Feed the two real offers to the opposite peers. Either reading
    // can limit the pair. Replay with and without the extra A8 list.
    for (const auto excluded : {extra, cache::A8Override{}}) {
        cache::Vote offers[2]{};
        for (bool commit : {false, true}) for (unsigned r = 0; r < 2; ++r) {
            pool.reset((r ? 20U : 32U) * kGiB, (r ? 32U : 12U) * kGiB);
            Rank rank;
            rank.options.rank = r;
            rank.expert_first = r * 192U;
            rank.expert_end = rank.expert_first + 192U;
            Admission a(rank, excluded);
            if (!commit) {
                offers[r] = a.w4a4_vote;
                continue;
            }
            require(offers[0].rows < offers[1].rows && offers[0].codes < offers[1].codes &&
                    a.commit(offers[1U - r]) && rank.moe->chunk_rows() == offers[0].rows &&
                    !rank.w4a4_routed->cached_layers(a.mask) &&
                    rank.w4a4_routed->steps().selected == (excluded.all ? 16U : 19U),
                    "asymmetric pair did not allocate the smaller offer on both ranks");
        }
    }
    for (const auto cap : {2048U, 4096U}) {
        pool.reset(12U * kGiB, 12U * kGiB);
        Rank rank;
        rank.options.moe_chunk_rows = cap;
        rank.moe_window_auto = false;
        require(Admission(rank).commit() && rank.moe->chunk_rows() == cap, "explicit MoE cap exceeded");
    }
    for (const auto cap : {0U, 1U}) {
        pool.reset(20U * kGiB, 20U * kGiB);
        Rank rank;
        rank.cache_limit = cap;
        Admission a(rank);
        require(a.commit() && rank.w4a4_routed->cached_layers(a.mask) == cap, "explicit code cap");
    }
    for (const auto excluded : {extra, cache::A8Override{}}) {
        pool.reset(12U * kGiB, 12U * kGiB);
        Rank rank;
        rank.options.cone = false;
        Admission a(rank, excluded);
        require(a.commit() && rank.w4a4_routed->steps().selected == (excluded.all ? 32U : 38U) &&
                a.w4a4_window.tables == 18 && a.w4a4_vote.rows == 4096U && !a.w4a4_vote.codes,
                "full-row run cannot fit with a shared tail");
    }
}

// One 1,024-row chunk with individually rounded backing. Includes the
// MoE arena, joint input, shared projections, status and Engram staging.
constexpr auto kFixedMinimum = (204U + 6U + 2U * 20U + 2U + 216U) * kMiB;
constexpr auto kBorrowMinimum = kFixedMinimum + 204U * kMiB;  // one full step table
constexpr auto kFullMinimum = kBorrowMinimum + 3242U * kMiB;
constexpr auto kGateMinimum = kFixedMinimum + (136U + 2162U) * kMiB;

void pressure() {
    cache::Vote small, large;
    for (auto g : {12U, 20U}) {
        pool.reset(g * kGiB, g * kGiB);
        Rank rank;
        Admission a(rank);
        (g == 12 ? small : large) = a.w4a4_vote;
    }
    for (auto g : {12U, 20U}) {
        pool.reset(g * kGiB, g * kGiB);
        Rank rank;
        Admission a(rank);
        require(a.commit(g == 12 ? large : small) && rank.moe->chunk_rows() == small.rows &&
                !rank.w4a4_routed->cached_layers(a.mask), "asymmetric pair did not take both minima");
    }
    for (unsigned i = 0; i < 3; ++i) {
        pool.reset((i == 0 ? 2U : 20U) * kGiB, (i == 1 ? 2U : 20U) * kGiB);
        Rank rank;
        Admission a(rank);
        require(!a.commit(i == 2 ? cache::Vote{} : large) && !a.exchange.votes && !pool.attempts,
                "pressure on either rank must veto the pair before allocation");
    }
    const auto declines = strix::profile::process_declines().snapshot();
    require(!declines.empty() && strix::profile::decline_line(declines.front()).starts_with("strix-decline/v1 lever=STRIX_MOE_EXPERT_GEMM") &&
            declines.front().effective == "incumbent routed experts", "missing coordinated A8 decline");
    pool.reset(12U * kGiB, 20U * kGiB);
    {
        Rank rank;
        Admission a(rank);
        pool.host = 2U * kGiB;
        require(!a.commit() && a.exchange.votes && !pool.attempts, "stale snapshot after peer vote");
    }
    pool.reset(12U * kGiB, 12U * kGiB);
    {
        Rank rank;
        pool.query_error = true;
        require(!Admission(rank).commit() && !pool.error && !pool.attempts, "failed query must vote a clean decline");
        pool.query_error = false;
        pool.unknown_device = true;
        Admission a(rank);
        require(a.commit() && !pool.error && pool.live + a.w4a4_window.staging <= 4U * kGiB && a.w4a4_vote.rows == 1024U,
                "unknown device must retain the larger reserve");
    }
    // Drop to the floor immediately after each mandatory allocation.
    // No next buffer may be attempted, even inside a replacement pair.
    for (unsigned after = 1U; after <= 22U; ++after) {
        pool.reset(12U * kGiB, 12U * kGiB, 2U * kMiB);
        Rank rank;
        Admission a(rank);
        pool.pressure_at = after;
        pool.remaining = 4U * kGiB;
        require(!a.commit() && pool.attempts == after && a.exchange.votes == 1U,
                "pressure between allocations must stop and veto the pair");
        require(!rank.moe && !rank.w4a4_routed->steps().held && rank.sh_gate.n == rank.sh_up.n &&
                pool.free(pool.host) >= 4U * kGiB && !pool.error, "pressure left partial storage or an error");
    }
    for (auto after : {8U, 23U, 24U}) {
        pool.reset(21U * kGiB, 21U * kGiB);
        Rank rank;
        Admission a(rank);
        pool.pressure_at = after;
        pool.remaining = (after == 23U ? 5U : 3U) * kGiB;
        require(a.commit() == (after != 8U) && pool.attempts == after, "pressure during steps or code placement");
        require(rank.w4a4_routed->cached_layers(a.mask) == (after == 23U ? 1U : 0U) &&
                pool.free(pool.host) >= 4U * kGiB, "pressure failed to trim optional images and restore headroom");
    }
    // Exact threshold of the real one-chunk path, including staging.
    for (unsigned shortfall : {0U, 1U}) {
        Rank rank;
        const auto bytes = 4U * kGiB + kFullMinimum - shortfall;
        pool.reset(bytes, bytes, 2U * kMiB);
        Admission a(rank);
        require(a.commit() == !shortfall, "one-byte cold admission boundary");
        if (!shortfall) require(a.w4a4_vote.rows == 1024U && a.w4a4_window.tables == 1U, "minimum plan");
    }
    // With both residuals resident, test the actual one-byte boundary
    // of the striped image. Even this path must keep the entire floor.
    constexpr auto cutoff = 4U * kGiB + kBorrowMinimum;
    for (const auto available : {2U * kGiB, 3U * kGiB, cutoff - 1U, cutoff}) {
        pool.reset(12U * kGiB, 12U * kGiB, 2U * kMiB);
        Rank rank;
        for (auto& s : rank.streams) s = Dev<float>(16400U * 4U * w4a4::kHidden);
        const auto initial = pool.live;
        pool.host = pool.device = initial + available;
        Admission a(rank);
        const bool fits = available == cutoff;
        require(a.commit(large) == fits, "striped admission threshold");
        if (fits)
            require(a.w4a4_window.stripe == 75U && a.w4a4_vote.rows == 1024U && a.w4a4_window.tables == 1U &&
                    pool.live + a.w4a4_window.staging + 4U * kGiB == pool.host, "striped minimum allocation");
        else require(pool.live == initial && !a.exchange.votes, "rejected stripe allocated before vote");
    }
    // Fail scratch, status, a table, each FAST projection, shared arena,
    // packed joint inputs, or the peer. No W4A4 allocation may survive.
    for (auto failure : {1U, 2U, 9U, 19U, 20U, 21U, 22U, 0U}) {
        pool.reset(12U * kGiB, 12U * kGiB);
        Rank rank;
        Admission a(rank);
        pool.fail = failure;
        a.exchange.peer_ok = failure != 0U;
        require(!a.commit() && a.exchange.votes && !pool.error && !rank.moe && !rank.w4a4_routed->steps().held,
                "second vote did not unwind a failed allocation");
        require(pool.live == (rank.sh_gate.n ? 2U * (rank.sh_gate.n * sizeof(float) + 256U) : 0U), "failed vote leaked");
        pool.fail = 0;
        require(Admission(rank).commit(), "retry after allocation failure");
    }
    pool.reset(20U * kGiB, 20U * kGiB);
    Rank rank;
    pool.fail = 23;  // first optional code image
    Admission a(rank);
    require(a.commit() && !pool.error && !rank.w4a4_routed->cached_layers(a.mask), "code miss declined W4A4");
}

// Two pieces per layer must see the same encoded weights. Only the shared
// tail repeats its step searches on a warm prompt.
void run(Rank& rank, const Mask& mask, unsigned searches, unsigned hits) {
    auto& routed = *rank.w4a4_routed;
    w4a4::csr::hip::searches = 0;
    routed.begin_prompt();
    w4a4::routed::gate_only_passes = 0;
    for (unsigned l = 0; l < mask.size(); ++l) {
        if (!mask[l]) continue;
        auto& label = rank.labels[l];
        label = static_cast<std::uint8_t>(l);
        std::int8_t x{};
        float scale{};
        for (int i = 0; i < 2; ++i)
            routed.run(l, &label, &label, &label, &l, 1, &x, &scale, 10.0F, *rank.moe, nullptr, {}, mask[l] == cache::kRouteFull);
    }
    const auto t = routed.settle(nullptr);
    require(w4a4::routed::gate_only_passes == 2U * routed.steps().gate_only, "lost gate/up-only routes");
    require(w4a4::csr::hip::searches == searches && t.cache_hits == hits && t.encodes + hits == routed.steps().selected,
            "wrong step searches, encodes or hit count");
}

void reuse() {
    // A longer prompt needs more Engram staging. Return only enough
    // private steps to cover the growth, including the gate-only tail.
    for (auto policy : {extra, cache::a8_layers("1-3,36-38,4:down,6-8:down").value()}) {
        pool.reset(12U * kGiB, 12U * kGiB, 2U * kMiB);
        Rank rank;
        rank.cache_limit = 0;
        constexpr unsigned short_rows = 8193U;
        Admission first(rank, policy, short_rows);
        require(first.commit() && first.w4a4_window.tables == 16U, "short-prompt tables");
        run(rank, first.mask, 16, 0);
        const auto local = rank.w4a4_rank_rows(short_rows, rank.options.rank);
        rank.engram_pinned_bytes = rank.engram_requests(local) * ds41::engram_row_bytes;
        pool.host = pool.device = pool.live + 4U * kGiB + 16U * kMiB;
        const auto calls = pool.attempts;
        Admission longer(rank, policy);
        const auto lost = policy.down ? 2U : 1U;
        require(longer.commit() && longer.w4a4_window.tables == 16U - lost && pool.attempts == calls &&
                pool.free(pool.host) >= 4U * kGiB + longer.w4a4_window.staging, "step retirement for larger staging");
        run(rank, longer.mask, lost + 1U, 0);
        pool.host = pool.device = pool.live + 12U * kGiB;
        require(Admission(rank, policy).commit() && rank.w4a4_routed->steps().held == 16U, "table regrowth");
        run(rank, longer.mask, lost + 1U, 0);
        run(rank, longer.mask, 0, 0);
    }
    // With only one shared table, a larger staging payload can require
    // returning the previous window and allocating the minimum from cold.
    pool.reset(12U * kGiB, 12U * kGiB, 2U * kMiB);
    {
        Rank rank;
        for (auto& s : rank.streams) s = Dev<float>(16400U * 4U * w4a4::kHidden);
        pool.host = pool.device = pool.live + 4U * kGiB + kBorrowMinimum + 64U * kMiB;
        constexpr unsigned short_rows = 8193U;
        Admission first(rank, extra, short_rows);
        require(first.commit() && first.w4a4_window.tables == 1U && rank.moe->chunk_rows() == 2048U, "one-table window");
        const auto local = rank.w4a4_rank_rows(short_rows, rank.options.rank);
        rank.engram_pinned_bytes = rank.engram_requests(local) * ds41::engram_row_bytes;
        pool.host -= pool.backing(rank.engram_pinned_bytes);
        pool.device = pool.host;
        Admission longer(rank);
        require(longer.commit() && longer.w4a4_window.tables == 1U && rank.moe->chunk_rows() == 1024U &&
                pool.free(pool.host) >= 4U * kGiB + longer.w4a4_window.staging, "one-table retry exceeded the floor");
    }
    pool.reset(24U * kGiB, 24U * kGiB);
    {
        Rank rank;
        rank.options.world = 1;
        rank.expert_end = 384;
        rank.moe_persist = false;
        const auto mask = rank.layers();
        require(rank.admit_w4a4(mask, prompt).empty() && !rank.moe &&
                pool.live + rank.pending_moe_bytes(rank.w4a4_routed->window()) +
                rank.pending_engram_bytes(prompt) <= 20U * kGiB, "single-rank transient arena not budgeted");
    }
    pool.reset(12U * kGiB, 12U * kGiB);
    {
        Rank rank;
        rank.options.cone = false;
        Admission a(rank);
        require(a.commit() && a.w4a4_window.tables == 18U, "partial residency");
        run(rank, a.mask, 32, 0);
        // Finer backing than the cold allowance frees enough room for
        // one more table. Only its predecessor's shared tail needs work.
        const auto calls = pool.attempts;
        require(Admission(rank).commit() && pool.attempts == calls + 1U &&
                rank.w4a4_routed->steps().held == 19U, "actual backing did not admit another table");
        run(rank, a.mask, 15, 0);
        require(Admission(rank).commit() && pool.attempts == calls + 1U, "stable warm retry allocated again");
        run(rank, a.mask, 14, 0);
        pool.device = pool.host = 20U * kGiB + 512U * kMiB;
        require(Admission(rank).commit(), "step residency growth");
        require(!rank.w4a4_routed->cached_layers(a.mask), "replacement peak left no room for codes");
        run(rank, a.mask, 14, 0);
        require(Admission(rank).commit() && rank.w4a4_routed->cached_layers(a.mask) == 1, "cache after old arena released");
        run(rank, a.mask, 0, 0);
        run(rank, a.mask, 0, 1);
    }
    pool.reset(21U * kGiB, 21U * kGiB);
    {
        Rank rank;
        Admission a(rank, {});
        require(a.commit() && rank.w4a4_routed->steps().held == 19, "unmasked cone");
        run(rank, a.mask, 19, 0);
        Admission b(rank);
        require(b.commit() && !rank.w4a4_routed->holds(1U) && rank.w4a4_routed->steps().held == 16,
                "mask change kept excluded layers");
        run(rank, b.mask, 16, 0);
        run(rank, b.mask, 0, 2);
        pool.host = pool.live + 3U * kGiB;
        require(Admission(rank).commit() && rank.w4a4_routed->cached_layers(b.mask) < 2, "evict codes under pressure");
        rank.cache_limit = 0;
        require(Admission(rank).commit(), "clear remaining cache");
        pool.host = pool.live + 2U * kGiB;
        require(!Admission(rank).commit() && !rank.moe, "below-floor warm hit did not release");
    }
    pool.reset(12U * kGiB, 12U * kGiB);
    {
        Rank rank;
        rank.moe = rank.make_moe_scratch(rank.moe_weights(0U), 16384U);
        auto* const old = rank.moe.get();
        pool.device = pool.host = pool.live + 12U * kGiB;
        Admission a(rank);
        require(a.commit({threshold, 2048U, 0U}) && rank.moe.get() == old && rank.moe->has_joint() &&
                rank.w4a4_routed->window() == 2048U, "reuse wide A8 scratch for the narrower pair window");
        run(rank, a.mask, 16, 0);
    }
}

// Check the actual borrowed pointers against independent lists of
// simultaneous readers and writers, including the asynchronous exchanges.
void check_lifetimes(const LayerTemps& t, unsigned chunk_rows) {
    const auto base = reinterpret_cast<std::uintptr_t>(t.arena.p);
    const auto simultaneous = [&](const auto&... buffers) {
        std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
        const auto add = [&](const auto& v) {
            const auto begin = reinterpret_cast<std::uintptr_t>(v.p);
            const auto end = begin + v.n * sizeof(*v.p) + 256U;
            require(!v.owned && v.n && begin % 256U == 0U && begin >= base && end <= base + t.arena.n,
                    "phase view exceeds its arena or lost alignment");
            ranges.emplace_back(begin, end);
        };
        (add(buffers), ...);
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i)
            require(ranges[i - 1].second <= ranges[i].first, "concurrent phase views overlap");
    };
    simultaneous(t.erows, t.emb, t.ekv);
    const auto attention = [&](const auto&... tp) {
        simultaneous(t.qr, t.qcodes, t.qdeltas, t.qsums, t.kv, t.ckv, t.cscore, t.peer_kv, t.peer_ckv, t.peer_cscore,
                     t.iq, t.iw, t.q, t.o, t.ocodes, t.odeltas, t.osums, t.o_low, t.olcodes, t.oldeltas, t.olsums,
                     t.pack_send, t.pack_recv, tp...);
    };
    // TP attention runs only on unsplit passes, with one bank and this rank's
    // half of the heads (chunk_rows x QH / 2 of q and o). Its outputs may
    // borrow the idle tails of q and o; they must start past that half.
    const auto head = std::size_t{chunk_rows} * cache::model::dims::n_heads * cache::model::dims::head_dim / 2U;
    const auto in_tail = [head](const auto& y, const auto& owner) {
        return y.p >= owner.p + head && y.p + y.n <= owner.p + owner.n;
    };
    if (t.y_own.p >= t.q.p && t.y_own.p < t.q.p + t.q.n) {
        require(in_tail(t.y_own, t.q) && in_tail(t.y_other, t.o), "TP outputs overlap this rank's q or o heads");
        attention();
    } else {
        attention(t.y_own, t.y_other);
    }
    simultaneous(t.scores, t.sh_codes, t.sh_deltas, t.sh_sums, t.shared, t.pack_send, t.pack_recv);
    simultaneous(t.shared, t.half_own, t.half_other, t.half_recv);
    if (t.external_raw.n) simultaneous(t.external_raw, t.shared, t.half_own, t.half_other, t.half_recv);
}

// Exercise the actual startup switches in separate processes since the
// GEMM choice is cached. Grouped credit requires full external coverage.
void policy(std::uint64_t expected) {
    using strix::deepseek41::DevicePrefill;
    Rank rank;
    auto& opts = rank.options;
    opts.max_rows = 32768U;
    require(DevicePrefill::whole_prompt_row_savings(opts) == expected, "wrong startup credit for GEMM override");
    opts.row_split = false;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "unsplit request took credit");
    opts.row_split = true;
    opts.group_members = 2U;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "group storage took credit");
    opts.group_members = 0U;
    opts.expert_tp = true;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "expert TP took credit");
    opts.first_layer = 0U;
    opts.layers = 40U;
    opts.hybrid_layers.assign(opts.layers, true);
    const auto solo = DevicePrefill::whole_prompt_row_savings(opts);
    require(solo > 0U, "full external TP lost compact row storage");
    opts.group_members = 8U;
    require(DevicePrefill::whole_prompt_row_savings(opts) == solo, "group states disabled whole-prompt credit");
    namespace sc = strix::deepseek41::sched;
    sc::AutoPrefillRoom room;
    room.wide_pieces = true;
    room.whole_row_savings = DevicePrefill::whole_prompt_row_savings(opts);
    // Available after fixed reservations, including the member states.
    room.device_free = room.margin + sc::prefill_piece_bytes(opts.max_rows, opts.max_positions) - solo;
    require(sc::auto_prefill_rows(opts.max_positions, room, opts.max_rows) == opts.max_rows, "group lost split admission");
    --room.device_free;
    require(sc::auto_prefill_rows(opts.max_positions, room, opts.max_rows) < opts.max_rows, "group spent the margin");
    opts.max_rows = 4096U;
    const auto total = opts.max_rows + 4U * opts.window_rows;
    const auto store = strix::deepseek41::prefill_row_storage(opts, total, opts.split_min_rows);
    require(store.exchange == total / 2U + 2U * opts.window_rows && DevicePrefill::whole_prompt_row_savings(opts) == store.saved_bytes(total),
            "grouped 4096-row arena disagrees with startup credit");
    pool.reset(12U * kGiB, 12U * kGiB);
    for (const auto rows : {2048U, 4096U}) {
        const auto split = strix::deepseek41::prefill_row_storage(opts, rows + 4U * opts.window_rows, opts.split_min_rows);
        LayerTemps dry, wide;
        const auto elements = std::size_t{rows} * 6U * rank.model.config.hidden_size;
        dry.allocate_layer_temps(rank.model, opts, split, 1, true, elements, true);
        wide.allocate_layer_temps(rank.model, opts, split, 1, true, elements);
        check_lifetimes(wide, opts.chunk_rows);
        require(!dry.arena.p && dry.raw_growth == wide.raw_growth && wide.external_raw.n == elements,
                "external arena admission disagrees with allocation");
        if (rows == 2048U) require(!wide.raw_growth, "2048 raw slots grew the attention arena");
    }
    LayerTemps temps;
    temps.allocate_layer_temps(rank.model, opts, store, 1, true);
    check_lifetimes(temps, opts.chunk_rows);
    const auto heads = cache::model::dims::n_heads * cache::model::dims::head_dim;
    require(temps.q.n == opts.chunk_rows * heads && temps.o.n == temps.q.n, "group attention lost chunk capacity");
    namespace sv = strix::serve;
    sv::PrefillGroupCapacity cap;
    cap.members = opts.group_members;
    cap.rows = opts.chunk_rows;
    cap.member_rows = opts.group_rows;
    cap.window_rows = opts.window_rows;
    cap.local_rows = store.local;
    cap.split_class_mask = 1U;
    std::vector<sv::GroupCandidate> prompts;
    for (unsigned i = 0; i < opts.group_members; ++i) prompts.push_back({i, 24U, i, 3U});
    const auto planned = [&] { return sv::plan_prefill_group(prompts, {}, {}, 1e9, cap).size(); };
    require(planned() == 8U, "compact arena declined a C8 burst");
    cap.local_rows = 8U * 16U - 1U; // each 24-row member restarts with two local windows on rank zero
    require(planned() == 7U, "group ignored the local row limit");
    opts.hybrid_layers.back() = false;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "partial grouped TP took credit");
    opts.expert_tp = false;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "partial grouped coverage took native credit");
    opts.group_members = 0U;
    opts.expert_tp = true;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "partial external TP took credit");
    opts.expert_tp = false;
    opts.world = 1U;
    require(!DevicePrefill::whole_prompt_row_savings(opts), "single rank took credit");
}

// Start immediately after the target, drafter and KV. Carry actual
// residuals, activation storage and the server's estimate for the rest
// through the D1 vote and both allocation paths.
void startup() {
    namespace sc = strix::deepseek41::sched;
    namespace spec = cache::model;
    constexpr unsigned ctx = 36864, cap = 32768, W = 8, T = cap + 4 * W, C = 1024;
    constexpr auto storage = cache::row_storage(T, W, 9U, true, true);
    constexpr auto H = spec::dims::hidden, hc = spec::extras::hc_mult;
    constexpr auto QH = spec::dims::n_heads * spec::dims::head_dim;
    // Decode can hold the router as BF16 and Engram projections as FP8.
    // Charge prefill for both file-format copies even when only one is packed.
    constexpr auto cols = (spec::extras::engram_max_ngram_size - 1U) * spec::extras::engram_n_heads;
    constexpr auto weights = spec::dims::layers * spec::moe::n_routed_experts * H * sizeof(float) +
        std::size(spec::extras::engram_layer_ids) * cols * spec::extras::engram_head_dim * H * (hc + 1U) * 2U;
    constexpr auto credit = storage.saved_bytes(T);
    constexpr auto index_bytes = (T - storage.exchange) * std::size(spec::attention::index_source_layer_ids) *
        (spec::attention::index_topk + 1U) * 4U;
    static_assert(weights == 900U * kMiB && credit == 1950U * kMiB);
    policy(credit);
    require(w4a4::extra_a8() == extra, "server A8 override did not reach admission");
    static_assert(storage.local == 16400 && storage.exchange == 16416);
    for (unsigned g = 12; g <= 20; ++g) for (bool after_a8 : {false, true}) {
        const auto room = g * kGiB;
        sc::AutoPrefillRoom r;
        r.wide_pieces = true;
        r.device_free = r.mem_available = room;
        r.own_weights = weights;
        if (g == 12) require(sc::auto_prefill_rows(ctx, r, cap) == 16384U, "old estimate did not split the prompt");
        r.whole_row_savings = credit;
        require(sc::auto_prefill_rows(ctx, r, cap) == cap, "lost whole-prompt admission before request");
        r.wide_pieces = false;
        require(sc::auto_prefill_rows(ctx, r, cap) == 16384U, "wide geometry restriction bypassed");
        pool.reset(room, room);
        Rank rank;
        for (auto& s : rank.streams) s = Dev<float>(storage.local * H * hc);
        LayerTemps t;
        const auto plan = t.allocate_layer_temps(rank.model, rank.options, storage, 1, true);
        check_lifetimes(t, rank.options.chunk_rows);
        // Keep the server estimate for all other buffers. Credit only
        // physical bytes eliminated by the narrower rows and the arena.
        std::uint64_t separate = 0;
        for (const auto& a : plan.allocations) separate += a.lifetime.bytes;
        const auto saved = credit + index_bytes + separate - (plan.total_bytes + 256U);
        const auto startup_bytes = sc::prefill_piece_bytes(cap, ctx) - saved + weights;
        require(startup_bytes > pool.live + 256U, "unexpected startup estimate");
        Dev<std::uint8_t> remaining(startup_bytes - pool.live - 256U);
        require(pool.live == startup_bytes, "startup fixture charge");
        // An earlier A8 pass may have held a 4K arena, even when the
        // new W4A4 window needs a wider prefix for just one chunk.
        if (after_a8) {
            rank.moe = rank.make_moe_scratch(rank.moe_weights(0U), 4096U);
            rank.moe->reserve_joint();
        }
        Admission a(rank);
        require(a.commit() && rank.w4a4_pair_mask == 0xFFFF0U &&
                std::max(pool.peak, pool.live + a.w4a4_window.staging) + 4U * kGiB <= room,
                "serve startup plus W4A4 exceeds budget");
        if (g == 12) require(rank.moe->chunk_rows() == 1024U, "oversize A8 workspace blocked minimum window");
        if (after_a8) continue;  // the existing arena may change the best cold image shape
        require((a.w4a4_window.stripe != 0U) == (g <= 15U) &&
                a.w4a4_window.keep_tail == (g == 14U || g == 15U), "full image preference or stripe transition");
        std::cout << g << " GiB startup=" << startup_bytes << " arena=" << t.arena.n << " rows=" << a.w4a4_window.rows
                  << " tables=" << a.w4a4_window.tables << " stripe=" << a.w4a4_window.stripe
                  << " tail=" << a.w4a4_window.keep_tail << " peak_with_staging="
                  << std::max(pool.peak, pool.live + a.w4a4_window.staging) << '\n';
    }
    pool.reset(12U * kGiB, 12U * kGiB);
    {
        Rank rank;
        LayerTemps t, original;
        t.allocate_layer_temps(rank.model, rank.options, storage, 4, true);
        check_lifetimes(t, rank.options.chunk_rows);
        require(t.q.n == 4U * C * QH && t.q.n > t.half_own.n, "early query banks were truncated");
        original.allocate_layer_temps(rank.model, rank.options, cache::row_storage(T, W, 9U, true, false), 1, false);
        require(!original.arena.p && original.iq.owned && original.q.owned && original.half_own.owned &&
                original.shared.n == T * H && original.half_own.n == storage.local * H, "incumbent row storage changed");
    }
    // All lengths, both rank parities, threshold and partial tails. The
    // largest padded exchange cannot run past either rank's workspace.
    Rank rank;
    for (unsigned w : {1U, 8U, 32U, 128U, 256U}) {
        rank.options.window_rows = w;
        for (unsigned threshold_rows : {0U, 9U, 23000U, 65536U}) {
            rank.split_min_rows = threshold_rows;
            const auto total = cap + 4U * w;
            const auto store = cache::row_storage(total, w, threshold_rows, true, true);
            require(cache::row_storage(total, w, threshold_rows, true, false).exchange == total &&
                    cache::row_storage(total, w, threshold_rows, false, true).exchange == total,
                    "shrunk an ordinary route");
            for (unsigned n = 1U; n <= cap; ++n) {
                const auto a = rank.w4a4_rank_rows(n, 0), b = rank.w4a4_rank_rows(n, 1);
                require(a <= store.local && b <= store.local && a >= b, "alternating window overflow");
                if (n < threshold_rows) require(a == n && b == n, "short run needs all rows");
                else require(a + b == n && a - b <= w && a + w <= store.exchange, "split or padding overflow");
            }
        }
    }
}

// Offset-sensitive fake stored experts. Mark one byte per expert so the
// actual address arithmetic, step layout, reuse order and slot ownership
// are checked on both rank ranges without materialising the weight bank.
void stripes(bool gate_only = false) {
    const auto fallback = gate_only ? cache::a8_layers("1-3,36-38,4-19:down").value() : extra;
    const auto stride = gate_only ? w4a4::kInter : w4a4::kHidden;
    const auto width = gate_only ? 113U : 75U;
    const auto parts = gate_only ? 2U : 3U;
    namespace csr = w4a4::csr;
    constexpr unsigned experts = 192, l = 4;
    constexpr auto gate_bytes = ds41::block_bytes(ds41::WeightFormat::iq2_xxs) *
        (w4a4::kHidden / ds41::super_block_elements) * w4a4::kInter;
    constexpr auto down_bytes = ds41::block_bytes(ds41::WeightFormat::q2_k) *
        (w4a4::kInter / ds41::super_block_elements) * w4a4::kHidden;
    for (unsigned first : {0U, experts}) {
        pool.reset(24U * kGiB, 24U * kGiB);
        Rank rank;
        rank.options.rank = first / experts;
        rank.expert_first = first;
        rank.expert_end = first + experts;
        for (auto& s : rank.streams) s = Dev<float>(16400U * 4U * w4a4::kHidden);
        *rank.streams[0].p = 123.0F;
        Dev<std::uint8_t> gate(experts * gate_bytes), up(experts * gate_bytes), down(experts * down_bytes);
        for (unsigned i = 0; i < experts; ++i) {
            for (auto* p : {gate.p + i * gate_bytes, up.p + i * gate_bytes, down.p + i * down_bytes}) {
                csr::hip::commit_page(p);
                *p = static_cast<std::uint8_t>(i + l);
            }
        }
        const auto initial = pool.live;
        pool.host = pool.device = pool.live + 5U * kGiB;
        Admission a(rank, fallback);
        require(a.commit({threshold, 16384U, 1U}) && a.w4a4_window.stripe == width && !a.w4a4_vote.codes,
                "tight pair must use the borrowed image and no resident codes");
        require(pool.peak + a.w4a4_window.staging <= initial + kGiB, "pressure image allocated extra storage");
        auto& routed = *rank.w4a4_routed;
        auto& spare = rank.streams[1];
        constexpr unsigned rows = w4a4::kExperts / w4a4::kTopK;
        std::array<unsigned, w4a4::kExperts> ids{};
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (l + i) % w4a4::kExperts;
        std::vector<std::int8_t> x(rows * w4a4::kHidden);
        std::vector<float> scale(x.size() / 32U);
        const auto pass = [&](unsigned layer, unsigned expected) {
            csr::hip::ranges.clear();
            csr::hip::traced_base = first;
            auto* slots = rank.moe->raw_slots();
            for (std::size_t s = 0; s < ids.size(); ++s) {
                auto* marker = slots + s * stride;
                csr::hip::commit_page(marker);
                *marker = -1.0F;
            }
            routed.run(layer, gate.p, up.p, down.p, ids.data(), rows, x.data(), scale.data(), 10.0F, *rank.moe,
                       nullptr, {spare.p, spare.n}, !gate_only);
            for (std::size_t s = 0; s < ids.size(); ++s) {
                const auto mine = ids[s] >= first && ids[s] < first + experts;
                require(slots[s * stride] == (mine ? static_cast<float>(l + ids[s] - first) : -1.0F),
                        "expert stripe changed a raw slot or touched the peer's half");
            }
            auto& ranges = csr::hip::ranges;
            require(ranges.size() == expected && *rank.streams[0].p == 123.0F, "wrong pass count or live residual clobbered");
            std::sort(ranges.begin(), ranges.end());
            auto cursor = first;
            for (auto [begin, end] : ranges) {
                require(begin == cursor && end > begin, "raw slot range duplicated or missed");
                cursor = end;
            }
            require(cursor == first + experts, "tail of the expert bank not covered");
            csr::hip::traced_base.reset();
        };
        routed.begin_prompt();
        w4a4::csr::hip::searches = 0;
        pass(l, parts);
        pass(l, parts);
        require(csr::hip::searches == parts && routed.settle(nullptr).encodes == 2U * parts - 1U,
                "next piece must reuse the final image and all step slices");
        // A plan error in an early piece must survive all subsequent encodes.
        routed.begin_prompt();
        csr::hip::fail_next = true;
        pass(l, parts);
        pass(l, parts);
        bool failed = false;
        try { (void)routed.settle(nullptr); } catch (const std::runtime_error&) { failed = true; }
        require(failed, "later stripe cleared an earlier failure");
        // Each expert is encoded once per layer across the residual
        // and the dedicated tail (75+117 full or 113+79 gate/up only).
        pool.host = pool.device = pool.live + (gate_only ? 6U : 7U) * kGiB;
        Admission two(rank, fallback);
        require(two.commit() && two.w4a4_window.stripe == width && two.w4a4_window.keep_tail &&
                pool.peak + two.w4a4_window.staging + 4U * kGiB <= pool.host, "missing or over-budget tail image");
        routed.begin_prompt();
        w4a4::csr::hip::searches = 0;
        for (unsigned piece = 0; piece < 8; ++piece) pass(l, 2);
        require(routed.settle(nullptr).encodes == 2 && csr::hip::searches == 2,
                "two-part layer rebuilt codes between pieces or reused incompatible steps");
        pool.host = pool.device = pool.live + 12U * kGiB;
        Admission wide(rank, fallback);
        require(wide.commit() && !wide.w4a4_window.stripe, "failed to restore a full layer after pressure");
        routed.begin_prompt();
        w4a4::csr::hip::searches = 0;
        pass(l, 1);
        require(routed.settle(nullptr).encodes == 1 && csr::hip::searches == 1,
                "full image reused steps laid out by stripe");
    }
}

void projections() {
    // The same whole-layer bits with a different down mask change the
    // resident image and table sizes and invalidate every prior key.
    const auto gate = cache::a8_layers("1-3,36-38,4-19:down").value();
    const auto mixed = cache::a8_layers("1-3,36-38,4:down,6-8:down").value();
    constexpr auto small_step = 136U * kMiB, full_step = 204U * kMiB;
    constexpr auto small_code = 2162U * kMiB, full_code = 3242U * kMiB;
    for (const auto fallback : {gate, mixed}) {
        for (unsigned g = 12; g <= 20; ++g) {
            pool.reset(g * kGiB, g * kGiB, 2U * kMiB);
            Rank rank;
            Admission a(rank, fallback);
            require(a.commit() && a.w4a4_window.tables == 16U, "projection pressure decline");
            const auto gates = fallback == gate ? 16U : 4U;
            const auto& window = a.w4a4_window;
            require(window.new_steps == gates * small_step + (16U - gates) * full_step, "projection table charge");
            std::uint64_t codes = 0;
            unsigned count = 0;
            for (auto r : a.mask) {
                if (!r) continue;
                const auto bytes = r == cache::kRouteFull ? full_code : small_code;
                if (bytes > window.cache_budget - codes) break;
                codes += bytes;
                ++count;
            }
            require(a.w4a4_vote.codes == count && pool.live + window.staging ==
                    (g - 4U) * kGiB - window.cache_budget + codes, "resident code size differs from projection vote");
            run(rank, a.mask, 16, 0);
            run(rank, a.mask, 0, count);
            Admission full(rank);
            require(full.commit() && !rank.w4a4_pair_down, "failed to restore the full route");
            run(rank, full.mask, 16, 0);
        }
    }
    for (unsigned shortfall : {0U, 1U}) {
        const auto room = 4U * kGiB + kGateMinimum - shortfall;
        pool.reset(room, room, 2U * kMiB);
        Rank rank;
        Admission a(rank, gate);
        require(a.commit() == !shortfall, "gate/up-only minimum");
        if (!shortfall) require(pool.live + a.w4a4_window.staging + 4U * kGiB == room, "gate/up-only footprint");
    }
    // A gate-only first layer cannot dictate the width of a shared table
    // that will later serve a full layer. Exercise both kinds of shared tail.
    for (const auto room : {4U * kGiB + kFullMinimum, 9U * kGiB}) {
        pool.reset(room, room);
        Rank rank;
        Admission a(rank, cache::a8_layers("1-3,36-38,4:down,6-19:down").value());
        require(a.commit() && a.w4a4_window.tables < 16U, "mixed shared tail was not exercised");
        run(rank, a.mask, 16, 0);
        run(rank, a.mask, 17U - a.w4a4_window.tables, 0);
    }
    pool.reset(16U * kGiB, 16U * kGiB);
    {
        Rank rank;
        Admission a(rank, mixed);
        require(!a.commit(a.w4a4_vote, 0U) && !pool.live && !a.exchange.votes, "different projections admitted");
    }
    stripes(true);
}

// Step tables built at load are the run's first-use tables: each selected
// layer gets its private physical table and no prompt searches it again. A
// decline outside memory keeps the tables and their layout; a memory decline
// frees them.
void load() {
    for (auto policy : {extra, cache::a8_layers("1-3,36-38,4:down,6-8:down").value()}) {
        pool.reset(32U * kGiB, 32U * kGiB, 2U * kMiB);
        Rank rank;
        rank.cache_limit = 0;
        const auto mask = rank.layers(policy);
        cache::Window window;
        require(rank.check_w4a4(mask, prompt, window).empty() && window.tables == rank.w4a4_routed->steps().selected &&
                !window.stripe && !window.keep_tail, "load plan without every private table");
        const auto selected = rank.w4a4_routed->steps().selected;
        const auto tensor = [&](std::uint32_t l, const char*) -> const std::uint8_t* {
            rank.labels[l] = static_cast<std::uint8_t>(l);
            return &rank.labels[l];
        };
        bool refused = false;
        w4a4::csr::hip::searches = 0;
        try {
            rank.w4a4_routed->prebuild(mask, tensor, [](std::uint64_t) { return false; }, nullptr);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        require(refused && w4a4::csr::hip::searches == 0U, "load built a table the budget refused");
        rank.release_w4a4();
        require(rank.check_w4a4(mask, prompt, window).empty(), "load plan after refusal");
        w4a4::csr::hip::searches = 0;
        rank.w4a4_routed->prebuild(mask, tensor, [](std::uint64_t) { return true; }, nullptr);
        require(w4a4::csr::hip::searches == selected && rank.w4a4_routed->steps().held == selected, "load searched the wrong tables");
        Admission first(rank, policy);
        require(first.commit() && first.w4a4_window.tables == selected, "admission after load");
        run(rank, first.mask, 0, 0);
        rank.release_w4a4(true);
        require(rank.w4a4_routed->steps().held == selected, "a decline outside memory dropped the step tables");
        Admission again(rank, policy);
        require(again.commit(), "admission after a kept-table decline");
        run(rank, again.mask, 0, 0);
        rank.release_w4a4(false);
        require(rank.w4a4_routed->steps().held == 0U, "a memory decline kept the step tables");
        Admission cold(rank, policy);
        require(cold.commit(), "cold admission after a memory decline");
        run(rank, cold.mask, selected, 0);
    }
}

// Exercise expert-TP W4A4 (384 experts x 1152 intermediate rows, dup 420 B down row stride).
// Verifies Routed receives inter_=1152 and down_row_bytes_=420 (NOT truncated 336 B), and both
// full and gate/up-only passes address raw slots and expert strides accurately.
void expert_tp_test() {
    namespace csr = w4a4::csr;
    constexpr unsigned experts = 384U, tp_inter = 1152U, l = 4U;
    constexpr auto gate_row = ds41::block_bytes(ds41::WeightFormat::iq2_xxs) *
                              (w4a4::kHidden / ds41::super_block_elements);
    constexpr auto down_row = ds41::expert_tp::down_row_bytes;
    static_assert(down_row == 420U, "expert-TP dup down row stride must be 420 B (5 Q2_K blocks)");
    constexpr auto gate_bytes = gate_row * tp_inter;
    constexpr auto down_bytes = down_row * w4a4::kHidden;
    for (bool gate_only : {false, true}) {
        const auto fallback = gate_only ? cache::a8_layers("1-3,36-38,4-19:down").value() : extra;
        const auto stride = gate_only ? tp_inter : w4a4::kHidden;
        pool.reset(24U * kGiB, 24U * kGiB, 2U * kMiB);
        Rank rank;
        rank.options.expert_tp = true;
        rank.expert_tp = true;
        rank.expert_first = 0U;
        rank.expert_end = experts;
        rank.plan.expert_split = experts;
        rank.cache_limit = 0U;
        csr::hip::expected_down_row_bytes = down_row;
        csr::hip::expected_inter = tp_inter;
        Admission a(rank, fallback);
        require(a.commit() && rank.w4a4_routed, "expert-TP W4A4 admission failed");
        auto& routed = *rank.w4a4_routed;
        require(routed.inter() == tp_inter && routed.down_row_bytes() == down_row,
                "expert-TP Routed did not store inter=1152 and down_row_bytes=420");
        // Verify rank's image size matches EP's 192 x 2304.
        require(routed.steps().bytes == cache::allocation_charge(cache::step_table_bytes(192U, w4a4::kHidden, w4a4::kInter) + 256U),
                "expert-TP step table bytes differ from EP");
        Dev<std::uint8_t> gate(experts * gate_bytes), up(experts * gate_bytes), down(experts * down_bytes);
        for (unsigned i = 0; i < experts; ++i) {
            for (auto* p : {gate.p + i * gate_bytes, up.p + i * gate_bytes, down.p + i * down_bytes}) {
                csr::hip::commit_page(p);
                *p = static_cast<std::uint8_t>((i + l) & 0xFFU);
            }
        }
        constexpr unsigned rows = 64U;
        std::array<unsigned, w4a4::kExperts> ids{};
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (l + i) % w4a4::kExperts;
        std::vector<std::int8_t> x(rows * w4a4::kHidden);
        std::vector<float> scale(x.size() / 32U);
        auto* slots = rank.moe->raw_slots();
        for (std::size_t s = 0; s < ids.size(); ++s) {
            auto* marker = slots + s * stride;
            csr::hip::commit_page(marker);
            *marker = -1.0F;
        }
        csr::hip::ranges.clear();
        csr::hip::traced_base = 0U;
        csr::hip::searches = 0U;
        routed.begin_prompt();
        routed.run(l, gate.p, up.p, down.p, ids.data(), rows, x.data(), scale.data(), 10.0F, *rank.moe,
                   nullptr, {}, !gate_only);
        const auto t = routed.settle(nullptr);
        require(csr::hip::searches == 1U && t.encodes == 1U, "expert-TP did not search and encode once");
        for (std::size_t s = 0; s < ids.size(); ++s)
            require(slots[s * stride] == static_cast<float>(l + ids[s]), "expert-TP raw slot mismatch");
        // Verify all 384 experts covered.
        std::sort(csr::hip::ranges.begin(), csr::hip::ranges.end());
        require(csr::hip::ranges.size() == 1U && csr::hip::ranges[0] == std::pair<unsigned, unsigned>{0U, experts},
                "expert-TP did not cover [0, 384)");
        csr::hip::traced_base.reset();
        csr::hip::expected_down_row_bytes.reset();
        csr::hip::expected_inter.reset();
    }
    // Verify negative control: wrong inter (e.g. 1280) is rejected by Routed constructor.
    bool rejected = false;
    try { w4a4::Routed bad(0U, 384U, 40U, 1280U); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Routed accepted unsupported inter width");

    // Tight-memory boundary test catching P1-1: TP arena uses down_width=1280 (adds 135 MiB @ 16384 rows).
    {
        std::uint64_t exact_need = 0U;
        {
            pool.reset(24U * kGiB, 24U * kGiB, 2U * kMiB);
            Rank rank;
            rank.options.expert_tp = true;
            rank.expert_tp = true;
            rank.expert_first = 0U;
            rank.expert_end = experts;
            rank.plan.expert_split = experts;
            rank.cache_limit = 0U;
            const auto mask = rank.layers(extra);
            const auto tp_padded_charge = cache::MoeStorage{}.pending(16384U, w4a4::pass_bytes(16384U, tp_inter),
                                                                       experts, 6U, w4a4::kHidden, tp_inter, true, 1280U);
            const auto tp_unpadded_charge = cache::MoeStorage{}.pending(16384U, w4a4::pass_bytes(16384U, tp_inter),
                                                                         experts, 6U, w4a4::kHidden, tp_inter, true, 0U);
            require(tp_padded_charge > tp_unpadded_charge, "padded TP charge must exceed unpadded");
            require(rank.pending_moe_bytes(16384U) == tp_padded_charge,
                    "Rank::pending_moe_bytes did not charge down_width=1280");
            cache::Window w;
            require(rank.check_w4a4(mask, prompt, w).empty() && w.rows == 16384U, "probe TP window failed");
            exact_need = rank.w4a4_routed->missing_bytes() + rank.pending_shared_bytes() +
                         w.staging + tp_padded_charge + 16U * rank.w4a4_routed->steps().bytes;
            pool.host = pool.device = 4U * kGiB + exact_need;
            Admission fits(rank, extra);
            require(fits.commit() && rank.moe->chunk_rows() == 16384U &&
                    pool.peak + fits.w4a4_window.staging + 4U * kGiB <= pool.host,
                    "tight TP admission consumed UMA floor or missed padded arena");
        }
        // One byte short of the padded charge must NOT grant 16384 rows with 16 tables.
        {
            pool.reset(4U * kGiB + exact_need - 1U, 4U * kGiB + exact_need - 1U, 2U * kMiB);
            Rank tight_rank;
            tight_rank.options.expert_tp = true;
            tight_rank.expert_tp = true;
            tight_rank.expert_first = 0U;
            tight_rank.expert_end = experts;
            tight_rank.plan.expert_split = experts;
            tight_rank.cache_limit = 0U;
            Admission tight(tight_rank, extra);
            require(tight.w4a4_window.rows < 16384U || tight.w4a4_window.tables < 16U,
                    "one byte short of padded TP arena still admitted full 16384-row window");
        }
    }

    // Rank 1 striping coverage under expert TP (both ranks own [0, 384) at 1152 inter).
    {
        pool.reset(24U * kGiB, 24U * kGiB);
        Rank rank;
        rank.options.rank = 1U;
        rank.options.expert_tp = true;
        rank.expert_tp = true;
        rank.expert_first = 0U;
        rank.expert_end = experts;
        rank.plan.expert_split = experts;
        for (auto& s : rank.streams) s = Dev<float>(16400U * 4U * w4a4::kHidden);
        *rank.streams[0].p = 456.0F;
        Dev<std::uint8_t> gate(experts * gate_bytes), up(experts * gate_bytes), down(experts * down_bytes);
        for (unsigned i = 0; i < experts; ++i) {
            for (auto* p : {gate.p + i * gate_bytes, up.p + i * gate_bytes, down.p + i * down_bytes}) {
                csr::hip::commit_page(p);
                *p = static_cast<std::uint8_t>((i + l) & 0xFFU);
            }
        }
        csr::hip::expected_down_row_bytes = down_row;
        csr::hip::expected_inter = tp_inter;
        pool.host = pool.device = pool.live + 5U * kGiB;
        Admission a(rank, extra);
        require(a.commit({threshold, 16384U, 1U}) && a.w4a4_window.stripe > 0U && a.w4a4_window.stripe < experts,
                "tight TP rank 1 must use expert striping");
        auto& routed = *rank.w4a4_routed;
        auto& spare = rank.streams[1];
        constexpr unsigned rows = 64U;
        std::array<unsigned, w4a4::kExperts> ids{};
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (l + i) % w4a4::kExperts;
        std::vector<std::int8_t> x(rows * w4a4::kHidden);
        std::vector<float> scale(x.size() / 32U);
        auto* slots = rank.moe->raw_slots();
        for (std::size_t s = 0; s < ids.size(); ++s) {
            auto* marker = slots + s * w4a4::kHidden;
            csr::hip::commit_page(marker);
            *marker = -1.0F;
        }
        csr::hip::ranges.clear();
        csr::hip::traced_base = 0U;
        csr::hip::searches = 0U;
        routed.begin_prompt();
        routed.run(l, gate.p, up.p, down.p, ids.data(), rows, x.data(), scale.data(), 10.0F, *rank.moe,
                   nullptr, {spare.p, spare.n}, true);
        (void)routed.settle(nullptr);
        require(*rank.streams[0].p == 456.0F, "TP striping clobbered live residual");
        std::sort(csr::hip::ranges.begin(), csr::hip::ranges.end());
        unsigned cursor = 0U;
        for (auto [begin, end] : csr::hip::ranges) {
            require(begin == cursor && end > begin, "TP striped range gap or overlap");
            cursor = end;
        }
        require(cursor == experts, "TP striping missed tail of 384 experts");
        csr::hip::traced_base.reset();
        csr::hip::expected_down_row_bytes.reset();
        csr::hip::expected_inter.reset();
    }

    // EP vs TP D1 vote mismatch: non-zero fingerprint + w4a4_vote_word must differ so EP and TP cannot pair.
    {
        constexpr std::uint64_t kD1W4a4Vote = 0x5734413444315734ULL;
        constexpr std::uint64_t kD1W4a4TpVote = 0x5450313135325450ULL;
        constexpr std::uint64_t kBaseFingerprint = 0x9E3779B97F4A7C15ULL;
        const std::uint64_t ep_word = kBaseFingerprint ^ kD1W4a4Vote;
        const std::uint64_t tp_word = kBaseFingerprint ^ kD1W4a4Vote ^ (kD1W4a4TpVote ^ std::uint64_t{tp_inter});
        const std::uint64_t tp_wrong_width = kBaseFingerprint ^ kD1W4a4Vote ^ (kD1W4a4TpVote ^ std::uint64_t{2304U});
        require(ep_word != 0U && tp_word != 0U && ep_word != tp_word && tp_word != tp_wrong_width,
                "EP and TP D1 vote words must be non-zero and distinct");
    }
}

int main(int argc, char** argv) {
    try {
        const std::string_view test = argc == 2 ? argv[1] : "";
        if (test == "fit") fit();
        else if (test == "pressure") pressure();
        else if (test == "reuse") reuse();
        else if (test == "startup") startup();
        else if (test == "stripes") stripes();
        else if (test == "projections") projections();
        else if (test == "incumbent") policy(0U);
        else if (test == "load") load();
        else if (test == "expert-tp") expert_tp_test();
        else throw std::invalid_argument("expected fit, pressure, reuse, startup, stripes, projections, incumbent, load or expert-tp");
        pool.reset(0, 0);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
