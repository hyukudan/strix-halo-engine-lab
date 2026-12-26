// Included by the HIP and CUDA sampling translation units.
#include "strix/token_sampling_timing.hpp"
#include "strix/spec/device_accept.hpp"
#include "strix/serve/resident_tail.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace strix {
namespace {

// Rows are split into kBlocks workgroups of kThreads threads; thread t of block b owns the contiguous index
// range [(b * kThreads + t) * per, +per), so every scan below runs in token id order.
constexpr unsigned kThreads = 256, kBlocks = 32, kMaxRows = 16, kCand = device_top_p_candidates, kSmallThreads = 1024;
// Top-k up to kTopkOnePass: each workgroup keeps its own top-k, one workgroup merges the kBlocks lists.
constexpr unsigned kTopkOnePass = kCand / kBlocks;
constexpr std::uint32_t kNone = 0xffffffffU;
enum : std::uint32_t {
    flag_nonfinite = 1U, flag_host = 2U, flag_drafted = 4U, flag_accepted = 8U, flag_residual = 16U,
    flag_top_p = 32U, flag_need_residual = 64U, flag_done = 128U, flag_small = 256U, flag_bad_draft = 512U,
};

// Index i of a row is its i-th entry in token id order: entry order[i] of the logits, token ids[i]. Target rows
// (the full vocabulary) have neither map; draft rows (the draft head's entries) have both.
struct RowArgs {
    const float* logits = nullptr;
    const std::uint32_t* order = nullptr;
    const std::uint32_t* ids = nullptr;
    const std::uint32_t* q_tokens = nullptr; // draft distribution: token ids ascending, zero entries allowed
    const double* q_probs = nullptr;
    double* q_out = nullptr;                 // draft rows: the distribution per index, 0 outside it
    std::uint32_t* token_out = nullptr;      // draft rows: device copy of the sampled token
    std::uint32_t draft = kNone, q_count = 0;
    bool point_draft = false, defer_bonus = false;
    double u_plain = 0.0, u_accept = 0.0, u_residual = 0.0;
};
struct Rows {
    RowArgs row[kMaxRows];
    __device__ const RowArgs& operator[](unsigned at) const { return row[at]; }
};
struct ResidentRows {
    const RowArgs* rows;
    __device__ const RowArgs& operator[](unsigned at) const { return rows[at]; }
};
struct Policy {
    std::uint32_t vocab = 0, top_k = 0, top_p_active = 0, rows = 0;
    double temperature = 1.0, cutoff = -40.0, top_p = 1.0;
};
// Radix selection of the m-th largest order key: after four 8-bit rounds `key` is the m-th key and `need` the
// number of elements equal to it that belong to the m largest (lowest token ids first).
struct Select { std::uint32_t active, prefix, mask, remaining; };
// Mass quantile in (key desc, token id asc) order over large rows: the first entry whose cumulative value reaches
// (kind 0, top-p boundary) or exceeds (kinds 1 and 2, inverse CDF) a target. Values are summed in 80-bit fixed
// point (units of 2^-80, two 64-bit accumulators), so every sum is exact and independent of the summation order.
struct Quant {
    u128 target, above, total, cum;
    double scale;           // kind 0: top_p; kinds 1 and 2: the uniform
    std::uint32_t active, kind, prefix, mask, index, zero, pad0, pad1;
};
struct RowState {
    float max;
    std::uint32_t flags, cut_count, kept_count, last_kept, last_residual, prefix_key, prefix_index;
    double total, mass;     // large rows: kept weight total; top-p prefix mass
    Select topk;
    Quant quant;
};
struct Candidate { std::uint32_t key, id; double w; };
struct Scratch {
    float* block_max;
    std::uint32_t *block_count, *block_eq, *hist;
    double *weights, *block_sum, *block_residual, *rvals;
    u64 *qhist, *qtie;
    Candidate* candidates;
    RowState* state;
};
struct Result { std::uint32_t token, flags; };

__device__ __forceinline__ void enter_sample_tail(bool early) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (early) cuda_core::resident_tail::enter();
#else
    (void)early;
#endif
}

constexpr unsigned flag_deferred = 1U << 30;
struct SampleWindow {
    unsigned offset = 0, rows = 0, stops = 0;
    bool coupled = false;
    double bonus_draw = 0;
    std::uint32_t drafts[kMaxRows - 1U]{};
    std::uint32_t stop[spec::sampled_window_max_stops]{};
};
struct SampleWindows { SampleWindow windows[kMaxRows]; };

struct CompactBonusFallback {
    const Candidate* entries;
    unsigned count;

    STRIX_SPEC_ACCEPT_HD constexpr std::uint32_t operator()(unsigned, double draw) const {
        double cumulative = 0;
        for (unsigned j = 0; j < count; ++j) {
            cumulative += entries[j].w;
            if (draw < cumulative) return entries[j].id;
        }
        return entries[count - 1U].id;
    }
};

__global__ void finish_sample_windows_kernel(SampleWindows batch, const Result* results,
                                             const Candidate* compact, spec::SampledWindowResult* output) {
    // Launched with dim3(pe.groups), dim3(1): single thread per block, so LDS avoids 288 B private scratch.
    alignas(spec::BonusSummary<8>) __shared__ unsigned char summary_storage[sizeof(spec::BonusSummary<8>)];
    auto& summary = *reinterpret_cast<spec::BonusSummary<8>*>(summary_storage);
    const auto& window = batch.windows[blockIdx.x];
    spec::SampledWindowResult selected{};
    for (unsigned row = 0; row < window.rows; ++row) {
        auto result = results[window.offset + row];
        // Only a reached compact bonus needs a CDF lookup. Its original normalized
        // row remains live in this enqueue's scratch until this kernel completes.
        if (result.flags == flag_deferred) {
            const auto* entries = compact + (window.offset + row) * kCand;
            const auto count = result.token;
            summary = {};
            for (unsigned j = 0; j < count; ++j) summary.observe(entries[j].id, entries[j].w);
            result.token = spec::deferred_bonus(&summary, 0, {true, true}, window.bonus_draw,
                                                CompactBonusFallback{entries, count});
            result.flags = flag_done;
        }
        if ((result.flags & (flag_nonfinite | flag_host | flag_bad_draft | flag_done)) != flag_done) break;
        bool stop = false;
        for (unsigned i = 0; i < window.stops; ++i) stop |= window.stop[i] == result.token;
        const bool has_draft = row + 1U < window.rows;
        const bool accepted = has_draft && (window.coupled ? window.drafts[row] == result.token
                                                          : (result.flags & flag_accepted) != 0U);
        if (accepted && !stop) continue;
        selected.keep = row + 1U;
        selected.last = {result.token, !window.coupled && has_draft,
                         !window.coupled && accepted, (result.flags & flag_residual) != 0U};
        break;
    }
    output[blockIdx.x] = selected;
}

__global__ void resident_sample_rows_kernel(ResidentSampleRows args, RowArgs* rows, std::uint32_t* valid,
    std::uint32_t vocabulary, SampledAcceptance acceptance, RowState* reset_state, Result* reset_results) {
    enter_sample_tail(reset_state != nullptr);
    // Each lane owns its clear. Only lane zero initializes and fills RowArgs.
    if (reset_state && threadIdx.x < args.width) {
        reset_state[threadIdx.x] = {};
        reset_results[threadIdx.x] = {};
    }
    if (threadIdx.x != 0U) return;
    const auto& input = *args.input;
    const auto& metadata = *args.metadata;
    *valid = 0U;
    for (std::uint32_t i = 0; i < args.width; ++i) {
        // Padding aliases a valid logits extent and carries no proposal.
        rows[i] = RowArgs{.logits = args.logits};
    }
    if (!exec::same_resident_pass(input.lease, metadata.lease) || metadata.step.h.rows != args.width) return;
    std::uint32_t count = 0U;
    while (count < args.width && exec::step_row_valid(metadata.step, count)) ++count;
    if (count == 0U || count > exec::resident_draft_verify_room(input)) return;
    const auto* batch = args.proposals;
    if (count > 1U && (!batch || !exec::same_resident_pass(input.lease, batch->lease) || batch->count != count - 1U))
        return;
    for (std::uint32_t i = 0; i < count; ++i) {
        auto& row = rows[i];
        const bool has_draft = i + 1U < count;
        const bool reject = has_draft && acceptance == SampledAcceptance::rejection;
        const auto position = std::uint64_t{input.frontier} + 1U + i;
        const auto draws = resident_token_uniforms(input.rng_key, position, reject);
        row.logits = args.logits + args.stride * i;
        row.u_plain = draws.plain;
        row.u_accept = draws.accept;
        row.u_residual = draws.residual;
        if (has_draft) {
            const auto& draft = batch->rows[i];
            if (!valid_resident_token_draft(draft, position, vocabulary) ||
                draft.token != metadata.step.row[i + 1U].token) return;
            if (reject) {
                row.draft = draft.token;
                row.q_tokens = draft.distribution.tokens;
                row.q_probs = draft.distribution.probabilities;
                row.q_count = draft.distribution.count;
            }
        }
    }
    *valid = count;
}

struct ResidentSamplePicks {
    const session::ResidentVerifyMetadata* metadata;
    const Result* results;
    const RowState* state;
    std::uint32_t count;
    SampledAcceptance acceptance;

    __host__ __device__ session::ResidentVerifyPick operator()(std::uint32_t i) const noexcept {
        if (i >= count || (state && (state[i].flags & flag_nonfinite) != 0U)) return {};
        const auto result = results[i];
        if ((result.flags & (flag_nonfinite | flag_host | flag_bad_draft)) != 0U ||
            (result.flags & flag_done) == 0U) return {};
        const bool has_draft = i + 1U < count;
        const bool accepted = has_draft && (acceptance == SampledAcceptance::coupled ?
            result.token == metadata->step.row[i + 1U].token : (result.flags & flag_accepted) != 0U);
        return {result.token, accepted, false};
    }
};

#if defined(__CUDACC__) && !defined(__HIPCC__)
__device__ bool resident_target_failed(const unsigned* flags, std::size_t count) {
    for (std::size_t i = 0U; i < count; ++i)
        if (flags[i] != 0U) return true;
    return false;
}
#endif

__global__ void finish_resident_sample_kernel(ResidentSampleRows args, const Result* results,
    const std::uint32_t* valid, SampledAcceptance acceptance, const RowState* state) {
    enter_sample_tail(state != nullptr);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (resident_target_failed(args.target_flags, args.target_flag_count)) {
        *args.output = {};
        return;
    }
#endif
    session::decide_resident_verify_into(*args.input, *args.metadata, *args.output,
        ResidentSamplePicks{args.metadata, results, state, *valid, acceptance});
}

__device__ __forceinline__ std::uint32_t order_key(float x) {
    const auto u = __float_as_uint(x);
    return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}
__device__ __forceinline__ float logit_at(const RowArgs& a, std::uint32_t i) { return a.logits[a.order ? a.order[i] : i]; }
__device__ __forceinline__ std::uint32_t token_at(const RowArgs& a, std::uint32_t i) { return a.ids ? a.ids[i] : i; }
__device__ __forceinline__ std::uint32_t per_thread(std::uint32_t vocab) {
    return (vocab + kBlocks * kThreads - 1U) / (kBlocks * kThreads);
}
__device__ __forceinline__ void thread_range(std::uint32_t vocab, unsigned block, unsigned thread, std::uint32_t& begin,
    std::uint32_t& end) {
    const auto per = per_thread(vocab);
    const auto first = (block * kThreads + thread) * per;
    begin = first < vocab ? first : vocab;
    end = begin + per < vocab ? begin + per : vocab;
}
// sampling-v1 step 1a/2: z = (logit - max logit) / temperature in double.
__device__ __forceinline__ double z_of(float logit, float max, double temperature) {
    return (static_cast<double>(logit) - static_cast<double>(max)) / temperature;
}
// Fixed point: x >= 0 (below 2^23) as hi * 2^-40 + lo * 2^-80, truncated below 2^-80.
__device__ __forceinline__ void fp_split(double x, u64& hi, u64& lo) {
    const double s = x * 0x1p40;
    const double h = floor(s);
    hi = static_cast<u64>(h);
    lo = static_cast<u64>(floor((s - h) * 0x1p40));
}
__device__ __forceinline__ u128 fp_join(u64 hi, u64 lo) { return (static_cast<u128>(hi) << 40U) + lo; }
__device__ __forceinline__ u128 fp_of(double x) { u64 hi, lo; fp_split(x, hi, lo); return fp_join(hi, lo); }
__device__ __forceinline__ double fp_double(u128 v) {
    return static_cast<double>(static_cast<u64>(v >> 64U)) * 0x1p-16 + static_cast<double>(static_cast<u64>(v)) * 0x1p-80;
}
// Deterministic block reductions: a fixed LDS tree.
template <typename T, typename Op> __device__ T block_reduce(T value, T* lds, Op op) {
    lds[threadIdx.x] = value;
    __syncthreads();
    for (unsigned s = kThreads / 2U; s > 0U; s >>= 1U) {
        if (threadIdx.x < s) lds[threadIdx.x] = op(lds[threadIdx.x], lds[threadIdx.x + s]);
        __syncthreads();
    }
    const T out = lds[0];
    __syncthreads();
    return out;
}
// Sum of per-thread values in thread order (thread 0 adds them sequentially): the order the searches use.
__device__ double block_sequential_sum(double value, double* lds) {
    lds[threadIdx.x] = value;
    __syncthreads();
    if (threadIdx.x == 0U) { double sum = 0.0; for (unsigned t = 0; t < kThreads; ++t) sum += lds[t]; lds[0] = sum; }
    __syncthreads();
    const double out = lds[0];
    __syncthreads();
    return out;
}
// Exclusive prefix of per-thread counts in thread order (thread 0 sums sequentially).
__device__ std::uint32_t block_exclusive(std::uint32_t value, std::uint32_t* lds) {
    lds[threadIdx.x] = value;
    __syncthreads();
    if (threadIdx.x == 0U) {
        std::uint32_t sum = 0;
        for (unsigned t = 0; t < kThreads; ++t) { const auto v = lds[t]; lds[t] = sum; sum += v; }
    }
    __syncthreads();
    const auto out = lds[threadIdx.x];
    __syncthreads();
    return out;
}

template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_max_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    if constexpr (std::is_same_v<RowSet, ResidentRows>) enter_sample_tail(true);
    const RowArgs& a = rows[row];
    float m = -INFINITY;
    bool bad = false;
    for (auto i = begin; i < end; ++i) { const float v = logit_at(a, i); bad = bad || !isfinite(v); m = fmaxf(m, v); }
    __shared__ float lds[kThreads];
    const float block = block_reduce(m, lds, [](float x, float y) { return fmaxf(x, y); });
    if (bad) atomicOr(&s.state[row].flags, flag_nonfinite);
    if (threadIdx.x == 0U) s.block_max[row * kBlocks + blockIdx.x] = block;
}
__device__ float row_max(const Scratch& s, unsigned row) {
    float m = -INFINITY;
    for (unsigned b = 0; b < kBlocks; ++b) m = fmaxf(m, s.block_max[row * kBlocks + b]);
    return m;
}
// Elements passing the cutoff, per block.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_count_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const RowArgs& a = rows[row];
    const float max = row_max(s, row);
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    std::uint32_t n = 0;
    for (auto i = begin; i < end; ++i) n += z_of(logit_at(a, i), max, policy.temperature) >= policy.cutoff ? 1U : 0U;
    __shared__ std::uint32_t lds[kThreads];
    const auto total = block_reduce(n, lds, [](std::uint32_t x, std::uint32_t y) { return x + y; });
    if (threadIdx.x == 0U) s.block_count[row * kBlocks + blockIdx.x] = total;
    if (blockIdx.x == 0U && threadIdx.x == 0U) s.state[row].max = max;
}
// After the counts: top-k selection state, and whether the kept set is small enough for one workgroup.
__global__ void sample_after_count_kernel(Policy policy, Scratch s) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    std::uint32_t cut = 0;
    for (unsigned b = 0; b < kBlocks; ++b) cut += s.block_count[row * kBlocks + b];
    st.cut_count = cut;
    const bool topk = policy.top_k && cut > policy.top_k;
    st.topk = {topk ? 1U : 0U, 0U, 0U, policy.top_k};
    if ((topk ? policy.top_k : cut) <= kCand) st.flags |= flag_small;
}
// One radix round of the top-k selection over every finite element.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_hist_kernel(RowSet rows, Policy policy, Scratch s, unsigned shift) {
    const auto row = blockIdx.y;
    const auto sel = s.state[row].topk;
    if (!sel.active) return;
    __shared__ std::uint32_t hist[256];
    hist[threadIdx.x] = 0U;
    __syncthreads();
    const RowArgs& a = rows[row];
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    for (auto i = begin; i < end; ++i) {
        const auto key = order_key(logit_at(a, i));
        if ((key & sel.mask) == sel.prefix) atomicAdd(&hist[(key >> shift) & 255U], 1U);
    }
    __syncthreads();
    s.hist[(static_cast<std::uint64_t>(row) * kBlocks + blockIdx.x) * 256U + threadIdx.x] = hist[threadIdx.x];
}
__global__ __launch_bounds__(kThreads) void sample_pick_kernel(Scratch s, unsigned shift) {
    const auto row = blockIdx.x;
    auto& sel = s.state[row].topk;
    if (!sel.active) return;
    __shared__ std::uint32_t counts[256];
    std::uint32_t c = 0;
    for (unsigned b = 0; b < kBlocks; ++b) c += s.hist[(static_cast<std::uint64_t>(row) * kBlocks + b) * 256U + threadIdx.x];
    counts[threadIdx.x] = c;
    __syncthreads();
    if (threadIdx.x == 0U) {
        std::uint32_t above = 0;
        for (int bin = 255; bin >= 0; --bin) {
            if (above + counts[bin] >= sel.remaining) {
                sel.remaining -= above;
                sel.prefix |= static_cast<std::uint32_t>(bin) << shift;
                sel.mask |= 255U << shift;
                break;
            }
            above += counts[bin];
        }
    }
}
// Elements equal to the selected key, per block.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_equal_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto sel = s.state[row].topk;
    if (!sel.active) return;
    const RowArgs& a = rows[row];
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    std::uint32_t n = 0;
    for (auto i = begin; i < end; ++i) n += order_key(logit_at(a, i)) == sel.prefix ? 1U : 0U;
    __shared__ std::uint32_t lds[kThreads];
    const auto total = block_reduce(n, lds, [](std::uint32_t x, std::uint32_t y) { return x + y; });
    if (threadIdx.x == 0U) s.block_eq[row * kBlocks + blockIdx.x] = total;
}
// Rank (among elements equal to the selected key, token id order) of the first element of this thread's range.
__device__ std::uint32_t equal_rank_base(const Scratch& s, const Select& sel, const RowArgs& a, std::uint32_t begin,
    std::uint32_t end, unsigned row, std::uint32_t* lds) {
    std::uint32_t mine = 0;
    if (sel.active) for (auto i = begin; i < end; ++i) mine += order_key(logit_at(a, i)) == sel.prefix ? 1U : 0U;
    std::uint32_t base = block_exclusive(mine, lds);
    if (sel.active) for (unsigned b = 0; b < blockIdx.x; ++b) base += s.block_eq[row * kBlocks + b];
    return base;
}
__device__ __forceinline__ bool selected(const Select& sel, std::uint32_t key, std::uint32_t& equal_rank) {
    if (!sel.active) return true;
    if (key > sel.prefix) return true;
    if (key < sel.prefix) return false;
    return equal_rank++ < sel.remaining;
}
__device__ double q_probability(const RowArgs& a, std::uint32_t token) {
    if (a.point_draft) return static_cast<double>(a.draft == token);
    std::uint32_t lo = 0, hi = a.q_count;
    while (lo < hi) { const auto mid = (lo + hi) / 2U; if (a.q_tokens[mid] < token) lo = mid + 1U; else hi = mid; }
    return lo < a.q_count && a.q_tokens[lo] == token ? a.q_probs[lo] : 0.0;
}
__device__ __forceinline__ bool candidate_before(const Candidate& a, const Candidate& b) {
    return a.key > b.key || (a.key == b.key && a.id < b.id);
}
// Bitonic sort of c[0, size) (size a power of two) by (key desc, id asc), all threads of the block.
__device__ void sort_candidates(Candidate* c, unsigned size) {
    for (unsigned span = 2U; span <= size; span <<= 1U)
        for (unsigned stride = span >> 1U; stride > 0U; stride >>= 1U) {
            for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
                const auto partner = j ^ stride;
                if (partner > j) {
                    const bool ascending = (j & span) == 0U;
                    const bool swap = ascending ? candidate_before(c[partner], c[j]) : candidate_before(c[j], c[partner]);
                    if (swap) { const auto t = c[j]; c[j] = c[partner]; c[partner] = t; }
                }
            }
            __syncthreads();
        }
}
// Bitonic sort of v[0, size) descending.
__device__ void sort_desc(u64* v, unsigned size) {
    for (unsigned span = 2U; span <= size; span <<= 1U)
        for (unsigned stride = span >> 1U; stride > 0U; stride >>= 1U) {
            for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
                const auto partner = j ^ stride;
                if (partner > j) {
                    const bool descending = (j & span) == 0U;
                    const bool swap = descending ? v[j] < v[partner] : v[partner] < v[j];
                    if (swap) { const auto t = v[j]; v[j] = v[partner]; v[partner] = t; }
                }
            }
            __syncthreads();
        }
}

// The kept entries c[0, n) of a row (token id order, w = exp z, room for the next power of two) decided by the
// whole workgroup exactly as the host does: the total summed in token id order, the top-p prefix of the
// (w desc, id asc) order and its mass, the cumulative probabilities, the acceptance test and the residual walk.
__device__ void decide_kept(const RowArgs& a, const Policy& policy, Candidate* c, std::uint32_t n, Result* result, Candidate* compact) {
    __shared__ double total_shared;
    unsigned size = 2U;
    while (size < n) size <<= 1U;
    for (unsigned j = n + threadIdx.x; j < size; j += blockDim.x) c[j] = Candidate{0U, kNone, 0.0};
    if (a.q_out) for (std::uint32_t j = threadIdx.x; j < policy.vocab; j += blockDim.x) a.q_out[j] = 0.0;
    __syncthreads();
    if (threadIdx.x == 0U) { double total = 0.0; for (std::uint32_t j = 0; j < n; ++j) total += c[j].w; total_shared = total; }
    __syncthreads();
    const double total = total_shared;
    if (policy.top_p_active) sort_candidates(c, size);
    if (threadIdx.x != 0U) return;
    std::uint32_t count = n;
    double norm = total;
    if (policy.top_p_active) {
        const double target = policy.top_p * total;
        double mass = 0.0;
        count = 0;
        while (count < n) { mass += c[count].w; ++count; if (mass >= target) break; }
        norm = mass;
    }
    const auto p_of = [&](std::uint32_t j) { return c[j].w / norm; };
    const auto sample = [&](double u) {
        double cumulative = 0.0;
        for (std::uint32_t j = 0; j < count; ++j) { cumulative += p_of(j); if (u < cumulative) return token_at(a, c[j].id); }
        return token_at(a, c[count - 1U].id);
    };
    std::uint32_t token = kNone, flags = flag_done;
    if (a.defer_bonus && count && a.draft == kNone) {
        for (unsigned j = 0; j < count; ++j) compact[j] = {0, token_at(a, c[j].id), p_of(j)};
        *result = {count, flag_deferred};
        return;
    }
    if (a.draft == kNone) token = sample(a.u_plain);
    else {
        flags |= flag_drafted;
        const double qd = q_probability(a, a.draft);
        double pd = 0.0;
        for (std::uint32_t j = 0; j < count; ++j) if (token_at(a, c[j].id) == a.draft) { pd = p_of(j); break; }
        if (!(qd > 0.0)) { token = a.draft; flags |= flag_bad_draft; }
        else if (a.u_accept * qd < pd) { token = a.draft; flags |= flag_accepted; }
        else {
            flags |= flag_residual;
            double mass = 0.0;
            for (std::uint32_t j = 0; j < count; ++j) mass += fmax(0.0, p_of(j) - q_probability(a, token_at(a, c[j].id)));
            if (!(mass > 0.0)) token = sample(a.u_residual);
            else {
                const double target = a.u_residual * mass;
                double cumulative = 0.0;
                std::uint32_t last = a.draft;
                for (std::uint32_t j = 0; j < count; ++j) {
                    const auto t = token_at(a, c[j].id);
                    const double r = fmax(0.0, p_of(j) - q_probability(a, t));
                    if (!(r > 0.0)) continue;
                    cumulative += r; last = t;
                    if (target < cumulative) { token = t; break; }
                }
                if (token == kNone) token = last;
            }
        }
    }
    if (a.q_out) for (std::uint32_t j = 0; j < count; ++j) a.q_out[c[j].id] = p_of(j);
    if (a.token_out) *a.token_out = token;
    *result = {token, flags};
}

// Small rows: at most kCand entries pass the cutoff and top-k. They are compacted in token order and decided by
// decide_kept.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_small_count_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    if ((st.flags & (flag_small | flag_nonfinite)) != flag_small) return;
    const RowArgs& a = rows[row];
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    __shared__ std::uint32_t ranks[kThreads];
    const auto topk = st.topk;
    auto rank = equal_rank_base(s, topk, a, begin, end, row, ranks);
    const float max = st.max;
    std::uint32_t n = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (auto i = begin; i < end; ++i) {
        const float l = logit_at(a, i);
        n += z_of(l, max, policy.temperature) >= policy.cutoff && selected(topk, order_key(l), rank) ? 1U : 0U;
    }
    __shared__ std::uint32_t counts[kThreads];
    const auto total = block_reduce(n, counts, [](std::uint32_t x, std::uint32_t y) { return x + y; });
    if (threadIdx.x == 0U) s.block_count[row * kBlocks + blockIdx.x] = total;
}
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_small_collect_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    if ((st.flags & (flag_small | flag_nonfinite)) != flag_small) return;
    const RowArgs& a = rows[row];
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    __shared__ std::uint32_t ranks[kThreads];
    const auto topk = st.topk;
    const float max = st.max;
    auto rank = equal_rank_base(s, topk, a, begin, end, row, ranks);
    auto rank_count = rank;
    std::uint32_t n = 0;
    for (auto i = begin; i < end; ++i) {
        const float l = logit_at(a, i);
        n += z_of(l, max, policy.temperature) >= policy.cutoff && selected(topk, order_key(l), rank_count) ? 1U : 0U;
    }
    __shared__ std::uint32_t lds[kThreads];
    auto position = block_exclusive(n, lds);
    for (unsigned b = 0; b < blockIdx.x; ++b) position += s.block_count[row * kBlocks + b];
    Candidate* out = s.candidates + static_cast<std::uint64_t>(row) * kCand;
    for (auto i = begin; i < end; ++i) {
        const float l = logit_at(a, i);
        const double z = z_of(l, max, policy.temperature);
        if (z >= policy.cutoff && selected(topk, order_key(l), rank) && position < kCand) out[position++] = {order_key(l), i, exp(z)};
    }
}
template <class RowSet>
__global__ __launch_bounds__(kSmallThreads) void sample_small_decide_kernel(RowSet rows, Policy policy, Scratch s, Result* results) {
    const auto row = blockIdx.x;
    const auto& st = s.state[row];
    if ((st.flags & (flag_small | flag_nonfinite)) != flag_small) return;
    __shared__ Candidate c[kCand];
    __shared__ std::uint32_t kept_shared;
    if (threadIdx.x == 0U) {
        std::uint32_t kept = 0;
        for (unsigned b = 0; b < kBlocks; ++b) kept += s.block_count[row * kBlocks + b];
        kept_shared = kept < kCand ? kept : kCand;
    }
    __syncthreads();
    const auto n = kept_shared;
    const Candidate* in = s.candidates + static_cast<std::uint64_t>(row) * kCand;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) c[j] = in[j];
    decide_kept(rows[row], policy, c, n, results + row, s.candidates + row * kCand);
}

// Top-k up to kTopkOnePass in one pass over the logits. Each workgroup selects its own k largest entries
// (radix selection in LDS; ties at the k-th key take the lowest ids) and writes them in token order: the global
// top-k under (key desc, id asc) is contained in the union of these lists.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void topk_block_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t prefix, mask, remaining, all;
    __shared__ std::uint32_t lds[kThreads];
    if (threadIdx.x == 0U) { prefix = 0U; mask = 0U; remaining = policy.top_k; all = 0U; }
    if constexpr (std::is_same_v<RowSet, ResidentRows>) enter_sample_tail(true);
    const RowArgs& a = rows[row];
    bool bad = false;
    for (unsigned shift = 24U, round = 0U; round < 4U; ++round, shift -= 8U) {
        hist[threadIdx.x] = 0U;
        __syncthreads();
        const auto p = prefix, m = mask;
        if (all) break;
        for (auto i = begin; i < end; ++i) {
            const float l = logit_at(a, i);
            if (round == 0U) bad = bad || !isfinite(l);
            const auto key = order_key(l);
            if ((key & m) == p) atomicAdd(&hist[(key >> shift) & 255U], 1U);
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            if (round == 0U) {
                std::uint32_t n = 0;
                for (unsigned b = 0; b < 256U; ++b) n += hist[b];
                if (n <= remaining) all = 1U;
            }
            if (!all) {
                std::uint32_t above = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    if (above + hist[bin] >= remaining) {
                        remaining -= above;
                        prefix |= static_cast<std::uint32_t>(bin) << shift;
                        mask |= 255U << shift;
                        break;
                    }
                    above += hist[bin];
                }
            }
        }
        __syncthreads();
    }
    if (bad) atomicOr(&s.state[row].flags, flag_nonfinite);
    const bool take_all = all != 0U;
    const auto key_k = prefix, need = remaining;
    // Ties at the k-th key: the first `need` in token order.
    std::uint32_t ties = 0;
    if (!take_all) for (auto i = begin; i < end; ++i) ties += order_key(logit_at(a, i)) == key_k ? 1U : 0U;
    auto tie_rank = block_exclusive(ties, lds);
    const auto keep = [&](std::uint32_t key, std::uint32_t& rank) {
        if (take_all || key > key_k) return true;
        if (key < key_k) return false;
        return rank++ < need;
    };
    auto rank_count = tie_rank;
    std::uint32_t mine = 0;
    for (auto i = begin; i < end; ++i) mine += keep(order_key(logit_at(a, i)), rank_count) ? 1U : 0U;
    auto position = block_exclusive(mine, lds);
    Candidate* out = s.candidates + (static_cast<std::uint64_t>(row) * kBlocks + blockIdx.x) * kTopkOnePass;
    for (auto i = begin; i < end; ++i) {
        const auto key = order_key(logit_at(a, i));
        if (keep(key, tie_rank) && position < kTopkOnePass) out[position++] = {key, i, 0.0};
    }
    __shared__ std::uint32_t counts[kThreads];
    const auto total = block_reduce(mine, counts, [](std::uint32_t x, std::uint32_t y) { return x + y; });
    if (threadIdx.x == 0U) s.block_count[row * kBlocks + blockIdx.x] = total < kTopkOnePass ? total : kTopkOnePass;
}
// Merge: the block lists in block order are in token order; the k largest of them (key desc, id asc) that pass
// the cutoff are the kept set, decided by decide_kept.
template <class RowSet>
__global__ __launch_bounds__(kSmallThreads) void topk_merge_kernel(RowSet rows, Policy policy, Scratch s, Result* results) {
    const auto row = blockIdx.x;
    if (s.state[row].flags & flag_nonfinite) return;
    const RowArgs& a = rows[row];
    __shared__ std::uint32_t offsets[kBlocks + 1U];
    __shared__ std::uint32_t index[kCand];
    __shared__ u64 order[kCand];
    __shared__ std::uint8_t chosen[kCand];
    __shared__ Candidate c[kTopkOnePass];
    __shared__ std::uint32_t kept_shared;
    if (threadIdx.x == 0U) {
        offsets[0] = 0U;
        for (unsigned b = 0; b < kBlocks; ++b) offsets[b + 1U] = offsets[b] + s.block_count[row * kBlocks + b];
    }
    __syncthreads();
    const auto n = offsets[kBlocks];
    unsigned size = 2U;
    while (size < n) size <<= 1U;
    for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
        if (j < n) {
            unsigned b = 0;
            while (offsets[b + 1U] <= j) ++b;
            const auto& e = s.candidates[(static_cast<std::uint64_t>(row) * kBlocks + b) * kTopkOnePass + (j - offsets[b])];
            index[j] = e.id;
            // (key desc, position asc): the position is in token order.
            order[j] = (static_cast<u64>(e.key) << 32U) | (0xffffffffU - j);
            chosen[j] = 0U;
        } else order[j] = 0ULL;
    }
    __syncthreads();
    sort_desc(order, size);
    const auto k = policy.top_k < n ? policy.top_k : n;
    for (unsigned j = threadIdx.x; j < k; j += blockDim.x) chosen[0xffffffffU - static_cast<std::uint32_t>(order[j])] = 1U;
    __syncthreads();
    if (threadIdx.x == 0U) {
        const float max = logit_at(a, index[0xffffffffU - static_cast<std::uint32_t>(order[0])]);
        std::uint32_t kept = 0;
        for (std::uint32_t j = 0; j < n; ++j) {
            if (!chosen[j]) continue;
            const float l = logit_at(a, index[j]);
            const double z = z_of(l, max, policy.temperature);
            if (z >= policy.cutoff) c[kept++] = {order_key(l), index[j], exp(z)};
        }
        kept_shared = kept;
    }
    __syncthreads();
    decide_kept(a, policy, c, kept_shared, results + row, s.candidates + row * kCand);
}

// Large rows: weights w = exp(z) of the kept elements (cutoff, then top-k), written per index (0 elsewhere);
// block sums.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_weights_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    auto& st = s.state[row];
    if (st.flags & flag_small) return;
    const RowArgs& a = rows[row];
    const float max = st.max;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    __shared__ std::uint32_t ranks[kThreads];
    const auto topk = st.topk;
    auto rank = equal_rank_base(s, topk, a, begin, end, row, ranks);
    double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    double sum = 0.0;
    std::uint32_t kept = 0, last = 0;
    for (auto i = begin; i < end; ++i) {
        const float l = logit_at(a, i);
        const double z = z_of(l, max, policy.temperature);
        const bool keep = z >= policy.cutoff && selected(topk, order_key(l), rank);
        const double w = keep ? exp(z) : 0.0;
        weights[i] = w;
        if (keep) { sum += w; ++kept; last = i; }
    }
    __shared__ double lds[kThreads];
    __shared__ std::uint32_t counts[kThreads];
    const double block_sum = block_sequential_sum(sum, lds);
    const auto block_kept = block_reduce(kept, counts, [](std::uint32_t x, std::uint32_t y) { return x + y; });
    if (kept) atomicMax(&st.last_kept, last);
    if (threadIdx.x == 0U) { s.block_sum[row * kBlocks + blockIdx.x] = block_sum; s.block_count[row * kBlocks + blockIdx.x] = block_kept; }
}
__global__ void sample_after_weights_kernel(Policy policy, Scratch s) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    if (st.flags & flag_small) return;
    double total = 0.0;
    std::uint32_t kept = 0;
    for (unsigned b = 0; b < kBlocks; ++b) { total += s.block_sum[row * kBlocks + b]; kept += s.block_count[row * kBlocks + b]; }
    st.total = total; st.kept_count = kept;
    if (policy.top_p_active && !(st.flags & flag_nonfinite)) {
        st.flags |= flag_top_p;
        st.quant.active = 1U; st.quant.kind = 0U; st.quant.scale = policy.top_p;
    }
}
// Large draft rows without top-p: the distribution per index.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_q_out_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    const RowArgs& a = rows[row];
    if (!a.q_out || (st.flags & (flag_small | flag_nonfinite | flag_top_p))) return;
    const double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    for (auto i = begin; i < end; ++i) a.q_out[i] = weights[i] / st.total;
}

// Large top-p rows. The prefix is every kept entry with a key above prefix_key plus the entries at prefix_key up
// to index prefix_index (token order), found as a kind-0 quantile; its fixed-point mass normalizes p.
__device__ __forceinline__ bool in_prefix(const RowState& st, std::uint32_t key, std::uint32_t i) {
    return key > st.prefix_key || (key == st.prefix_key && i <= st.prefix_index);
}
__device__ __forceinline__ double quant_value(const Scratch& s, const RowState& st, unsigned row, std::uint32_t vocab,
    std::uint32_t i, std::uint32_t key) {
    const std::uint64_t at = static_cast<std::uint64_t>(row) * vocab + i;
    if (st.quant.kind == 0U) return s.weights[at];
    if (st.quant.kind == 1U) return in_prefix(st, key, i) ? s.weights[at] : 0.0;
    return s.rvals[at];
}
__device__ __forceinline__ bool quant_hit(const Quant& q, u128 cumulative) {
    return q.kind == 0U ? cumulative >= q.target : cumulative > q.target;
}
// One radix round: per-block fixed-point value per 8-bit digit of the entries matching the current key prefix.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void quant_hist_kernel(RowSet rows, Policy policy, Scratch s, unsigned shift) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    const auto& q = st.quant;
    if (!q.active) return;
    __shared__ u64 hist[256][2];
    hist[threadIdx.x][0] = 0ULL; hist[threadIdx.x][1] = 0ULL;
    __syncthreads();
    const RowArgs& a = rows[row];
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    for (auto i = begin; i < end; ++i) {
        const auto key = order_key(logit_at(a, i));
        if ((key & q.mask) != q.prefix) continue;
        const double v = quant_value(s, st, row, policy.vocab, i, key);
        if (!(v > 0.0)) continue;
        u64 hi, lo;
        fp_split(v, hi, lo);
        const auto bin = (key >> shift) & 255U;
        atomicAdd(&hist[bin][0], hi);
        atomicAdd(&hist[bin][1], lo);
    }
    __syncthreads();
    u64* out = s.qhist + ((static_cast<std::uint64_t>(row) * kBlocks + blockIdx.x) * 256U + threadIdx.x) * 2U;
    out[0] = hist[threadIdx.x][0];
    out[1] = hist[threadIdx.x][1];
}
// The digit holding the target; round 0 also sets the target from the set's total.
__global__ __launch_bounds__(kThreads) void quant_pick_kernel(Scratch s, unsigned shift) {
    const auto row = blockIdx.x;
    auto& q = s.state[row].quant;
    if (!q.active) return;
    __shared__ u128 bins[256];
    u64 hi = 0, lo = 0;
    for (unsigned b = 0; b < kBlocks; ++b) {
        const u64* in = s.qhist + ((static_cast<std::uint64_t>(row) * kBlocks + b) * 256U + threadIdx.x) * 2U;
        hi += in[0]; lo += in[1];
    }
    bins[threadIdx.x] = fp_join(hi, lo);
    __syncthreads();
    if (threadIdx.x != 0U) return;
    if (shift == 24U) {
        u128 total = 0;
        for (unsigned bin = 0; bin < 256U; ++bin) total += bins[bin];
        q.total = total;
        // A zero residual mass (p == q up to rounding) samples p with the residual uniform instead.
        if (total == 0) { q.zero = 1U; q.active = 0U; return; }
        // sampling-v1: top_p * total (inclusive), or uniform * mass (exclusive); within the set.
        q.target = fp_of(q.scale * fp_double(total));
        if (q.kind != 0U && q.target >= total) q.target = total - 1U;
    }
    u128 above = 0;
    int chosen = -1, last = -1;
    for (int bin = 255; bin >= 0; --bin) {
        const u128 m = bins[bin];
        if (m == 0) continue;
        last = bin;
        if (quant_hit(q, above + m)) { chosen = bin; break; }
        above += m;
    }
    if (chosen < 0) {
        // Rounding: the target lies beyond the set; take its last entry.
        if (last < 0) { q.active = 0U; return; }
        chosen = last;
        above -= bins[last];
        q.target = q.kind == 0U ? bins[last] : bins[last] - 1U;
    } else q.target -= above;
    q.above += above;
    q.prefix |= static_cast<std::uint32_t>(chosen) << shift;
    q.mask |= 255U << shift;
}
// Entries at the final key: per-block fixed-point sums, then a walk in token order.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void quant_tie_sum_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    const auto& q = st.quant;
    if (!q.active) return;
    const RowArgs& a = rows[row];
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    u128 mine = 0;
    for (auto i = begin; i < end; ++i) {
        const auto key = order_key(logit_at(a, i));
        if (key != q.prefix) continue;
        const double v = quant_value(s, st, row, policy.vocab, i, key);
        if (v > 0.0) mine += fp_of(v);
    }
    __shared__ u128 lds[kThreads];
    lds[threadIdx.x] = mine;
    __syncthreads();
    if (threadIdx.x == 0U) {
        u128 sum = 0;
        for (unsigned t = 0; t < kThreads; ++t) sum += lds[t];
        u64* out = s.qtie + (static_cast<std::uint64_t>(row) * kBlocks + blockIdx.x) * 2U;
        out[0] = static_cast<u64>(sum >> 64U);
        out[1] = static_cast<u64>(sum);
    }
}
template <class RowSet>
__global__ __launch_bounds__(kThreads) void quant_walk_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    auto& q = st.quant;
    if (!q.active) return;
    const RowArgs& a = rows[row];
    __shared__ unsigned chosen_block, chosen_thread;
    __shared__ u128 start;
    __shared__ u128 sums[kThreads];
    if (threadIdx.x == 0U) {
        q.index = kNone; // stays kNone only if the walk fails; the row then reports no decision
        u128 cumulative = 0;
        chosen_block = kNone;
        for (unsigned b = 0; b < kBlocks; ++b) {
            const u64* in = s.qtie + (static_cast<std::uint64_t>(row) * kBlocks + b) * 2U;
            const u128 v = (static_cast<u128>(in[0]) << 64U) | in[1];
            if (v == 0) continue;
            if (quant_hit(q, cumulative + v)) { chosen_block = b; break; }
            cumulative += v;
        }
        start = cumulative;
    }
    __syncthreads();
    const auto block = chosen_block;
    if (block == kNone) { if (threadIdx.x == 0U) q.active = 0U; return; }
    std::uint32_t begin, end;
    thread_range(policy.vocab, block, threadIdx.x, begin, end);
    u128 mine = 0;
    for (auto i = begin; i < end; ++i) {
        const auto key = order_key(logit_at(a, i));
        if (key != q.prefix) continue;
        const double v = quant_value(s, st, row, policy.vocab, i, key);
        if (v > 0.0) mine += fp_of(v);
    }
    sums[threadIdx.x] = mine;
    __syncthreads();
    if (threadIdx.x == 0U) {
        u128 cumulative = start;
        chosen_thread = kNone;
        for (unsigned t = 0; t < kThreads; ++t) {
            if (sums[t] == 0) continue;
            if (quant_hit(q, cumulative + sums[t])) { chosen_thread = t; break; }
            cumulative += sums[t];
        }
        start = cumulative;
    }
    __syncthreads();
    if (threadIdx.x != chosen_thread) return;
    u128 cumulative = start;
    for (auto i = begin; i < end; ++i) {
        const auto key = order_key(logit_at(a, i));
        if (key != q.prefix) continue;
        const double v = quant_value(s, st, row, policy.vocab, i, key);
        if (!(v > 0.0)) continue;
        cumulative += fp_of(v);
        if (quant_hit(q, cumulative)) { q.index = i; q.cum = q.above + cumulative; return; }
    }
}
__device__ void quant_reset(Quant& q, std::uint32_t kind, double scale) {
    q.target = 0; q.above = 0; q.total = 0; q.cum = 0;
    q.scale = scale; q.active = 1U; q.kind = kind; q.prefix = 0U; q.mask = 0U; q.index = 0U; q.zero = 0U;
}
// After the prefix: its mass, the draft's acceptance, and the next quantile (sample or residual).
template <class RowSet>
__global__ void topp_after_prefix_kernel(RowSet rows, Policy policy, Scratch s, Result* results) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    if (!(st.flags & flag_top_p)) return;
    auto& q = st.quant;
    if (!q.active || q.index == kNone) { q.active = 0U; return; }
    st.prefix_key = q.prefix; st.prefix_index = q.index; st.mass = fp_double(q.cum);
    const RowArgs& a = rows[row];
    if (a.draft == kNone) { quant_reset(q, 1U, a.u_plain); return; }
    const double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    const double w = weights[a.draft];
    const double pd = w > 0.0 && in_prefix(st, order_key(a.logits[a.draft]), a.draft) ? w / st.mass : 0.0;
    const double qd = q_probability(a, a.draft);
    q.active = 0U;
    if (!(qd > 0.0)) { results[row] = {a.draft, flag_done | flag_drafted | flag_bad_draft}; return; }
    if (a.u_accept * qd < pd) { results[row] = {a.draft, flag_done | flag_drafted | flag_accepted}; return; }
    quant_reset(q, 2U, a.u_residual);
}
// Residual values r = max(0, p - q) over the prefix (drafted rows are target rows: index = token id).
template <class RowSet>
__global__ __launch_bounds__(kThreads) void topp_residual_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    if (!(st.flags & flag_top_p) || !st.quant.active || st.quant.kind != 2U) return;
    const RowArgs& a = rows[row];
    const std::uint64_t base = static_cast<std::uint64_t>(row) * policy.vocab;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    for (auto i = begin; i < end; ++i) {
        const double w = s.weights[base + i];
        s.rvals[base + i] = w > 0.0 && in_prefix(st, order_key(a.logits[i]), i) ? fmax(0.0, w / st.mass - q_probability(a, i)) : 0.0;
    }
}
// Large top-p draft rows: the distribution per index.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void topp_q_out_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    const auto& st = s.state[row];
    const RowArgs& a = rows[row];
    if (!a.q_out || !(st.flags & flag_top_p)) return;
    const double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    for (auto i = begin; i < end; ++i) {
        const double w = weights[i];
        a.q_out[i] = w > 0.0 && in_prefix(st, order_key(logit_at(a, i)), i) ? w / st.mass : 0.0;
    }
}
// After a sample or residual quantile: the token, or (zero residual mass) a sample of p with the residual uniform.
template <class RowSet>
__global__ void topp_finish_kernel(RowSet rows, Scratch s, Result* results) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    if (!(st.flags & flag_top_p)) return;
    auto& q = st.quant;
    const RowArgs& a = rows[row];
    if (!q.active) {
        if (q.kind == 2U && q.zero) quant_reset(q, 1U, a.u_residual);
        return;
    }
    if (q.index == kNone) { q.active = 0U; return; }
    const auto token = token_at(a, q.index);
    if (a.token_out) *a.token_out = token;
    results[row] = {token, flag_done | (a.draft == kNone ? 0U : flag_drafted | flag_residual)};
    q.active = 0U;
}

// Large rows without top-p: find the element where the running sum of `value(i)` first exceeds `target`;
// thread 0 walks the block sums, the block's threads sum their ranges, thread 0 their prefix, one thread its range.
template <typename Value>
__device__ std::uint32_t token_order_search(const double* block_sums, double target, std::uint32_t vocab, Value&& value,
    std::uint32_t fallback, double* lds_d, std::uint32_t* lds_u) {
    __shared__ unsigned chosen_block;
    __shared__ double before_block;
    if (threadIdx.x == 0U) {
        chosen_block = kNone; double cumulative = 0.0;
        for (unsigned b = 0; b < kBlocks; ++b) {
            if (target < cumulative + block_sums[b]) { chosen_block = b; break; }
            cumulative += block_sums[b];
        }
        before_block = cumulative;
    }
    __syncthreads();
    const auto block = chosen_block;
    if (block == kNone) return fallback;
    std::uint32_t begin, end;
    thread_range(vocab, block, threadIdx.x, begin, end);
    double mine = 0.0;
    for (auto i = begin; i < end; ++i) mine += value(i);
    lds_d[threadIdx.x] = mine;
    __syncthreads();
    if (threadIdx.x == 0U) {
        double cumulative = before_block, last_start = before_block;
        std::uint32_t chosen = kNone, last = kNone;
        for (unsigned t = 0; t < kThreads; ++t) {
            const double next = cumulative + lds_d[t];
            if (lds_d[t] > 0.0) { last = t; last_start = cumulative; }
            if (target < next) { chosen = t; break; }
            cumulative = next;
        }
        // Rounding: the block's threads summed from its start can stay just below a target its total exceeded.
        if (chosen == kNone) { chosen = last; cumulative = last_start; }
        lds_u[0] = chosen;
        lds_d[0] = cumulative;
    }
    __syncthreads();
    const auto thread = lds_u[0];
    const double start = lds_d[0];
    __syncthreads();
    if (thread == kNone) return fallback;
    __shared__ std::uint32_t found;
    if (threadIdx.x == 0U) found = fallback;
    __syncthreads();
    if (threadIdx.x == thread) {
        thread_range(vocab, block, thread, begin, end);
        double cumulative = start;
        std::uint32_t last = kNone;
        for (auto i = begin; i < end; ++i) {
            const double v = value(i);
            if (!(v > 0.0)) continue;
            cumulative += v; last = i;
            if (target < cumulative) break;
        }
        // The range's own running sum may round just below the target that its total exceeded.
        if (last != kNone) found = last;
    }
    __syncthreads();
    return found;
}
// Drafted rows are target rows (index = token id).
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_decide_kernel(RowSet rows, Policy policy, Scratch s, Result* results) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    if (st.flags & (flag_nonfinite | flag_top_p | flag_small)) return;
    const RowArgs& a = rows[row];
    const double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    const double total = st.total;
    __shared__ double lds_d[kThreads];
    __shared__ std::uint32_t lds_u[kThreads];
    const auto plain = [&](double u) {
        return token_order_search(s.block_sum + row * kBlocks, u * total, policy.vocab, [&](std::uint32_t i) { return weights[i]; },
            st.last_kept, lds_d, lds_u);
    };
    if (a.draft == kNone) {
        const auto token = token_at(a, plain(a.u_plain));
        if (threadIdx.x == 0U) { if (a.token_out) *a.token_out = token; results[row] = {token, flag_done}; }
        return;
    }
    const double qd = q_probability(a, a.draft);
    const double pd = weights[a.draft] / total;
    if (!(qd > 0.0)) {
        if (threadIdx.x == 0U) results[row] = {a.draft, flag_done | flag_drafted | flag_bad_draft};
        return;
    }
    if (a.u_accept * qd < pd) {
        if (threadIdx.x == 0U) results[row] = {a.draft, flag_done | flag_drafted | flag_accepted};
        return;
    }
    if (threadIdx.x == 0U) st.flags |= flag_need_residual;
}
// Residual rows: r = max(0, p - q) per kept token, block sums.
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_residual_kernel(RowSet rows, Policy policy, Scratch s) {
    const auto row = blockIdx.y;
    auto& st = s.state[row];
    if (!(st.flags & flag_need_residual)) return;
    const RowArgs& a = rows[row];
    const double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    std::uint32_t begin, end;
    thread_range(policy.vocab, blockIdx.x, threadIdx.x, begin, end);
    double sum = 0.0;
    std::uint32_t last = 0;
    bool any = false;
    for (auto i = begin; i < end; ++i) {
        if (!(weights[i] > 0.0)) continue;
        const double r = fmax(0.0, weights[i] / st.total - q_probability(a, i));
        if (r > 0.0) { sum += r; last = i; any = true; }
    }
    __shared__ double lds[kThreads];
    const double block = block_sequential_sum(sum, lds);
    if (any) atomicMax(&st.last_residual, last);
    if (threadIdx.x == 0U) s.block_residual[row * kBlocks + blockIdx.x] = block;
}
template <class RowSet>
__global__ __launch_bounds__(kThreads) void sample_residual_decide_kernel(RowSet rows, Policy policy, Scratch s, Result* results) {
    const auto row = blockIdx.x;
    auto& st = s.state[row];
    if (!(st.flags & flag_need_residual)) return;
    const RowArgs& a = rows[row];
    const double* weights = s.weights + static_cast<std::uint64_t>(row) * policy.vocab;
    __shared__ double lds_d[kThreads];
    __shared__ std::uint32_t lds_u[kThreads];
    double mass = 0.0;
    for (unsigned b = 0; b < kBlocks; ++b) mass += s.block_residual[row * kBlocks + b];
    std::uint32_t token;
    if (!(mass > 0.0))
        token = token_order_search(s.block_sum + row * kBlocks, a.u_residual * st.total, policy.vocab,
            [&](std::uint32_t i) { return weights[i]; }, st.last_kept, lds_d, lds_u);
    else
        token = token_order_search(s.block_residual + row * kBlocks, a.u_residual * mass, policy.vocab,
            [&](std::uint32_t i) { return weights[i] > 0.0 ? fmax(0.0, weights[i] / st.total - q_probability(a, i)) : 0.0; },
            st.last_residual, lds_d, lds_u);
    if (threadIdx.x == 0U) results[row] = {token, flag_done | flag_drafted | flag_residual};
}
__global__ void sample_nonfinite_kernel(Scratch s, Result* results, unsigned rows) {
    const auto row = threadIdx.x;
    if (row < rows && (s.state[row].flags & flag_nonfinite)) results[row] = {0U, flag_nonfinite};
}

void require(bool ok, const char* message) { if (!ok) throw std::invalid_argument(message); }

template <class T = Result>
class PinnedResults {
public:
    explicit PinnedResults(unsigned count) {
        check(STRIX_SAMPLE_HOST_ALLOC(reinterpret_cast<void**>(&host_), sizeof(T) * count, host_alloc_flags),
            "device token sampler results");
        try {
            device_ = mapped_device_pointer(host_);
        } catch (...) {
            (void)STRIX_SAMPLE_HOST_FREE(host_);
            throw;
        }
    }
    ~PinnedResults() { (void)STRIX_SAMPLE_HOST_FREE(host_); }
    PinnedResults(const PinnedResults&) = delete;
    PinnedResults& operator=(const PinnedResults&) = delete;

    struct View { T* host; T* device; };
    View view(unsigned offset = 0U) const { return {host_ + offset, device_ + offset}; }
    T operator[](unsigned index) const { return host_[index]; }

private:
    T* host_ = nullptr;
    T* device_ = nullptr;
};

// Byte offsets of the scratch for `rows` rows of at most `c` entries (also the size a caller accounts).
struct ScratchLayout {
    std::uint64_t bytes = 0;
    std::uint64_t max = 0, count = 0, eq = 0, hist = 0, weights = 0, sum = 0, residual = 0, candidates = 0, state = 0,
        rvals = 0, qhist = 0, qtie = 0;
    ScratchLayout(std::uint32_t c, std::uint32_t rows) {
        require(c > 0U && rows > 0U && rows <= kMaxRows, "device token sampler geometry is invalid");
        const auto take = [&](std::uint64_t size) { const auto out = bytes; bytes = (bytes + size + 255U) / 256U * 256U; return out; };
        max = take(sizeof(float) * rows * kBlocks); count = take(4ULL * rows * kBlocks);
        eq = take(4ULL * 2U * rows * kBlocks); hist = take(4ULL * rows * kBlocks * 256U);
        weights = take(8ULL * rows * c); sum = take(8ULL * rows * kBlocks); residual = take(8ULL * rows * kBlocks);
        candidates = take(sizeof(Candidate) * rows * kCand); state = take(sizeof(RowState) * rows);
        rvals = take(8ULL * rows * c); qhist = take(16ULL * rows * kBlocks * 256U);
        qtie = take(16ULL * rows * kBlocks);
        take_resident_rows(rows, take);
    }
    std::uint64_t resident_rows = 0, resident_results = 0, resident_valid = 0;

    void take_resident_rows(std::uint32_t rows, const auto& take) {
        resident_rows = take(sizeof(RowArgs) * rows);
        resident_results = take(sizeof(Result) * rows);
        resident_valid = take(sizeof(std::uint32_t));
    }
};

// Scratch for `max_rows` rows of at most `capacity` entries, and the kernel sequence.
struct Engine {
    std::uint32_t capacity, max_rows;
    Scratch scratch{};
    void* device_memory = nullptr;
    RowArgs* resident_rows = nullptr;
    Result* resident_results = nullptr;
    std::uint32_t* resident_valid = nullptr;
    Engine(std::uint32_t c, std::uint32_t rows) : capacity(c), max_rows(rows) {
        const ScratchLayout l(c, rows);
        check(STRIX_SAMPLE_RT(Malloc)(&device_memory, l.bytes), "device token sampler scratch");
        auto* base = static_cast<unsigned char*>(device_memory);
        scratch.block_max = reinterpret_cast<float*>(base + l.max);
        scratch.block_count = reinterpret_cast<std::uint32_t*>(base + l.count);
        scratch.block_eq = reinterpret_cast<std::uint32_t*>(base + l.eq);
        scratch.hist = reinterpret_cast<std::uint32_t*>(base + l.hist);
        scratch.weights = reinterpret_cast<double*>(base + l.weights);
        scratch.block_sum = reinterpret_cast<double*>(base + l.sum);
        scratch.block_residual = reinterpret_cast<double*>(base + l.residual);
        scratch.candidates = reinterpret_cast<Candidate*>(base + l.candidates);
        scratch.state = reinterpret_cast<RowState*>(base + l.state);
        scratch.rvals = reinterpret_cast<double*>(base + l.rvals);
        scratch.qhist = reinterpret_cast<u64*>(base + l.qhist);
        scratch.qtie = reinterpret_cast<u64*>(base + l.qtie);
        resident_rows = reinterpret_cast<RowArgs*>(base + l.resident_rows);
        resident_results = reinterpret_cast<Result*>(base + l.resident_results);
        resident_valid = reinterpret_cast<std::uint32_t*>(base + l.resident_valid);
    }
    ~Engine() { if (device_memory) (void)STRIX_SAMPLE_RT(Free)(device_memory); }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    // Enqueues every kernel for `count` rows of `vocab` entries; `results` (pinned host) is filled when the stream
    // reaches the end of the sequence.
    void enqueue(const Rows& r, unsigned count, std::uint32_t vocab, const TokenSamplingPolicy& policy, PinnedResults<>::View output,
        Stream stream) {
        require(count > 0U && count <= max_rows && vocab > 0U && vocab <= capacity, "device token sampling geometry is invalid");
        for (unsigned i = 0; i < count; ++i) output.host[i] = {0U, 0U};
        bool drafts = false;
        for (unsigned k = 0; k < count; ++k)
            drafts = drafts || r.row[k].draft != kNone || r.row[k].q_out != nullptr;
        enqueue_rows(r, count, vocab, policy, output.device, drafts, stream);
    }

    // Row geometry and policy are fixed. RowSet supplies the arguments either
    // by value or by addressing storage written by the preceding device node.
    template <class RowSet>
    void enqueue_rows(const RowSet& r, unsigned count, std::uint32_t vocab, const TokenSamplingPolicy& policy,
                      Result* results, bool drafts, Stream stream, bool fused_resident = false) {
        Policy p;
        p.vocab = vocab; p.top_k = policy.top_k; p.top_p_active = policy.top_p < 1.0F ? 1U : 0U; p.rows = count;
        p.temperature = policy.temperature; p.top_p = policy.top_p;
        // sampling-v1 step 2: the cutoff of z.
        p.cutoff = -40.0;
        if (policy.min_p > 0.0F) p.cutoff = std::max(p.cutoff, std::log(static_cast<double>(policy.min_p)));
        if (!fused_resident)
            check(STRIX_SAMPLE_RT(MemsetAsync)(scratch.state, 0, sizeof(RowState) * count, stream),
                  "device sampler state reset");
        const dim3 grid(kBlocks, count);
        if (p.top_k > 0U && p.top_k <= kTopkOnePass) {
            // Small top-k: one pass over the logits and one merging workgroup per row.
            if constexpr (std::is_same_v<RowSet, ResidentRows>)
                STRIX_SAMPLE_TAIL_LAUNCH(topk_block_kernel<RowSet>, grid, dim3(kThreads), stream, r, p, scratch);
            else
                STRIX_SAMPLE_LAUNCH(topk_block_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            STRIX_SAMPLE_LAUNCH(topk_merge_kernel<RowSet>, dim3(count), dim3(kSmallThreads), 0, stream, r, p, scratch, results);
        } else {
            if constexpr (std::is_same_v<RowSet, ResidentRows>)
                STRIX_SAMPLE_TAIL_LAUNCH(sample_max_kernel<RowSet>, grid, dim3(kThreads), stream, r, p, scratch);
            else
                STRIX_SAMPLE_LAUNCH(sample_max_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            STRIX_SAMPLE_LAUNCH(sample_count_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            STRIX_SAMPLE_LAUNCH(sample_after_count_kernel, dim3(count), dim3(1), 0, stream, p, scratch);
            if (p.top_k) {
                for (unsigned shift = 24U, round = 0U; round < 4U; ++round, shift -= 8U) {
                    STRIX_SAMPLE_LAUNCH(sample_hist_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch, shift);
                    STRIX_SAMPLE_LAUNCH(sample_pick_kernel, dim3(count), dim3(kThreads), 0, stream, scratch, shift);
                }
                STRIX_SAMPLE_LAUNCH(sample_equal_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            }
            STRIX_SAMPLE_LAUNCH(sample_small_count_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            STRIX_SAMPLE_LAUNCH(sample_small_collect_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            STRIX_SAMPLE_LAUNCH(sample_small_decide_kernel<RowSet>, dim3(count), dim3(kSmallThreads), 0, stream, r, p, scratch, results);
            STRIX_SAMPLE_LAUNCH(sample_weights_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
            STRIX_SAMPLE_LAUNCH(sample_after_weights_kernel, dim3(count), dim3(1), 0, stream, p, scratch);
            if (p.top_p_active) {
                // Prefix boundary, then the sample or the residual quantile, then (zero residual mass) a sample of p.
                const auto quantile = [&] {
                    for (unsigned shift = 24U, round = 0U; round < 4U; ++round, shift -= 8U) {
                        STRIX_SAMPLE_LAUNCH(quant_hist_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch, shift);
                        STRIX_SAMPLE_LAUNCH(quant_pick_kernel, dim3(count), dim3(kThreads), 0, stream, scratch, shift);
                    }
                    STRIX_SAMPLE_LAUNCH(quant_tie_sum_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
                    STRIX_SAMPLE_LAUNCH(quant_walk_kernel<RowSet>, dim3(count), dim3(kThreads), 0, stream, r, p, scratch);
                };
                quantile();
                STRIX_SAMPLE_LAUNCH(topp_after_prefix_kernel<RowSet>, dim3(count), dim3(1), 0, stream, r, p, scratch, results);
                if (drafts) {
                    STRIX_SAMPLE_LAUNCH(topp_residual_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
                    STRIX_SAMPLE_LAUNCH(topp_q_out_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
                }
                quantile();
                STRIX_SAMPLE_LAUNCH(topp_finish_kernel<RowSet>, dim3(count), dim3(1), 0, stream, r, scratch, results);
                // A zero-mass rejection reactivates the target quantile.
                // All other rows are inactive and keep their completed result.
                if (drafts) {
                    quantile();
                    STRIX_SAMPLE_LAUNCH(topp_finish_kernel<RowSet>, dim3(count), dim3(1), 0, stream, r, scratch, results);
                }
            } else {
                if (drafts) { STRIX_SAMPLE_LAUNCH(sample_q_out_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch); }
                STRIX_SAMPLE_LAUNCH(sample_decide_kernel<RowSet>, dim3(count), dim3(kThreads), 0, stream, r, p, scratch, results);
                if (drafts) {
                    STRIX_SAMPLE_LAUNCH(sample_residual_kernel<RowSet>, grid, dim3(kThreads), 0, stream, r, p, scratch);
                    STRIX_SAMPLE_LAUNCH(sample_residual_decide_kernel<RowSet>, dim3(count), dim3(kThreads), 0, stream, r, p, scratch, results);
                }
            }
        }
        if (!fused_resident)
            STRIX_SAMPLE_LAUNCH(sample_nonfinite_kernel, dim3(1), dim3(count), 0, stream, scratch, results, count);
        check(STRIX_SAMPLE_RT(GetLastError)(), "device token sampling launch");
    }
};

} // namespace

struct STRIX_SAMPLE_TARGET::Impl {
    std::uint32_t vocab, max_rows;
    Engine engine;
    PinnedResults<> results;                  // one slot per row of a decide call (device_sample_max_rows)
    std::unique_ptr<PinnedResults<spec::SampledWindowResult>> window_results;
    struct QBuffer { std::uint32_t* tokens = nullptr; double* probs = nullptr; std::uint32_t capacity = 0; };
    // Pinned host distributions remain live until the whole batch completes.
    std::vector<QBuffer> q = std::vector<QBuffer>(device_sample_max_rows);
    std::uint64_t fallbacks = 0;
    std::vector<float> host_logits;
    Event start = nullptr, stop = nullptr;
    Impl(std::uint32_t v, std::uint32_t rows) : vocab(v), max_rows(rows), engine(v, rows), results(device_sample_max_rows) {}
    ~Impl() {
        for (auto& b : q) { if (b.tokens) (void)STRIX_SAMPLE_HOST_FREE(b.tokens); if (b.probs) (void)STRIX_SAMPLE_HOST_FREE(b.probs); }
        if (start) (void)STRIX_SAMPLE_RT(EventDestroy)(start);
        if (stop) (void)STRIX_SAMPLE_RT(EventDestroy)(stop);
    }
    // A host draft distribution, token id ascending for the kernels' binary search.
    void stage_q(unsigned row, const TokenDistribution& d, RowArgs& a) {
        auto& b = q[row];
        const auto n = static_cast<std::uint32_t>(d.tokens().size());
        if (b.capacity < n) {
            if (b.tokens) { check(STRIX_SAMPLE_HOST_FREE(b.tokens), "free draft tokens"); check(STRIX_SAMPLE_HOST_FREE(b.probs), "free draft probabilities"); }
            const auto cap = std::max<std::uint32_t>(n, 4096U);
            check(STRIX_SAMPLE_HOST_ALLOC(reinterpret_cast<void**>(&b.tokens), 4ULL * cap, host_alloc_flags), "draft tokens");
            check(STRIX_SAMPLE_HOST_ALLOC(reinterpret_cast<void**>(&b.probs), 8ULL * cap, host_alloc_flags), "draft probabilities");
            b.capacity = cap;
        }
        std::vector<std::uint32_t> order(n);
        for (std::uint32_t i = 0; i < n; ++i) order[i] = i;
        const auto tokens = d.tokens(); const auto probs = d.probabilities();
        std::sort(order.begin(), order.end(), [&](std::uint32_t x, std::uint32_t y) { return tokens[x] < tokens[y]; });
        for (std::uint32_t i = 0; i < n; ++i) { b.tokens[i] = tokens[order[i]]; b.probs[i] = probs[order[i]]; }
        a.q_tokens = mapped_device_pointer(b.tokens); a.q_probs = mapped_device_pointer(b.probs); a.q_count = n;
    }
    void set_draft(unsigned row, const TokenDraft& draft, RowArgs& a) {
        require(draft.token < vocab, "draft token lies outside the vocabulary");
        a.draft = draft.token;
        if (draft.device.probabilities) {
            a.q_tokens = draft.device.tokens; a.q_probs = draft.device.probabilities; a.q_count = draft.device.count;
        } else stage_q(row, draft.distribution, a);
    }
    // Every enqueue of one decide call, in order on `stream`, then one wait. Enqueue e fills results[offset ...]; the
    // scratch is reused by the next enqueue in stream order (each sequence starts with its own state reset).
    struct Enqueue { Rows rows{}; unsigned count = 0, offset = 0; const TokenSamplingPolicy* policy = nullptr; };
    void run(std::span<const Enqueue> work, unsigned total, Stream stream) {
        const bool timed = sample_timing_enabled();
        if (timed && !start) { check(STRIX_SAMPLE_RT(EventCreate)(&start), "sampler timing event"); check(STRIX_SAMPLE_RT(EventCreate)(&stop), "sampler timing event"); }
        if (timed) check(STRIX_SAMPLE_RT(EventRecord)(start, stream), "sampler timing start");
        for (const auto& e : work) engine.enqueue(e.rows, e.count, vocab, *e.policy, results.view(e.offset), stream);
        if (timed) check(STRIX_SAMPLE_RT(EventRecord)(stop, stream), "sampler timing stop");
        check(STRIX_SAMPLE_RT(StreamSynchronize)(stream), "device token sampling completion");
        if (timed) {
            float ms = 0.0F;
            check(STRIX_SAMPLE_RT(EventElapsedTime)(&ms, start, stop), "sampler timing");
            record_sample_timing(SampleTimingKind::kernels, total, 0.0, static_cast<double>(ms) * 1e-3, total);
        }
    }
};

STRIX_SAMPLE_TARGET::STRIX_SAMPLE_TARGET(std::uint32_t vocabulary, std::uint32_t max_rows)
    : impl_(std::make_unique<Impl>(vocabulary, max_rows)) {}
STRIX_SAMPLE_TARGET::~STRIX_SAMPLE_TARGET() = default;
std::uint64_t STRIX_SAMPLE_TARGET::scratch_bytes(std::uint32_t vocabulary, std::uint32_t max_rows) {
    return ScratchLayout(vocabulary, max_rows).bytes;
}
std::uint64_t STRIX_SAMPLE_TARGET::host_fallbacks() const noexcept { return impl_->fallbacks; }

void STRIX_SAMPLE_TARGET::enqueue_resident(const TokenSamplingPolicy& policy, SampledAcceptance acceptance,
    const ResidentSampleRows& args, void* stream) {
    validate_token_sampling_policy(policy);
    require(policy.temperature > 0.0F && (acceptance == SampledAcceptance::rejection ||
            acceptance == SampledAcceptance::coupled), "invalid resident sampling policy");
    auto& engine = impl_->engine;
    const auto width = args.width;
    require(args.input && args.metadata && args.logits && args.output && width > 0U &&
            (args.target_flag_count == 0U || args.target_flags) &&
            width <= exec::kResidentDraftVerifyRows && width <= engine.max_rows && args.stride >= engine.capacity &&
            args.stride <= (std::numeric_limits<std::size_t>::max() - engine.capacity) / width,
            "invalid resident sampling binding");
    const auto native = static_cast<Stream>(stream);
    const bool fused = serve::resident_tail_overlap_enabled();
    auto* const state = fused ? engine.scratch.state : nullptr;
    if (!fused)
        check(STRIX_SAMPLE_RT(MemsetAsync)(engine.resident_results, 0, sizeof(Result) * width, native),
              "reset resident sampler results");
    STRIX_SAMPLE_TAIL_LAUNCH(resident_sample_rows_kernel, dim3(1), dim3(fused ? width : 1U), native, args,
        engine.resident_rows, engine.resident_valid, engine.capacity, acceptance, state,
        fused ? engine.resident_results : nullptr);
    engine.enqueue_rows(ResidentRows{engine.resident_rows}, width, engine.capacity, policy, engine.resident_results,
                        args.proposals && acceptance == SampledAcceptance::rejection, native, fused);
    STRIX_SAMPLE_TAIL_LAUNCH(finish_resident_sample_kernel, dim3(1), dim3(1), native, args, engine.resident_results,
                            engine.resident_valid, acceptance, state);
}

TokenDraft STRIX_SAMPLE_HOST_DRAFT(const TokenDraft& draft, void* stream) {
    if (!draft.device.probabilities) return draft;
    const auto n = draft.device.count;
    std::vector<std::uint32_t> tokens(n);
    std::vector<double> probs(n);
    const auto s = static_cast<Stream>(stream);
    check(STRIX_SAMPLE_RT(MemcpyAsync)(tokens.data(), draft.device.tokens, 4ULL * n, STRIX_SAMPLE_RT(MemcpyDeviceToHost), s), "draft tokens readback");
    check(STRIX_SAMPLE_RT(MemcpyAsync)(probs.data(), draft.device.probabilities, 8ULL * n, STRIX_SAMPLE_RT(MemcpyDeviceToHost), s), "draft probabilities readback");
    check(STRIX_SAMPLE_RT(StreamSynchronize)(s), "draft distribution readback");
    TokenDraft out;
    out.position = draft.position; out.token = draft.token;
    out.distribution = make_token_distribution_from_probabilities(tokens, probs);
    return out;
}

std::vector<TokenDecision> STRIX_SAMPLE_TARGET::decide(TokenSampler& sampler, std::span<const DeviceSampleRow> rows, void* stream) {
    const DeviceSampleGroup group{&sampler, rows};
    return decide(std::span(&group, 1U), stream);
}

std::vector<TokenDecision> STRIX_SAMPLE_TARGET::decide(std::span<const DeviceSampleGroup> groups, void* stream) {
    auto& i = *impl_;
    const auto plan = plan_device_sample_enqueues(groups, i.max_rows);
    std::vector<Impl::Enqueue> work(plan.enqueues.size());
    std::vector<unsigned> group_slot(groups.size());  // results slot of each group's first row
    for (std::size_t e = 0; e < plan.enqueues.size(); ++e) {
        const auto& pe = plan.enqueues[e];
        auto& w = work[e];
        w.offset = pe.offset;
        w.policy = &groups[plan.order[pe.first]].sampler->policy();
        for (std::uint32_t n = 0; n < pe.groups; ++n) {
            const auto g = plan.order[pe.first + n];
            auto& sampler = *groups[g].sampler;
            const bool coupled = sampler.coupled();
            group_slot[g] = w.offset + w.count;
            for (const auto& row : groups[g].rows) {
                require(row.logits.address && row.logits.bytes >= 4ULL * i.vocab, "sampled logits row is smaller than the vocabulary");
                const unsigned k = w.count++;
                auto& a = w.rows.row[k];
                a.logits = reinterpret_cast<const float*>(row.logits.address);
                const auto u = sampler.uniforms(row.position, row.draft != nullptr);
                a.u_plain = u.plain; a.u_accept = u.accept; a.u_residual = u.residual;
                if (row.draft) {
                    require(row.draft->position == row.position, "draft position differs from the decided position");
                    // Coupled: the device decides the row as without a draft (q is not staged); acceptance is equality below.
                    if (!coupled) i.set_draft(w.offset + k, *row.draft, a);
                }
            }
        }
    }
    const auto s = static_cast<Stream>(stream);
    i.run(work, plan.rows, s);
    std::vector<TokenDecision> out(plan.rows);
    std::size_t at = 0;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const auto& sampler = *groups[g].sampler;
        const auto& policy = sampler.policy();
        const bool coupled = sampler.coupled();
        const auto rows = groups[g].rows;
        for (unsigned k = 0; k < rows.size(); ++k, ++at) {
            const auto result = i.results[group_slot[g] + k];
            require(!(result.flags & flag_nonfinite), "token distribution requires finite logits");
            require(!(result.flags & flag_bad_draft), "draft token must have positive draft probability");
            if (result.flags & flag_host || !(result.flags & flag_done)) {
                // No device decision (not expected): the host transform over this row's logits.
                ++i.fallbacks;
                read_logits_row(rows[k].logits, i.vocab, stream, i.host_logits);
                const auto u = sampler.uniforms(rows[k].position, rows[k].draft != nullptr);
                if (coupled) {
                    out[at] = decide_token_coupled(make_token_distribution(i.host_logits, {}, policy), rows[k].draft, u.plain);
                    continue;
                }
                const auto draft = rows[k].draft ? std::optional<TokenDraft>(STRIX_SAMPLE_HOST_DRAFT(*rows[k].draft, stream)) : std::nullopt;
                out[at] = decide_token(make_token_distribution(i.host_logits, {}, policy), draft ? &*draft : nullptr,
                    u.plain, u.accept, u.residual);
                continue;
            }
            out[at].token = result.token;
            if (coupled) {
                if (rows[k].draft) { out[at].drafted = true; out[at].accepted = result.token == rows[k].draft->token; }
                continue;
            }
            out[at].drafted = (result.flags & flag_drafted) != 0U;
            out[at].accepted = (result.flags & flag_accepted) != 0U;
            out[at].residual = (result.flags & flag_residual) != 0U;
        }
    }
    return out;
}

void STRIX_SAMPLE_TARGET::decide_windows(std::span<const DeviceSampleWindow> windows,
    std::span<spec::SampledWindowResult> results, void* stream) {
    static_assert(spec::sampled_window_max_rows <= kMaxRows);
    require(windows.size() == results.size() && windows.size() <= spec::sampled_window_batch_max_rows,
            "device sampled windows result geometry is invalid");
    if (windows.empty()) return;
    auto& i = *impl_;
    std::vector<DeviceSampleGroup> groups;
    groups.reserve(windows.size());
    for (const auto& w : windows) {
        require(w.stop.size() <= spec::sampled_window_max_stops && w.scores.sampler &&
                !w.scores.sampler->rng_digest(), "invalid device sample window policy");
        groups.push_back(w.scores);
    }
    const auto plan = plan_device_sample_enqueues(groups, i.max_rows, spec::sampled_window_batch_max_rows);
    if (i.q.size() < plan.rows) i.q.resize(plan.rows);
    struct Work {
        Rows rows{};
        SampleWindows args{};
        bool reject = false;
    };
    std::vector<Work> work(plan.enqueues.size());
    for (std::size_t e = 0; e < plan.enqueues.size(); ++e) {
        const auto& pe = plan.enqueues[e];
        auto& pending = work[e];
        unsigned offset = 0;
        for (unsigned g = 0; g < pe.groups; ++g) {
            const auto& input = windows[plan.order[pe.first + g]];
            const auto& sampler = *input.scores.sampler;
            auto& args = pending.args.windows[g];
            args.offset = offset;
            args.rows = static_cast<unsigned>(input.scores.rows.size());
            args.coupled = sampler.coupled();
            args.stops = static_cast<unsigned>(input.stop.size());
            std::ranges::copy(input.stop, args.stop);
            for (unsigned r = 0; r < args.rows; ++r, ++offset) {
                const auto& row = input.scores.rows[r];
                auto& a = pending.rows.row[offset];
                const bool has_draft = r + 1U < args.rows;
                require(row.logits.address && row.logits.bytes >= 4ULL * i.vocab && has_draft == (row.draft != nullptr),
                        "invalid device sample window row");
                a.logits = reinterpret_cast<const float*>(row.logits.address);
                const auto u = sampler.uniforms(row.position, has_draft);
                a.u_plain = u.plain;
                a.u_accept = u.accept;
                a.u_residual = u.residual;
                if (!has_draft) {
                    a.defer_bonus = args.rows > 1U && spec::deferred_bonus_enabled();
                    args.bonus_draw = u.plain;
                    continue;
                }
                const auto& draft = *row.draft;
                require(draft.token < i.vocab && draft.position == row.position, "invalid device sample window draft");
                args.drafts[r] = draft.token;
                if (args.coupled) continue;
                pending.reject = true;
                if (!draft.device.probabilities && draft.distribution.tokens().empty()) {
                    a.draft = draft.token;
                    a.point_draft = true;
                } else {
                    i.set_draft(pe.offset + offset, draft, a);
                }
            }
        }
    }
    if (!i.window_results)
        i.window_results = std::make_unique<PinnedResults<spec::SampledWindowResult>>(spec::sampled_window_batch_max_rows);
    const auto native = static_cast<Stream>(stream);
    try {
        for (std::size_t e = 0; e < plan.enqueues.size(); ++e) {
            const auto& pe = plan.enqueues[e];
            const auto& pending = work[e];
            const auto& policy = groups[plan.order[pe.first]].sampler->policy();
            auto* choices = i.engine.resident_results;
            check(STRIX_SAMPLE_RT(MemsetAsync)(choices, 0, sizeof(Result) * pe.rows, native),
                  "reset sampled window rows");
            i.engine.enqueue_rows(pending.rows, pe.rows, i.vocab, policy, choices, pending.reject, native);
            STRIX_SAMPLE_LAUNCH(finish_sample_windows_kernel, dim3(pe.groups), dim3(1), 0, native,
                                pending.args, choices, i.engine.scratch.candidates, i.window_results->view(pe.first).device);
            check(STRIX_SAMPLE_RT(GetLastError)(), "sampled window prefix launch");
        }
        check(STRIX_SAMPLE_RT(StreamSynchronize)(native), "sampled window completion");
    } catch (...) {
        // Scratch and any mapped proposal distributions remain live until submitted work finishes.
        (void)STRIX_SAMPLE_RT(StreamSynchronize)(native);
        throw;
    }
    for (unsigned g = 0; g < plan.order.size(); ++g) results[plan.order[g]] = (*i.window_results)[g];
}

struct STRIX_SAMPLE_DRAFT::Impl {
    std::uint32_t capacity, max_steps, rows = 0, uploaded = 0;
    Engine engine;
    PinnedResults<> results;            // one per step
    std::uint32_t* order = nullptr;     // device: index (token id order) -> head entry
    std::uint32_t* sorted_ids = nullptr; // device: index -> token id, ascending
    double* q = nullptr;                // device: [max_steps][capacity]
    std::uint32_t* staging = nullptr;   // pinned host: order then ids
    // Recorded behind the uploads that read `staging`: the next vocabulary waits for those transfers alone before it
    // rewrites the buffer. Null until the first upload; `staged_pending` while an upload has not been waited for.
    Event staged = nullptr;
    bool staged_pending = false;
    std::vector<std::uint32_t> merge_scratch;  // new entries of an appended vocabulary (update_draft_vocabulary_order)
    std::vector<std::uint64_t> positions;
    std::vector<Event> starts, stops; // STRIX_SAMPLE_TIMING: per step, read after the chain completed
    Impl(std::uint32_t c, std::uint32_t steps)
        : capacity(c), max_steps(steps), engine(c, 1U), results(std::max<std::uint32_t>(steps, 1U)), positions(steps) {
        require(steps > 0U, "device draft sampler needs a step");
        // A constructor that throws runs no destructor: an allocation that fails releases the ones before it here.
        try {
            check(STRIX_SAMPLE_RT(Malloc)(reinterpret_cast<void**>(&order), 4ULL * c), "device draft order");
            check(STRIX_SAMPLE_RT(Malloc)(reinterpret_cast<void**>(&sorted_ids), 4ULL * c), "device draft ids");
            check(STRIX_SAMPLE_RT(Malloc)(reinterpret_cast<void**>(&q), 8ULL * c * steps), "device draft distributions");
            check(STRIX_SAMPLE_HOST_ALLOC(reinterpret_cast<void**>(&staging), 8ULL * c, host_alloc_flags), "device draft staging");
            merge_scratch.reserve(c);
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() { release(); }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    // Every buffer and event this owns, once: the destructor and the constructor's rollback.
    void release() noexcept {
        // A queued upload still reads the pinned staging buffer: let it finish before the buffer is freed.
        if (staged_pending) (void)STRIX_SAMPLE_RT(EventSynchronize)(staged);
        staged_pending = false;
        if (staged) (void)STRIX_SAMPLE_RT(EventDestroy)(staged);
        staged = nullptr;
        if (staging) (void)STRIX_SAMPLE_HOST_FREE(staging);
        staging = nullptr;
        for (auto* e : starts) (void)STRIX_SAMPLE_RT(EventDestroy)(e);
        for (auto* e : stops) (void)STRIX_SAMPLE_RT(EventDestroy)(e);
        starts.clear();
        stops.clear();
        for (void* p : {static_cast<void*>(order), static_cast<void*>(sorted_ids), static_cast<void*>(q)}) if (p) (void)STRIX_SAMPLE_RT(Free)(p);
        order = sorted_ids = nullptr;
        q = nullptr;
    }
    void set_vocabulary(std::span<const std::uint32_t> ids, std::uint32_t n, Stream stream) {
        require(n > 0U && n <= capacity && (ids.empty() || ids.size() == n), "device draft vocabulary is invalid");
        rows = n;
        if (n == uploaded) return;
        // The staging copy of the previous upload must be complete before it is rewritten. Only that transfer is
        // waited for (its event), not the rest of the stream; the first upload has nothing to wait for.
        if (staged_pending) {
            check(STRIX_SAMPLE_RT(EventSynchronize)(staged), "device draft vocabulary staging");
            staged_pending = false;
        }
        std::uint32_t* perm = staging;
        std::uint32_t* sorted = staging + capacity;
        // The id list is append-only: new entries are merged into the order already staged (same values as a sort
        // of all entries). A refusal leaves `uploaded` at 0, so the next vocabulary is rebuilt whole.
        const auto previous = std::exchange(uploaded, 0U);
        const auto first = update_draft_vocabulary_order(ids, previous, n, perm, sorted, merge_scratch);
        if (first < n) {
            // The device arrays already hold the values below `first`.
            const auto bytes = 4ULL * (n - first);
            try {
                check(STRIX_SAMPLE_RT(MemcpyAsync)(order + first, perm + first, bytes, STRIX_SAMPLE_RT(MemcpyHostToDevice), stream), "device draft order upload");
                check(STRIX_SAMPLE_RT(MemcpyAsync)(sorted_ids + first, sorted + first, bytes, STRIX_SAMPLE_RT(MemcpyHostToDevice), stream), "device draft ids upload");
                if (!staged) check(STRIX_SAMPLE_RT(EventCreate)(&staged), "device draft vocabulary event");
                check(STRIX_SAMPLE_RT(EventRecord)(staged, stream), "device draft vocabulary event");
            } catch (...) {
                // No event marks a transfer that may be queued: drain the stream so staging is free to rewrite.
                (void)STRIX_SAMPLE_RT(StreamSynchronize)(stream);
                throw;
            }
            staged_pending = true;
        }
        uploaded = n;
    }
    void step(const TokenSamplingPolicy& policy, std::uint32_t k, const float* logits, double u, std::uint32_t* slot,
        Stream stream) {
        require(rows > 0U && k < max_steps && logits, "device draft step is invalid");
        Rows r{};
        auto& a = r.row[0];
        a.logits = logits; a.order = order; a.ids = sorted_ids;
        a.q_out = q + static_cast<std::uint64_t>(k) * capacity; a.token_out = slot;
        a.u_plain = u;
        const bool timed = sample_timing_enabled();
        if (timed && starts.empty()) {
            starts.resize(max_steps); stops.resize(max_steps);
            for (std::uint32_t i = 0; i < max_steps; ++i) {
                check(STRIX_SAMPLE_RT(EventCreate)(&starts[i]), "draft timing event"); check(STRIX_SAMPLE_RT(EventCreate)(&stops[i]), "draft timing event");
            }
        }
        if (timed) check(STRIX_SAMPLE_RT(EventRecord)(starts[k], stream), "draft timing start");
        engine.enqueue(r, 1U, rows, policy, results.view(k), stream);
        if (timed) check(STRIX_SAMPLE_RT(EventRecord)(stops[k], stream), "draft timing stop");
    }
    TokenDraft draft(std::uint32_t k) const {
        const auto result = results[k];
        require(!(result.flags & flag_nonfinite), "token distribution requires finite logits");
        if (result.flags & flag_host || !(result.flags & flag_done))
            throw std::logic_error("device draft step produced no decision");
        TokenDraft d;
        d.position = positions[k]; d.token = result.token;
        d.device = {sorted_ids, q + static_cast<std::uint64_t>(k) * capacity, rows};
        return d;
    }
};

STRIX_SAMPLE_DRAFT::STRIX_SAMPLE_DRAFT(std::uint32_t capacity, std::uint32_t max_steps)
    : impl_(std::make_unique<Impl>(capacity, max_steps)) {}
STRIX_SAMPLE_DRAFT::~STRIX_SAMPLE_DRAFT() = default;
void STRIX_SAMPLE_DRAFT::set_vocabulary(std::span<const std::uint32_t> host_ids, std::uint32_t rows, void* stream) {
    impl_->set_vocabulary(host_ids, rows, static_cast<Stream>(stream));
}
void STRIX_SAMPLE_DRAFT::step(const TokenSampler& sampler, std::uint32_t step, const float* logits, std::uint64_t position,
    std::uint32_t* slot, void* stream) {
    require(step < impl_->max_steps, "device draft step is invalid");
    impl_->positions[step] = position;
    // draft_policy(): the policy, or top-k 1 for coupled argmax drafts; draft_uniform(): U(n, plain) when coupled.
    impl_->step(sampler.draft_policy(), step, logits, sampler.draft_uniform(position), slot, static_cast<Stream>(stream));
}
void STRIX_SAMPLE_DRAFT::finish(TokenSampler& sampler, std::uint32_t steps, std::vector<TokenDraft>& out) {
    require(steps <= impl_->max_steps, "device draft steps exceed the sampler");
    out.clear();
    for (std::uint32_t k = 0; k < steps; ++k) {
        out.push_back(impl_->draft(k)); sampler.count_draft();
        if (!impl_->starts.empty()) {
            float ms = 0.0F;
            check(STRIX_SAMPLE_RT(EventElapsedTime)(&ms, impl_->starts[k], impl_->stops[k]), "draft timing");
            record_sample_timing(SampleTimingKind::draft_kernels, 1U, 0.0, static_cast<double>(ms) * 1e-3, 1U);
        }
    }
}

TokenDecision STRIX_SAMPLE_TEST_DECIDE(std::span<const float> logits, const TokenSamplingPolicy& policy,
    const TokenDraft* draft, double u_plain, double u_accept, double u_residual, bool* host_fallback, bool device_q) {
    const auto vocab = static_cast<std::uint32_t>(logits.size());
    validate_token_sampling_policy(policy);
    STRIX_SAMPLE_TARGET::Impl impl(vocab, 1U);
    std::vector<void*> allocations;
    const auto upload = [&](const void* data, std::uint64_t bytes) {
        void* p = nullptr;
        check(STRIX_SAMPLE_RT(Malloc)(&p, bytes), "testing allocation");
        allocations.push_back(p);
        check(STRIX_SAMPLE_RT(Memcpy)(p, data, bytes, STRIX_SAMPLE_RT(MemcpyHostToDevice)), "testing upload");
        return p;
    };
    struct Free { std::vector<void*>& v; ~Free() { for (void* p : v) (void)STRIX_SAMPLE_RT(Free)(p); } } free_all{allocations};
    Rows r{};
    auto& a = r.row[0];
    a.logits = static_cast<const float*>(upload(logits.data(), 4ULL * vocab));
    a.u_plain = u_plain; a.u_accept = u_accept; a.u_residual = u_residual;
    TokenDraft view;
    if (draft) {
        if (device_q) {
            // Token ids ascending with every third id outside the distribution present as a zero entry.
            std::vector<std::uint32_t> ids;
            std::vector<double> probs;
            const auto& d = draft->distribution;
            std::vector<std::uint32_t> members(d.tokens().begin(), d.tokens().end());
            std::sort(members.begin(), members.end());
            std::size_t m = 0;
            for (std::uint32_t t = 0; t < vocab; ++t) {
                const bool member = m < members.size() && members[m] == t;
                if (member) { ids.push_back(t); probs.push_back(d.probability(t)); ++m; }
                else if (t % 3U == 0U) { ids.push_back(t); probs.push_back(0.0); }
            }
            view.position = draft->position; view.token = draft->token;
            view.device = {static_cast<const std::uint32_t*>(upload(ids.data(), 4ULL * ids.size())),
                           static_cast<const double*>(upload(probs.data(), 8ULL * probs.size())),
                           static_cast<std::uint32_t>(ids.size())};
            impl.set_draft(0U, view, a);
        } else impl.set_draft(0U, *draft, a);
    }
    STRIX_SAMPLE_TARGET::Impl::Enqueue enqueue;
    enqueue.rows = r; enqueue.count = 1U; enqueue.policy = &policy;
    impl.run(std::span(&enqueue, 1U), 1U, nullptr);
    const auto result = impl.results[0];
    require(!(result.flags & flag_nonfinite), "token distribution requires finite logits");
    require(!(result.flags & flag_bad_draft), "draft token must have positive draft probability");
    const bool none = (result.flags & flag_host) || !(result.flags & flag_done);
    if (host_fallback) *host_fallback = none;
    if (none) return decide_token(make_token_distribution(logits, {}, policy), draft, u_plain, u_accept, u_residual);
    TokenDecision out;
    out.token = result.token;
    out.drafted = (result.flags & flag_drafted) != 0U;
    out.accepted = (result.flags & flag_accepted) != 0U;
    out.residual = (result.flags & flag_residual) != 0U;
    return out;
}

TokenDraft STRIX_SAMPLE_TEST_DRAFT(std::span<const float> logits, std::span<const std::uint32_t> ids,
    const TokenSamplingPolicy& policy, double u) {
    validate_token_sampling_policy(policy);
    const auto n = static_cast<std::uint32_t>(logits.size());
    STRIX_SAMPLE_DRAFT::Impl impl(n, 1U);
    float* device_logits = nullptr;
    std::uint32_t* slot = nullptr;
    check(STRIX_SAMPLE_RT(Malloc)(reinterpret_cast<void**>(&device_logits), 4ULL * n), "testing draft logits");
    check(STRIX_SAMPLE_RT(Malloc)(reinterpret_cast<void**>(&slot), 4ULL), "testing draft slot");
    struct Free { float* l; std::uint32_t* s; ~Free() { (void)STRIX_SAMPLE_RT(Free)(l); (void)STRIX_SAMPLE_RT(Free)(s); } } free_all{device_logits, slot};
    check(STRIX_SAMPLE_RT(Memcpy)(device_logits, logits.data(), 4ULL * n, STRIX_SAMPLE_RT(MemcpyHostToDevice)), "testing draft logits upload");
    impl.set_vocabulary(ids, n, nullptr);
    impl.positions[0] = 0U;
    impl.step(policy, 0U, device_logits, u, slot, nullptr);
    check(STRIX_SAMPLE_RT(StreamSynchronize)(nullptr), "testing draft step");
    auto d = impl.draft(0U);
    std::uint32_t written = 0;
    check(STRIX_SAMPLE_RT(Memcpy)(&written, slot, 4ULL, STRIX_SAMPLE_RT(MemcpyDeviceToHost)), "testing draft slot readback");
    require(written == d.token, "device draft slot differs from the reported token");
    return STRIX_SAMPLE_HOST_DRAFT(d, nullptr);
}

} // namespace strix

namespace strix {
namespace {

struct ResidentProposalTokens {
    const ResidentTokenDraft* rows;

    __host__ __device__ std::uint32_t operator()(std::uint32_t i) const noexcept { return rows[i].token; }
};

__global__ void prepare_resident_verify_kernel(ResidentVerify args, bool early) {
    enter_sample_tail(early);
    auto& metadata = *args.metadata;
    const auto& input = *args.input;
    const auto* batch = args.sampled_proposals;
    if ((args.draft_failure && *args.draft_failure != 0U) ||
        (batch && !exec::same_resident_pass(input.lease, batch->lease))) {
        session::clear_resident_verify(metadata);
    } else if (!batch) {
        (void)session::prepare_resident_verify(input, args.width, args.draft_block, args.greedy_proposals,
                                               args.greedy_count, args.rows, metadata);
    } else {
        (void)session::prepare_resident_verify_from(input, args.width, args.draft_block, batch->count, args.rows,
                                                   metadata, ResidentProposalTokens{batch->rows});
    }
    if (args.target_step) *args.target_step = metadata.step;
}

struct ResidentGreedyPicks {
    const exec::StepBlock* step;
    const std::uint32_t* tokens;

    __host__ __device__ session::ResidentVerifyPick operator()(std::uint32_t i) const noexcept {
        const auto token = tokens[i];
        const bool has_draft = exec::step_row_valid(*step, i + 1U);
        return {token, has_draft && token == step->row[i + 1U].token, false};
    }
};

__global__ void decide_resident_greedy_kernel(const exec::ResidentDraftVerifyInput* input,
    const session::ResidentVerifyMetadata* metadata, const std::uint32_t* tokens, exec::ResidentDraftVerifyOutput* output,
#if defined(__CUDACC__) && !defined(__HIPCC__)
    const unsigned* flags, std::size_t flag_count,
#endif
    bool early) {
    enter_sample_tail(early);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (resident_target_failed(flags, flag_count)) {
        *output = {};
        return;
    }
#endif
    session::decide_resident_verify_into(*input, *metadata, *output, ResidentGreedyPicks{&metadata->step, tokens});
}

} // namespace

void STRIX_PREPARE_RESIDENT_VERIFY(const ResidentVerify& args, void* stream) {
    if (!args.input || !args.metadata || (args.sampled_proposals && args.greedy_proposals))
        throw std::invalid_argument("invalid resident verify binding");
    STRIX_SAMPLE_TAIL_LAUNCH(prepare_resident_verify_kernel, dim3(1), dim3(1), static_cast<Stream>(stream), args,
                            serve::resident_tail_overlap_enabled());
}

void STRIX_DECIDE_RESIDENT_GREEDY(const exec::ResidentDraftVerifyInput* input,
    const session::ResidentVerifyMetadata* metadata, const std::uint32_t* target_tokens,
    exec::ResidentDraftVerifyOutput* output, void* stream
#if defined(__CUDACC__) && !defined(__HIPCC__)
    , std::span<const unsigned> flags
#endif
    ) {
    if (!input || !metadata || !target_tokens || !output)
        throw std::invalid_argument("invalid resident greedy verify binding");
#if defined(__CUDACC__) && !defined(__HIPCC__)
    STRIX_SAMPLE_TAIL_LAUNCH(decide_resident_greedy_kernel, dim3(1), dim3(1), static_cast<Stream>(stream),
                            input, metadata, target_tokens, output, flags.data(), flags.size(),
                            serve::resident_tail_overlap_enabled());
#else
    STRIX_SAMPLE_TAIL_LAUNCH(decide_resident_greedy_kernel, dim3(1), dim3(1), static_cast<Stream>(stream),
                            input, metadata, target_tokens, output, serve::resident_tail_overlap_enabled());
#endif
}

} // namespace strix
