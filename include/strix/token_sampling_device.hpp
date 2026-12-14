#pragma once
#include "strix/exec/descriptor.hpp"
#include "strix/execution_memory.hpp"
#include "strix/token_sampling.hpp"
#include "strix/spec/verify/linear_verify_step.hpp"
#include "strix/spec/verify/batched_sampled_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix {

// Device form of sampling-v1 (src/token_sampling.cpp): the transform, the inverse-CDF sample and the speculative
// decision of every row run on the GPU over the row's FP32 logits; only the decisions come back. The uniforms
// are the host sampler's (same counter-based draws), so the random numbers are identical.
// In the device rank key +0 sorts above -0. The host treats both zeros as a numeric tie ordered by ID.
// Rows with at most `device_top_p_candidates` entries after cutoff and top-k use one workgroup and sequential sums.
// Large rows without top-p use fixed parallel sums and compare a scaled draw to unnormalized weights. Large
// top-p uses mass quantiles in rank-key order with fixed-point sums. Differences at CDF boundaries are possible
// even for exact weights. Use the explicit host path when the host transform and CDF are required.
inline constexpr std::uint32_t device_top_p_candidates = 2048;

// Which path decides sampled rows. STRIX_SAMPLE_PATH=device|host|auto (default auto); STRIX_SAMPLE_HOST=1 is
// host. The keyed race uses the host path. For CDF policies, auto selects the device path.
enum class TokenSamplingPath : unsigned {device = 0, host = 1};
[[nodiscard]] TokenSamplingPath token_sampling_path(const TokenSamplingPolicy&) noexcept;
[[nodiscard]] inline bool device_token_sampling_enabled(const TokenSamplingPolicy& policy) noexcept {
    return token_sampling_path(policy) == TokenSamplingPath::device;
}
// Draft chain on the device: the device path and STRIX_SAMPLE_DRAFT_HOST unset.
[[nodiscard]] bool device_draft_sampling_enabled(const TokenSamplingPolicy&) noexcept;

struct DeviceSampleRow {
    ExecutionBufferAddress logits;  // FP32, vocabulary entries
    std::uint64_t position = 0;     // absolute position of the decided token
    const TokenDraft* draft = nullptr;
};

// The rows one request decides in a call: its sampler (transform, uniforms, acceptance rule) and its rows.
struct DeviceSampleGroup {
    TokenSampler* sampler = nullptr;
    std::span<const DeviceSampleRow> rows;
};
// Score groups for prefix selection. Every row except the last has a draft.
// An empty proposal distribution denotes a deterministic proposal; otherwise
// callers supply the actual distribution the proposal was sampled from.
struct DeviceSampleWindow {
    DeviceSampleGroup scores;
    std::span<const std::uint32_t> stop;
};

// Rows of all groups of one decide call (one results slot per row).
inline constexpr std::uint32_t device_sample_max_rows = 64;

// Small resident proposal rows borrow the same view as TokenDraft. The
// producer owns the arrays through publication or rollback of this pass.
inline constexpr std::uint32_t resident_draft_max_support = 16;
struct ResidentTokenDraft {
    std::uint64_t position = 0;
    std::uint32_t token = 0;
    TokenDraftDevice distribution;
};

struct ResidentTokenDraftBatch {
    exec::ResidentDraftVerifyLease lease;
    ResidentTokenDraft rows[exec::kResidentDraftVerifyRows - 1U]{};
    std::uint32_t count = 0;
};

namespace spec {

struct ResidentBlockProposals {
    const std::uint32_t* ids;
    const unsigned* failure;
    const ResidentTokenDraftBatch* batch;
};

struct ResidentBlockProposalStorage {
    std::span<std::uint32_t> tokens;
    std::span<double> probabilities;
    ResidentTokenDraftBatch* batch = nullptr;
};

}  // namespace spec

// All addresses are device-resident and stable across replays. The source
// contains either a greedy prefix or its sampled proposal batch.
struct ResidentVerify {
    const exec::ResidentDraftVerifyInput* input = nullptr;
    const std::uint32_t* greedy_proposals = nullptr;
    const ResidentTokenDraftBatch* sampled_proposals = nullptr;
    const unsigned* draft_failure = nullptr;
    session::ResidentVerifyMetadata* metadata = nullptr;
    exec::StepBlock* target_step = nullptr;
    std::uint32_t width = 0;
    std::uint32_t draft_block = 0;
    std::uint32_t greedy_count = 0;
    session::LinearVerifyRows rows = session::LinearVerifyRows::inclusive_valid;
};

struct ResidentSampleRows {
    const exec::ResidentDraftVerifyInput* input = nullptr;
    const session::ResidentVerifyMetadata* metadata = nullptr;
    const ResidentTokenDraftBatch* proposals = nullptr;
    const float* logits = nullptr;
    std::size_t stride = 0;  // FP32 elements between physical rows
    std::uint32_t width = 0;
    exec::ResidentDraftVerifyOutput* output = nullptr;
    const unsigned* target_flags = nullptr;
    std::size_t target_flag_count = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_RESIDENT_SAMPLE_HD __host__ __device__
#else
#define STRIX_RESIDENT_SAMPLE_HD
#endif

[[nodiscard]] STRIX_RESIDENT_SAMPLE_HD constexpr bool valid_resident_token_draft(
    const ResidentTokenDraft& draft, std::uint64_t position, std::uint32_t vocabulary) noexcept {
    const auto& q = draft.distribution;
    if (draft.position != position || draft.token >= vocabulary || !q.tokens || !q.probabilities ||
        q.count == 0U || q.count > resident_draft_max_support) return false;
    double sum = 0.0;
    double picked = 0.0;
    for (std::uint32_t i = 0; i < q.count; ++i) {
        const auto token = q.tokens[i];
        const double probability = q.probabilities[i];
        if (token >= vocabulary || (i != 0U && token <= q.tokens[i - 1U]) ||
            !(probability >= 0.0 && probability <= 1.0)) return false;
        if (token == draft.token) picked = probability;
        sum += probability;
    }
    return picked > 0.0 && sum >= 1.0 - 1e-12 && sum <= 1.0 + 1e-12;
}

// Draw in the proposal's scoring order. Store the complete normalized q
// in ascending token order so the target can compute the residual.
[[nodiscard]] STRIX_RESIDENT_SAMPLE_HD inline unsigned sample_compact_draft_row(
    const float* logits, const std::uint32_t* candidates, unsigned count, unsigned vocabulary,
    double temperature, bool argmax, double uniform, std::uint64_t position,
    std::uint32_t* tokens, double* probabilities, ResidentTokenDraft& draft) {
    if (count == 0U || count > resident_draft_max_support ||
        !(temperature > 0.0 && temperature - temperature == 0.0)) return count;
    double mass[resident_draft_max_support];
    double maximum = 0.0;
    unsigned best = 0U;
    for (unsigned col = 0U; col < count; ++col) {
        const double scaled = static_cast<double>(logits[col]) / temperature;
        if (!(scaled - scaled == 0.0)) return count;
        if (col == 0U || scaled > maximum) {
            maximum = scaled;
            best = col;
        }
        mass[col] = scaled;
    }
    double sum = 0.0;
    for (unsigned col = 0U; col < count; ++col) {
        mass[col] = argmax ? static_cast<double>(col == best) : std::exp(mass[col] - maximum);
        sum += mass[col];
    }
    double cumulative = 0.0;
    unsigned chosen = count;
    unsigned last = best;
    for (unsigned col = 0U; col < count; ++col) {
        mass[col] /= sum;
        if (mass[col] > 0.0) last = col;
        cumulative += mass[col];
        if (chosen == count && uniform < cumulative) chosen = col;
        const auto id = candidates[col];
        unsigned at = col;
        while (at > 0U && tokens[at - 1U] > id) {
            tokens[at] = tokens[at - 1U];
            probabilities[at] = probabilities[at - 1U];
            --at;
        }
        tokens[at] = id;
        probabilities[at] = mass[col];
    }
    if (chosen == count) chosen = last;
    draft = {position, candidates[chosen], {tokens, probabilities, count}};
    return valid_resident_token_draft(draft, position, vocabulary) ? chosen : count;
}

[[nodiscard]] STRIX_RESIDENT_SAMPLE_HD constexpr TokenSampler::Uniforms resident_token_uniforms(
    std::uint64_t key, std::uint64_t position, bool reject) noexcept {
    using enum SpeculationRandomDrawClass;
    using speculation_rng_detail::uniform;
    return {uniform(key, position, serial_target),
            reject ? uniform(key, position, draft_acceptance) : 0.0,
            reject ? uniform(key, position, residual_fallback) : 0.0};
}

#undef STRIX_RESIDENT_SAMPLE_HD

// True when two policies apply the same transform (temperature, top-k, top-p, min-p); the seed only keys uniforms.
[[nodiscard]] inline bool same_token_transform(const TokenSamplingPolicy& a, const TokenSamplingPolicy& b) noexcept {
    return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p && a.min_p == b.min_p;
}

// How one decide call runs its groups: the groups with the same transform share one kernel sequence (the kernels
// decide each row on its own from its logits and its own uniforms, so the tokens equal one call per group), up to
// `max_rows` rows per sequence; a group is never split. `order` lists the groups in enqueue order (first appearance
// of each transform, then input order); enqueue e runs order[first .. first + groups) into results slots
// [offset, offset + rows). Throws for a null sampler, an empty group, a group over max_rows or a call over
// device_sample_max_rows rows.
struct DeviceSampleEnqueue { std::uint32_t first = 0, groups = 0, offset = 0, rows = 0; };
struct DeviceSamplePlan {
    std::vector<std::uint32_t> order;
    std::vector<DeviceSampleEnqueue> enqueues;
    std::uint32_t rows = 0;
};
[[nodiscard]] DeviceSamplePlan plan_device_sample_enqueues(std::span<const DeviceSampleGroup> groups,
    std::uint32_t max_rows, std::uint32_t max_call_rows = device_sample_max_rows);

// Token order of a draft head's entries (the device draft sampler scans a row in token id order): order[i] is the
// head entry with the i-th smallest id and sorted[i] that id, for the first `rows` entries of `ids` (`ids` empty:
// entry r is token r). Both arrays hold at least `rows` values.
//
// The id list of a draft head is append-only. When order / sorted already hold this function's result for the first
// `previous` entries of the same list (0 < previous < rows), only the new entries are sorted and merged into the
// arrays in place. Ids are distinct, so there is one ascending order and the merge writes exactly what a sort of all
// `rows` entries writes, value for value. A first part that no longer matches the arrays is detected and everything
// is rebuilt, as is every other case (previous == 0, fewer rows, no ids).
//
// Returns the first index whose values changed (`rows` when none did): [first, rows) is what a device copy needs.
// Throws std::invalid_argument when two entries share an id; the arrays are then unspecified and the next call
// must pass previous == 0. `scratch` is the caller's, so a warm call does not allocate.
[[nodiscard]] inline std::uint32_t update_draft_vocabulary_order(std::span<const std::uint32_t> ids,
    std::uint32_t previous, std::uint32_t rows, std::uint32_t* order, std::uint32_t* sorted,
    std::vector<std::uint32_t>& scratch) {
    if (!ids.empty() && ids.size() < rows) throw std::invalid_argument("device draft vocabulary is invalid");
    const auto distinct_from = [&](std::uint32_t first) {
        for (std::uint32_t i = first > 1U ? first : 1U; i < rows; ++i)
            if (sorted[i - 1U] == sorted[i]) throw std::invalid_argument("token distribution ids must be distinct");
    };
    bool append = !ids.empty() && previous != 0U && previous < rows;
    // The arrays describe the first `previous` entries of this list: sorted is strictly ascending by construction,
    // so order is a permutation of them exactly when every pair still matches.
    for (std::uint32_t i = 0; append && i < previous; ++i)
        append = order[i] < previous && sorted[i] == ids[order[i]];
    if (!append) {
        std::iota(order, order + rows, 0U);
        if (!ids.empty())
            std::sort(order, order + rows, [&](std::uint32_t x, std::uint32_t y) { return ids[x] < ids[y]; });
        for (std::uint32_t i = 0; i < rows; ++i) sorted[i] = ids.empty() ? order[i] : ids[order[i]];
        distinct_from(0U);
        return 0U;
    }
    scratch.resize(rows - previous);
    std::iota(scratch.begin(), scratch.end(), previous);
    std::sort(scratch.begin(), scratch.end(), [&](std::uint32_t x, std::uint32_t y) { return ids[x] < ids[y]; });
    // Merge from the top: old values move up only past new ones, so nothing is overwritten before it is read.
    std::uint32_t old = previous, out = rows;
    for (std::size_t fresh = scratch.size(); fresh != 0U;) {
        if (old != 0U && sorted[old - 1U] > ids[scratch[fresh - 1U]]) {
            --old; --out;
            order[out] = order[old]; sorted[out] = sorted[old];
        } else {
            --fresh; --out;
            order[out] = scratch[fresh]; sorted[out] = ids[scratch[fresh]];
        }
    }
    // out == old: the values below the smallest new id kept their places.
    distinct_from(out);
    return out;
}

} // namespace strix
