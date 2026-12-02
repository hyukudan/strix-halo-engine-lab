// No-model device check and bench of the R1 decode launch (microscaled_r1::launch) on Inkling-shaped experts
// (128 experts, top-8, hidden 2304, ffn 1152, NVFP4 and MXFP8):
//   check: for 1..8 rows under uniform, skewed and 100 %-collision routes (plus a failed row, an invalid id and
//          non-finite / subnormal inputs), every row of a rows launch equals a one-row launch of that row bit for bit;
//          then (own random stream, so the 1..8 digests stay comparable with older builds) 9..16 rows as ONE launch
//          (kMaxLaunchRows), each row equal to its one-row launch and the whole output equal to launch_rows' default
//          stream-ordered chunks of kMaxRows rows;
//   digest: one FNV-1a line per case over the output and activation words, so two builds of this file (two trees)
//           compare by diffing their digest lines;
//   bench (--bench): ms per launch (whole launch, gate_up only, down_combine only) at 1 / 2 / 4 / 8 .. 16 rows;
//          above kMaxRows also "chnk" (launch_rows' default chunks of kMaxRows rows, the incumbent cohort launch) and
//          "untl" (the old tail-ahead kernels in untiled start order). Each timed launch takes the next of 16
//          route sets, so consecutive launches read different experts.
//   --check-tail-rows checks just 8 and 9 rows in all three banks, including non-finites in the last live row.
//   --bench-verify-rows times 1 / 2 / 4 / 8 uniform rows without the digest suite.
//   --bench-grouped-decode times compact NVFP4 and MXFP8 at 8 / 32 / 64 rows.
// Exit 0 only when every check passes.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/microscaled_grouped_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

namespace {

namespace r1 = strix::moe_core::microscaled_r1;
namespace packed = strix::weight::microscaled;
using Expert = strix::moe_core::device_grouped::ExpertWeights;
using packed::MatrixFormat;

constexpr unsigned kExperts = 128U, kTopK = 8U, kHidden = 2304U, kFfn = 1152U, kRowsMax = r1::kMaxLaunchRows;
constexpr unsigned kSets = 16U;

#define CHECK_HIP(x)                                                                                    \
    do {                                                                                                \
        if (const hipError_t e = (x); e != hipSuccess) {                                                \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e));       \
            std::exit(2);                                                                               \
        }                                                                                               \
    } while (0)

__global__ void fill_bytes(std::uint8_t* out, std::size_t count, std::uint32_t seed, unsigned kind) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < count;
         i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 0x9E3779B1U ^ seed ^ static_cast<std::uint32_t>(i >> 32U);
        h ^= h >> 15U;
        h *= 0x85EBCA77U;
        h ^= h >> 13U;
        auto v = static_cast<std::uint8_t>(h);
        if (kind == 1U) v = static_cast<std::uint8_t>(0x28U + (h >> 8U) % 0x18U);  // NVFP4 E4M3 block scales
        if (kind == 2U && (v & 0x7FU) == 0x7FU) v ^= 1U;                             // MXFP8 E4M3 codes, no NaN
        if (kind == 3U) v = static_cast<std::uint8_t>(0x76U + (h >> 8U) % 8U);      // MXFP8 E8M0 block scales
        out[i] = v;
    }
}

struct Bank {
    MatrixFormat format;
    bool odd_scales = false;  // every block-scale plane starts one byte past its allocation (odd address)
    std::vector<void*> blocks;
    Expert* matrices{};
    double expert_bytes{};

    packed::PackedMatrix make(unsigned rows, unsigned columns, std::uint32_t seed) {
        const bool nv = format == MatrixFormat::nvfp4;
        const std::size_t codes = std::size_t{rows} * columns / (nv ? 2U : 1U);
        const std::size_t scales = std::size_t{rows} * columns / (nv ? 16U : 32U);
        std::uint8_t *c{}, *s{};
        CHECK_HIP(hipMalloc(&c, codes));
        CHECK_HIP(hipMalloc(&s, scales + (odd_scales ? 1U : 0U)));
        blocks.push_back(c);
        blocks.push_back(s);
        if (odd_scales) ++s;
        fill_bytes<<<1024, 256>>>(c, codes, seed, nv ? 0U : 2U);
        fill_bytes<<<256, 256>>>(s, scales, seed * 7U + 1U, nv ? 1U : 3U);
        CHECK_HIP(hipGetLastError());
        packed::PackedMatrix m{};
        m.codes = c;
        m.block_scales = s;
        m.rows = rows;
        m.columns = columns;
        m.outer_scale = nv ? 0.03125F : 1.0F;
        return m;
    }

    explicit Bank(MatrixFormat f, bool odd = false) : format(f), odd_scales(odd) {
        std::vector<Expert> host(kExperts);
        for (unsigned e = 0; e < kExperts; ++e) {
            host[e].gate_up = make(2U * kFfn, kHidden, 1000U + e);
            host[e].down = make(kHidden, kFfn, 5000U + e);
        }
        const bool nv = f == MatrixFormat::nvfp4;
        expert_bytes = (3.0 * kFfn * kHidden) * (nv ? 0.5 + 1.0 / 16.0 : 1.0 + 1.0 / 32.0);
        CHECK_HIP(hipMalloc(&matrices, sizeof(Expert) * kExperts));
        CHECK_HIP(hipMemcpy(matrices, host.data(), sizeof(Expert) * kExperts, hipMemcpyHostToDevice));
        CHECK_HIP(hipDeviceSynchronize());
    }
    Bank(const Bank&) = delete;
    Bank& operator=(const Bank&) = delete;
    ~Bank() {
        for (void* p : blocks) (void)hipFree(p);
        (void)hipFree(matrices);
    }
};

enum class Mode { uniform, skewed, collide };
const char* mode_name(Mode m) { return m == Mode::uniform ? "uniform" : m == Mode::skewed ? "skewed" : "collide"; }

std::vector<unsigned> make_ids(Mode mode, unsigned rows, std::mt19937& rng) {
    std::vector<unsigned> ids(std::size_t{rows} * kTopK);
    std::vector<double> popularity(kExperts);
    for (unsigned e = 0; e < kExperts; ++e) popularity[e] = mode == Mode::skewed ? 1.0 / (1.0 + e) : 1.0;
    for (unsigned row = 0; row < rows; ++row) {
        std::set<unsigned> chosen;
        if (mode == Mode::collide) {
            for (unsigned s = 0; s < kTopK; ++s) chosen.insert(17U * s + 3U);
        } else {
            std::discrete_distribution<unsigned> pick(popularity.begin(), popularity.end());
            while (chosen.size() < kTopK) chosen.insert((pick(rng) * 37U + 11U) % kExperts);
        }
        std::vector<unsigned> v(chosen.begin(), chosen.end());
        std::shuffle(v.begin(), v.end(), rng);
        std::copy(v.begin(), v.end(), ids.begin() + std::ptrdiff_t{row} * kTopK);
    }
    return ids;
}

struct Buffers {
    unsigned capacity;
    unsigned *ids{}, *failure{};
    float *weights{}, *input{}, *output{};
    std::uint16_t* activation{};
    explicit Buffers(unsigned rows = kRowsMax) : capacity(rows) {
        CHECK_HIP(hipMalloc(&ids, sizeof(unsigned) * kSets * capacity * kTopK));
        CHECK_HIP(hipMalloc(&failure, sizeof(unsigned) * capacity));
        CHECK_HIP(hipMalloc(&weights, sizeof(float) * capacity * kTopK));
        CHECK_HIP(hipMalloc(&input, sizeof(float) * capacity * kHidden));
        CHECK_HIP(hipMalloc(&output, sizeof(float) * capacity * kHidden));
        CHECK_HIP(hipMalloc(&activation, sizeof(std::uint16_t) * capacity * kTopK * kFfn));
    }
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    ~Buffers() {
        (void)hipFree(ids);
        (void)hipFree(failure);
        (void)hipFree(weights);
        (void)hipFree(input);
        (void)hipFree(output);
        (void)hipFree(activation);
    }
    // Rows [first, first + count) of the uploaded case, as a launch of `count` rows (set: route set for the bench).
    r1::Args args(const Expert* m, unsigned first = 0U, unsigned set = 0U) const {
        const r1::Args all{m,     ids + std::size_t{set} * capacity * kTopK, weights, failure, input, activation,
                           output, kExperts, kHidden, kFfn, 4.0F, 25.0F};
        return r1::rows_chunk<kTopK>(all, first);
    }
};

void upload_case(Buffers& b, const std::vector<unsigned>& ids, unsigned rows, std::mt19937& rng, int failed_row,
                 bool special) {
    std::uniform_real_distribution<float> x(-2.0F, 2.0F), w(0.01F, 0.3F);
    std::vector<float> input(std::size_t{rows} * kHidden), weights(std::size_t{rows} * kTopK);
    for (auto& v : input) v = x(rng);
    for (auto& v : weights) v = w(rng);
    if (special) {
        // Non-finite and subnormal inputs (the BF16 rounding's NaN, infinity and subnormal cases) in the last row.
        float* row = input.data() + std::size_t{rows - 1U} * kHidden;
        row[5] = std::numeric_limits<float>::quiet_NaN();
        row[700] = std::numeric_limits<float>::infinity();
        row[1500] = 1.0e-40F;
        row[2303] = -3.0e-39F;
        row[31] = 3.3895314e38F;  // rounds up to BF16 infinity
    }
    std::vector<unsigned> failure(rows, 0U);
    if (failed_row >= 0) failure[static_cast<unsigned>(failed_row)] = 1U;
    CHECK_HIP(hipMemcpy(b.ids, ids.data(), sizeof(unsigned) * ids.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(b.failure, failure.data(), sizeof(unsigned) * rows, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(b.weights, weights.data(), sizeof(float) * weights.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(b.input, input.data(), sizeof(float) * input.size(), hipMemcpyHostToDevice));
}

template <class T>
std::vector<T> fetch(const T* device, std::size_t count) {
    std::vector<T> host(count);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(host.data(), device, sizeof(T) * count, hipMemcpyDeviceToHost));
    return host;
}

void poison(Buffers& b) {
    CHECK_HIP(hipMemset(b.output, 0x7B, sizeof(float) * b.capacity * kHidden));
    CHECK_HIP(hipMemset(b.activation, 0x5A, sizeof(std::uint16_t) * b.capacity * kTopK * kFfn));
}

std::uint64_t fnv(std::uint64_t h, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 0x100000001B3ULL;
    return h;
}

// True when `count` elements of `data` from `first` still hold the poison byte.
template <class T>
bool untouched(const std::vector<T>& data, std::size_t first, std::size_t count, std::uint8_t poison_byte) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(data.data() + first);
    for (std::size_t i = 0; i < sizeof(T) * count; ++i) {
        if (p[i] != poison_byte) return false;
    }
    return true;
}

// One case: the rows launch, then each row alone (its activation lands at the scratch base). Prints the digest of the
// rows launch; returns false when a row's output or activation differs from its one-row launch.
template <MatrixFormat F>
bool run_case(const Bank& bank, Buffers& b, unsigned rows, Mode mode, unsigned variant, std::mt19937& rng,
              const char* name, std::uint64_t& all) {
    auto ids = make_ids(mode, rows, rng);
    const int failed = variant == 1U ? static_cast<int>(rows / 2U) : -1;
    if (variant == 2U) ids[std::size_t{rows - 1U} * kTopK + 3U] = kExperts + 1U;  // invalid id: row not stored
    upload_case(b, ids, rows, rng, failed, variant == 3U);
    poison(b);
    if (r1::launch<F, kTopK>(b.args(bank.matrices), nullptr, rows) != hipSuccess) return false;
    const unsigned guard_rows = rows < b.capacity ? 1U : 0U;
    constexpr std::size_t activation_words = kTopK * kFfn;
    const auto live_output = std::size_t{rows} * kHidden;
    const auto live_activation = std::size_t{rows} * activation_words;
    const auto out = fetch(b.output, live_output + guard_rows * kHidden);
    const auto act = fetch(b.activation, live_activation + guard_rows * activation_words);
    if (!untouched(out, live_output, guard_rows * kHidden, 0x7B) ||
        !untouched(act, live_activation, guard_rows * activation_words, 0x5A)) {
        std::fprintf(stderr, "%s FAIL rows %u mode %s variant %u: a store reached the row after the live batch\n",
                     name, rows, mode_name(mode), variant);
        return false;
    }
    if (rows > r1::kMaxRows) {
        // The incumbent cohort launch: stream-ordered chunks of kMaxRows rows (default scratch). Same output words.
        poison(b);
        if (r1::launch_rows<F, kTopK>(b.args(bank.matrices), nullptr, rows) != hipSuccess) return false;
        const auto chunked = fetch(b.output, live_output);
        if (std::memcmp(chunked.data(), out.data(), sizeof(float) * live_output) != 0) {
            std::fprintf(stderr, "%s FAIL rows %u mode %s variant %u: one launch differs from kMaxRows chunks\n", name,
                         rows, mode_name(mode), variant);
            return false;
        }
        poison(b);
        if (r1::launch_rows<F, kTopK>(b.args(bank.matrices), nullptr, rows, r1::kMaxLaunchRows) != hipSuccess)
            return false;
        const auto whole = fetch(b.output, live_output);
        if (std::memcmp(whole.data(), out.data(), sizeof(float) * live_output) != 0) {
            std::fprintf(stderr, "%s FAIL rows %u mode %s variant %u: launch_rows(scratch %u) differs\n", name, rows,
                         mode_name(mode), variant, r1::kMaxLaunchRows);
            return false;
        }
    }
    std::uint64_t h = fnv(0xCBF29CE484222325ULL, out.data(), sizeof(float) * live_output);
    h = fnv(h, act.data(), sizeof(std::uint16_t) * live_activation);
    all = fnv(all, &h, sizeof(h));
    std::printf("digest %s rows %u mode %-7s variant %u %016llx\n", name, rows, mode_name(mode), variant,
                static_cast<unsigned long long>(h));
    // Sentinels: the rows launch stores nothing for a failed row (output and activation) nor for an invalid id
    // (its row's output and its slot's activation).
    const std::size_t slice = kFfn;
    bool kept = true;
    if (failed >= 0) {
        const auto row = static_cast<std::size_t>(failed);
        kept = untouched(out, row * kHidden, kHidden, 0x7B) && untouched(act, row * kTopK * slice, kTopK * slice, 0x5A);
    }
    if (variant == 2U) {
        const std::size_t row = rows - 1U;
        kept = kept && untouched(out, row * kHidden, kHidden, 0x7B) &&
               untouched(act, (row * kTopK + 3U) * slice, slice, 0x5A);
    }
    if (!kept) {
        std::fprintf(stderr, "%s FAIL rows %u mode %s variant %u: a store reached a failed row or an invalid id\n",
                     name, rows, mode_name(mode), variant);
        return false;
    }
    if (rows == 1U && r1::detail::paired_down_selected()) {
        // Keep the exact same activations and check the incumbent combine explicitly.
        namespace d = r1::detail;
        CHECK_HIP(hipMemset(b.output, 0x7B, sizeof(float) * kHidden));
        d::down_combine<F, kTopK><<<r1::down_blocks(kHidden, d::kDownColumns), d::kThreads>>>(b.args(bank.matrices));
        CHECK_HIP(hipGetLastError());
        const auto incumbent = fetch(b.output, kHidden);
        if (std::memcmp(out.data(), incumbent.data(), sizeof(float) * kHidden) != 0) {
            std::fprintf(stderr, "%s FAIL paired down mode %s variant %u\n", name, mode_name(mode), variant);
            return false;
        }
    }
    for (unsigned row = 0; row < rows; ++row) {
        poison(b);
        if (r1::launch<F, kTopK>(b.args(bank.matrices, row), nullptr, 1U) != hipSuccess) return false;
        const auto one = fetch(b.output + std::size_t{row} * kHidden, kHidden);
        const auto one_act = fetch(b.activation, activation_words);
        const bool stored = failed != static_cast<int>(row) && !(variant == 2U && row == rows - 1U);
        const bool same_out = !stored || std::memcmp(one.data(), out.data() + std::size_t{row} * kHidden,
                                                     sizeof(float) * kHidden) == 0;
        const auto* batch_act = act.data() + std::size_t{row} * activation_words;
        const auto mismatch = std::mismatch(one_act.data(), one_act.data() + activation_words, batch_act);
        const bool same_act = failed == static_cast<int>(row) || mismatch.first == one_act.data() + activation_words;
        if (!same_out || !same_act) {
            std::fprintf(stderr, "%s FAIL rows %u mode %s variant %u row %u: %s differs from the one-row launch\n",
                         name, rows, mode_name(mode), variant, row, same_out ? "activation" : "output");
            if (!same_act) {
                const auto offset = static_cast<std::size_t>(mismatch.first - one_act.data());
                std::fprintf(stderr, "activation slot %zu column %zu: batch=%04x one=%04x\n",
                             offset / kFfn, offset % kFfn, static_cast<unsigned>(*mismatch.second),
                             static_cast<unsigned>(*mismatch.first));
            }
            return false;
        }
    }
    return true;
}

template <MatrixFormat F>
bool check(const Bank& bank, Buffers& b, std::mt19937& rng, const char* name, unsigned first_rows = 1U,
           unsigned last_rows = r1::kMaxRows) {
    unsigned cases = 0U;
    std::uint64_t all = 0xCBF29CE484222325ULL;
    for (unsigned rows = first_rows; rows <= last_rows; ++rows) {
        for (Mode mode : {Mode::uniform, Mode::skewed, Mode::collide}) {
            for (unsigned variant = 0; variant < 4U; ++variant) {
                if (!run_case<F>(bank, b, rows, mode, variant, rng, name, all)) return false;
                ++cases;
            }
        }
    }
    std::printf("check %s rows %u..%u: %u cases, every rows-launch row equals its one-row launch; all-case digest "
                "%016llx\n", name, first_rows, last_rows, cases, static_cast<unsigned long long>(all));
    return true;
}

// part 0: the whole launch; 1: gate_up only; 2: down_combine only (reads the activation already in place); 3: the
// whole launch through launch_rows' default chunks; 4: the old tail-ahead kernels in untiled start order. Returns the
// launch status of every kernel it submitted (the first failure), so a refused or failed launch never times as a
// fast one.
template <MatrixFormat F>
[[nodiscard]] hipError_t launch_part(const Bank& bank, const Buffers& b, unsigned rows, unsigned set, unsigned part) {
    const auto args = b.args(bank.matrices, 0U, set);
    if (part == 0U) return r1::launch<F, kTopK>(args, nullptr, rows);
    if (part == 3U) return r1::launch_rows<F, kTopK>(args, nullptr, rows);  // default scratch: chunks of kMaxRows rows
    namespace d = r1::detail;
    if (part == 4U) {  // Raw tail-ahead kernels for timing only.
        const auto order = r1::gate_up_rows_order<F>(kFfn, kHidden, rows, kTopK, d::kGateColumns, 0U);
        const auto down = r1::down_combine_grid(kHidden, rows, d::kDownColumns);
        d::gate_up_rows<F, kTopK><<<order.units * order.blocks, d::kThreads, r1::staged_input_bytes<F>(kHidden)>>>(
            args, order);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        d::down_combine_rows<F, kTopK><<<dim3(down.x, down.y), d::kThreads>>>(args);
        return hipGetLastError();
    }
    if (part == 1U) return d::enqueue_gate_up<F, kTopK>(args, nullptr, rows);
    return d::enqueue_down_combine<F, kTopK>(args, nullptr, rows);
}

// Read floor (bench only): every code and block-scale byte of the listed experts' gate_up (which 0) or down (which 1)
// matrix read once with 16-byte loads, four in flight per thread, and folded into a sink; one CTA row per expert with
// the R1 launch's CTA count per expert. It gives the byte rate a plain read of the same buffers reaches on the device.
__global__ __launch_bounds__(256) void read_floor(const Expert* matrices, const unsigned* experts, unsigned which,
                                                  std::size_t code_bytes, std::size_t scale_bytes, unsigned* sink) {
    using Quad = std::uint32_t __attribute__((ext_vector_type(4)));
    const auto& m = which == 0U ? matrices[experts[blockIdx.y]].gate_up : matrices[experts[blockIdx.y]].down;
    const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
    std::uint32_t acc = 0U;
    for (unsigned part = 0; part < 2U; ++part) {
        const auto* q = reinterpret_cast<const Quad*>(part == 0U ? m.codes : m.block_scales);
        const std::size_t n = (part == 0U ? code_bytes : scale_bytes) / sizeof(Quad);
        std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
        for (; i + 3U * stride < n; i += 4U * stride) {
            const Quad a = q[i], c = q[i + stride], d = q[i + 2U * stride], e = q[i + 3U * stride];
            const Quad x = a ^ c ^ d ^ e;
            acc ^= x.x ^ x.y ^ x.z ^ x.w;
        }
        for (; i < n; i += stride) {
            const Quad x = q[i];
            acc ^= x.x ^ x.y ^ x.z ^ x.w;
        }
    }
    if (acc == 0x9E3779B9U) atomicAdd(sink, 1U);
}

template <MatrixFormat F>
void bench(const Bank& bank, Buffers& b, std::mt19937& rng, const char* name, bool only_one_row = false,
           bool verify_smoke = false) {
    const unsigned rounds = verify_smoke ? 2U : 8U;
    constexpr bool kNv = F == MatrixFormat::nvfp4;
    hipEvent_t start, stop;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    unsigned *floor_ids{}, *sink{};
    CHECK_HIP(hipMalloc(&floor_ids, sizeof(unsigned) * kSets * kRowsMax * kTopK));
    CHECK_HIP(hipMalloc(&sink, sizeof(unsigned)));
    CHECK_HIP(hipMemset(sink, 0, sizeof(unsigned)));
    for (unsigned rows : {1U, 2U, 4U, 8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U}) {
        if (only_one_row && rows != 1U) continue;
        if (verify_smoke && rows > 8U) break;
        for (Mode mode : {Mode::uniform, Mode::skewed, Mode::collide}) {
            if (verify_smoke && mode != Mode::uniform) continue;
            if (rows == 1U && mode == Mode::skewed) continue;
            // Every row count of one launch above kMaxRows is measured on uniform routes; 12 and 16 on all three.
            if (rows > r1::kMaxRows && rows != 12U && rows != 16U && mode != Mode::uniform) continue;
            std::vector<unsigned> all(std::size_t{kSets} * kRowsMax * kTopK, 0U);
            double distinct = 0.0;
            std::vector<unsigned> unique_ids(std::size_t{kSets} * kRowsMax * kTopK, 0U), unique_count(kSets);
            for (unsigned s = 0; s < kSets; ++s) {
                const auto ids = make_ids(mode, rows, rng);
                std::copy(ids.begin(), ids.end(), all.begin() + std::ptrdiff_t{s} * kRowsMax * kTopK);
                const std::set<unsigned> unique(ids.begin(), ids.end());
                std::copy(unique.begin(), unique.end(), unique_ids.begin() + std::ptrdiff_t{s} * kRowsMax * kTopK);
                unique_count[s] = static_cast<unsigned>(unique.size());
                distinct += static_cast<double>(unique.size());
            }
            CHECK_HIP(hipMemcpy(floor_ids, unique_ids.data(), sizeof(unsigned) * unique_ids.size(),
                                hipMemcpyHostToDevice));
            distinct /= kSets;
            upload_case(b, make_ids(mode, rows, rng), rows, rng, -1, false);
            CHECK_HIP(hipMemcpy(b.ids, all.data(), sizeof(unsigned) * all.size(), hipMemcpyHostToDevice));
            for (unsigned part = 0; part < (rows > r1::kMaxRows ? 5U : 3U); ++part) {
                for (unsigned s = 0; s < kSets; ++s) CHECK_HIP(launch_part<F>(bank, b, rows, s, 0U));  // warm + activation
                CHECK_HIP(hipEventRecord(start, nullptr));
                for (unsigned i = 0; i < rounds * kSets; ++i) CHECK_HIP(launch_part<F>(bank, b, rows, i % kSets, part));
                CHECK_HIP(hipEventRecord(stop, nullptr));
                CHECK_HIP(hipEventSynchronize(stop));
                CHECK_HIP(hipGetLastError());
                float ms = 0.0F;
                CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
                const double per = static_cast<double>(ms) / (rounds * kSets);
                const double share = part == 1U ? 2.0 / 3.0 : part == 2U ? 1.0 / 3.0 : 1.0;
                const char* label = part == 0U ? "both" : part == 1U ? "gate" : part == 2U ? "down" : part == 3U ? "chnk"
                                                                                                                  : "untl";
                std::printf("bench %s rows %u mode %-7s %-4s %.4f ms/launch  assignments %u  distinct %.1f  "
                            "%.1f GB/s distinct  %.1f GB/s assignment\n",
                            name, rows, mode_name(mode), label, per,
                            rows * kTopK, distinct, distinct * bank.expert_bytes * share / (per * 1e6),
                            rows * kTopK * bank.expert_bytes * share / (per * 1e6));
            }
            for (unsigned which = 0; which < 2U; ++which) {
                const std::size_t rows_m = which == 0U ? 2U * kFfn : kHidden, cols_m = which == 0U ? kHidden : kFfn;
                const std::size_t code_bytes = rows_m * cols_m / (kNv ? 2U : 1U);
                const std::size_t scale_bytes = rows_m * cols_m / (kNv ? 16U : 32U);
                const unsigned blocks = which == 0U ? r1::gate_blocks(kFfn, r1::detail::kGateColumns)
                                                    : r1::down_blocks(kHidden, r1::detail::kDownColumns);
                const auto run = [&](unsigned s) {
                    const dim3 grid(blocks, unique_count[s]);
                    read_floor<<<grid, 256>>>(bank.matrices, floor_ids + std::size_t{s} * kRowsMax * kTopK, which,
                                              code_bytes, scale_bytes, sink);
                    CHECK_HIP(hipGetLastError());
                };
                for (unsigned s = 0; s < kSets; ++s) run(s);
                CHECK_HIP(hipEventRecord(start, nullptr));
                for (unsigned i = 0; i < rounds * kSets; ++i) run(i % kSets);
                CHECK_HIP(hipEventRecord(stop, nullptr));
                CHECK_HIP(hipEventSynchronize(stop));
                CHECK_HIP(hipGetLastError());
                float ms = 0.0F;
                CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
                const double per = static_cast<double>(ms) / (rounds * kSets);
                std::printf("bench %s rows %u mode %-7s %-4s %.4f ms/launch  assignments %u  distinct %.1f  "
                            "%.1f GB/s distinct  read floor\n",
                            name, rows, mode_name(mode), which == 0U ? "fgat" : "fdwn", per, rows * kTopK, distinct,
                            distinct * static_cast<double>(code_bytes + scale_bytes) / (per * 1e6));
            }
        }
    }
    CHECK_HIP(hipFree(floor_ids));
    CHECK_HIP(hipFree(sink));
    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
}

template <MatrixFormat Format>
void bench_grouped_decode(const Bank& bank, Buffers& b, const char* name) {
    namespace grouped = strix::moe_core::grouped_decode;
    constexpr unsigned repetitions = 4U;
    const auto plan_words = grouped::compact_tile_bytes(b.capacity, kTopK, kExperts) / sizeof(unsigned);
    const auto projection_words = std::size_t{b.capacity} * kTopK * kHidden / 2U;
    unsigned* plan = nullptr;
    float* projections = nullptr;
    CHECK_HIP(hipMalloc(&plan, plan_words * sizeof(unsigned)));
    CHECK_HIP(hipMalloc(&projections, projection_words * sizeof(float)));
    const r1::GroupedDecodeWorkspace workspace{std::size_t{b.capacity} * kTopK * kFfn,
        {plan, plan_words}, {projections, projection_words}};
    hipEvent_t start{}, stop{};
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));

    std::mt19937 rng(20261124U);
    for (unsigned rows : {8U, 32U, 64U}) {
        for (Mode mode : {Mode::uniform, Mode::skewed, Mode::collide}) {
            upload_case(b, make_ids(mode, rows, rng), rows, rng, -1, false);
            std::vector<unsigned> all(std::size_t{kSets} * b.capacity * kTopK);
            for (unsigned set = 0U; set < kSets; ++set) {
                const auto ids = make_ids(mode, rows, rng);
                std::copy(ids.begin(), ids.end(), all.begin() + std::ptrdiff_t{set} * b.capacity * kTopK);
            }
            CHECK_HIP(hipMemcpy(b.ids, all.data(), all.size() * sizeof(unsigned), hipMemcpyHostToDevice));
            const auto launch = [&](unsigned set) {
                const auto status = r1::try_launch_staged_grouped_decode<Format, kExperts, kTopK>(
                    b.args(bank.matrices, 0U, set), rows, workspace, nullptr);
                CHECK_HIP(status.value_or(hipErrorInvalidValue));
            };
            for (unsigned set = 0U; set < kSets; ++set) launch(set);
            CHECK_HIP(hipEventRecord(start, nullptr));
            for (unsigned i = 0U; i < repetitions * kSets; ++i) launch(i % kSets);
            CHECK_HIP(hipEventRecord(stop, nullptr));
            CHECK_HIP(hipEventSynchronize(stop));
            float ms = 0.0F;
            CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
            std::printf("bench compact %s rows %u mode %-7s %.4f ms/launch\n",
                        name, rows, mode_name(mode), static_cast<double>(ms) / (repetitions * kSets));
        }
    }
    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
    CHECK_HIP(hipFree(plan));
    CHECK_HIP(hipFree(projections));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench-grouped-decode") == 0) {
        Buffers b(64U);
        {
            const Bank nv(MatrixFormat::nvfp4);
            bench_grouped_decode<MatrixFormat::nvfp4>(nv, b, "nvfp4");
        }
        {
            const Bank mx(MatrixFormat::mxfp8);
            bench_grouped_decode<MatrixFormat::mxfp8>(mx, b, "mxfp8");
        }
        return 0;
    }
    const bool run_bench = argc > 1 && (std::strcmp(argv[1], "--bench") == 0 || std::strcmp(argv[1], "--bench-one-row") == 0);
    const bool one_row = argc > 1 && std::strcmp(argv[1], "--bench-one-row") == 0;
    std::printf("staged input bytes nvfp4 %u mxfp8 %u (hidden %u)\n", r1::staged_input_bytes<MatrixFormat::nvfp4>(kHidden),
                r1::staged_input_bytes<MatrixFormat::mxfp8>(kHidden), kHidden);
    // Publish a fixture table so the check covers tiled start order on a matching HIP device.
    // Other devices run the incumbent order.
    {
        strix::r1_rows_tiles::DeviceTable measured;
        measured.name = "microscaled-r1-bench";
        measured.arch = "gfx1151";
        measured.multiprocessors = 20U;
        measured.experts = kExperts;
        measured.hidden = kHidden;
        measured.intermediate = kFfn;
        measured.top_k = kTopK;
        measured.formats = strix::r1_rows_tiles::format_bit(MatrixFormat::nvfp4) |
                           strix::r1_rows_tiles::format_bit(MatrixFormat::mxfp8);
        measured.cache_bytes[4] = measured.cache_bytes[8] = std::uint64_t{24U} << 20U;
        for (unsigned rows = r1::kMaxRows + 1U; rows <= r1::kMaxLaunchRows; ++rows)
            measured.cache_bytes[rows] = std::uint64_t{24U} << 20U;  // candidate budget above kMaxRows (bench decides)
        int device = 0;
        if (hipGetDevice(&device) != hipSuccess ||
            !strix::r1_rows_tiles::publish({strix::r1_rows_tiles::Runtime::hip, device}, {measured})) {
            std::printf("FAIL publish the measured entry for HIP device %d\n", device);
            return 1;
        }
    }
    std::mt19937 rng(20261124U);
    Buffers b;
    if (argc > 1 && std::strcmp(argv[1], "--bench-verify-rows") == 0) {
        {
            const Bank nv(MatrixFormat::nvfp4);
            bench<MatrixFormat::nvfp4>(nv, b, rng, "nvfp4", false, true);
        }
        {
            const Bank mx(MatrixFormat::mxfp8);
            bench<MatrixFormat::mxfp8>(mx, b, rng, "mxfp8", false, true);
        }
        return 0;
    }
    const bool tail_only = argc > 1 && std::strcmp(argv[1], "--check-tail-rows") == 0;
    const unsigned first_rows = tail_only ? r1::kMaxRows : 1U;
    const unsigned last_rows = tail_only ? r1::kMaxRows + 1U : r1::kMaxRows;
    bool ok = true;
    {
        const Bank nv(MatrixFormat::nvfp4);
        ok = check<MatrixFormat::nvfp4>(nv, b, rng, "nvfp4", first_rows, last_rows) && ok;
        if (run_bench) bench<MatrixFormat::nvfp4>(nv, b, rng, "nvfp4", one_row);
    }
    {
        const Bank mx(MatrixFormat::mxfp8);
        ok = check<MatrixFormat::mxfp8>(mx, b, rng, "mxfp8", first_rows, last_rows) && ok;
        if (run_bench) bench<MatrixFormat::mxfp8>(mx, b, rng, "mxfp8", one_row);
    }
    {
        // NVFP4 scale planes at odd addresses: the same streamed arithmetic (digests equal the base build's).
        const Bank odd(MatrixFormat::nvfp4, true);
        ok = check<MatrixFormat::nvfp4>(odd, b, rng, "nvfp4odd", first_rows, last_rows) && ok;
    }
    if (!tail_only) {
        // One rows launch above kMaxRows (kMaxLaunchRows): its own random stream after the incumbent cases.
        std::mt19937 wide(20261124U + 16U);
        const Bank nv(MatrixFormat::nvfp4);
        ok = check<MatrixFormat::nvfp4>(nv, b, wide, "nvfp4", r1::kMaxRows + 1U, r1::kMaxLaunchRows) && ok;
        const Bank mx(MatrixFormat::mxfp8);
        ok = check<MatrixFormat::mxfp8>(mx, b, wide, "mxfp8", r1::kMaxRows + 1U, r1::kMaxLaunchRows) && ok;
    }
    std::printf("microscaled_r1_hip: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
