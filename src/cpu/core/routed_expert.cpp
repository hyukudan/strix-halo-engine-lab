// Host routed-expert executor: scalar oracle + persistent worker pool (see routed_expert.hpp for the contract).
#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS 1
#endif
#include "cpu/core/routed_expert.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "core/host_lane.hpp"
#include "strix/env_flags.hpp"
#if defined(__linux__)
#include <filesystem>
#include <fstream>
#endif
#include "cpu/core/backend.hpp"
#include "cpu/core/routed_expert_kernels.hpp"

#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define STRIX_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
#define STRIX_PAUSE() __builtin_ia32_pause()
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#define STRIX_PAUSE() __yield()
#elif defined(__aarch64__)
#define STRIX_PAUSE() __asm__ volatile("yield")
#else
#define STRIX_PAUSE() std::this_thread::yield()
#endif

namespace strix::cpu::expert {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i8 = std::int8_t;
using i32 = std::int32_t;

float f_of(u32 b) noexcept { float f; std::memcpy(&f, &b, 4); return f; }
u32 b_of(float f) noexcept { u32 b; std::memcpy(&b, &f, 4); return b; }
bool finite(float x) noexcept { return (b_of(x) & 0x7f800000U) != 0x7f800000U; }

constexpr u32 kGateItemOutputs = 32;  // phase 1 item = one 32-output group (= one h quantization group)
constexpr std::size_t kAlignment = 128;  // also separates independently written counters on wide cache lines

std::vector<u32> read_u32_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("routed_expert: missing table " + path);
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<u32> v(static_cast<std::size_t>(n) / 4);
    const bool ok = std::fread(v.data(), 4, v.size(), f) == v.size();
    std::fclose(f);
    if (!ok) throw std::runtime_error("routed_expert: short read " + path);
    return v;
}

// ---- scalar row kernels (the oracle; arithmetic = project_rows_kernel / down_rows_kernel) -------------------------------
unsigned factor(const u8* hd, unsigned group, bool minimum) noexcept {
    u32 y, z, w;
    std::memcpy(&y, hd + 4, 4); std::memcpy(&z, hd + 8, 4); std::memcpy(&w, hd + 12, 4);
    const unsigned shift = 8U * (group & 3U);
    const unsigned a = (y >> shift) & 255U, b = (z >> shift) & 255U, c = (w >> shift) & 255U;
    return group < 4U ? (minimum ? b : a) & 63U : minimum ? (c >> 4U) | ((b >> 6U) << 4U) : (c & 15U) | ((a >> 6U) << 4U);
}

template <bool Q5K>
void gate_row_scalar(const u8* wrow, u32 blocks, const RowA8* const* rows, u32 na, float* out) {
    constexpr u32 WB = Q5K ? 176 : 144, QS = Q5K ? 48 : 16;
    for (u32 a = 0; a < na; ++a) {
        const i8* codes = rows[a]->codes;
        const float* deltas = rows[a]->deltas;
        const i32* sums = rows[a]->sums;
        float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (u32 b = 0; b < blocks; ++b) {
            const u8* blk = wrow + static_cast<std::size_t>(b) * WB;
            u16 dh, dmh;
            std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const float d = detail::half_to_float(dh), dm = detail::half_to_float(dmh);
            float x[8];
            for (u32 j = 0; j < 8; ++j) {
                const u32 p = j >> 1, hi = j & 1;
                int dot = 0;
                for (u32 k = 0; k < 32; ++k) {
                    const u8 byte = blk[QS + 32 * p + k];
                    int q = hi ? (byte >> 4) : (byte & 15);
                    if (Q5K) q |= ((blk[16 + k] >> j) & 1) << 4;
                    dot += codes[256 * b + 32 * j + k] * q;
                }
                const float D = d * static_cast<float>(factor(blk, j, false));
                const float DM = dm * static_cast<float>(factor(blk, j, true));
                const float u = D * static_cast<float>(dot);
                const float v = DM * static_cast<float>(sums[8 * b + j]);
                const float t = u - v;
                x[j] = deltas[8 * b + j] * t;
            }
            for (u32 p = 0; p < 4; ++p) acc[p] = acc[p] + (x[2 * p] + x[2 * p + 1]);
        }
        const float s01 = acc[0] + acc[1], s23 = acc[2] + acc[3];
        out[a] = s01 + s23;
    }
}

template <bool Q51>
void down_row_scalar(const u8* wrow, u32 groups, const i8* const* codes, const float* const* deltas, const i32* const* sums,
                     u32 na, float* out) {
    constexpr u32 WB = Q51 ? 24 : 34;
    for (u32 a = 0; a < na; ++a) {
        float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (u32 g = 0; g < groups; ++g) {
            const u8* blk = wrow + static_cast<std::size_t>(g) * WB;
            u16 dh;
            std::memcpy(&dh, blk, 2);
            const float d = detail::half_to_float(dh);
            const i8* c = codes[a] + 32 * g;
            int dot = 0;
            float m = 0.0F;
            if (Q51) {
                u16 mh; u32 qh;
                std::memcpy(&mh, blk + 2, 2); std::memcpy(&qh, blk + 4, 4);
                m = detail::half_to_float(mh);
                for (u32 k = 0; k < 32; ++k) {
                    const u8 byte = blk[8 + (k & 15)];
                    const int q = (k < 16 ? (byte & 15) : (byte >> 4)) | static_cast<int>(((qh >> k) & 1U) << 4);
                    dot += c[k] * q;
                }
            } else {
                for (u32 k = 0; k < 32; ++k) dot += c[k] * static_cast<i8>(blk[2 + k]);
            }
            const float first = d * static_cast<float>(dot);
            float combined = first;
            if (Q51) combined = first + (m * static_cast<float>(sums[a][g]));
            acc[g % 4] = acc[g % 4] + (deltas[a][g] * combined);
        }
        const float s01 = acc[0] + acc[1], s23 = acc[2] + acc[3];
        out[a] = s01 + s23;
    }
}

// SwiGLU + quantize_a8 over one 32-output group. Returns false (writes nothing but the status decision) on non-finite.
bool swiglu_quantize(const Gfx1151Exp& exp, const float* g, const float* u, i8* codes, float* delta, i32* sum) {
    float hv[32];
    bool bad = false;
    for (u32 l = 0; l < 32; ++l) {
        const float ex = exp.expf(-g[l]);
        hv[l] = (g[l] / (1.0F + ex)) * u[l];
        bad |= !finite(g[l]) || !finite(u[l]) || !finite(hv[l]);
    }
    if (bad) return false;
    float x = 0.0F;
    for (u32 l = 0; l < 32; ++l) x = std::fmax(x, std::fabs(hv[l]));
    const bool tiny = x > 0.0F && x < 0x1p-119F;
    const float dl = x == 0.0F || tiny ? 1.0F : x / 127.0F;
    int s = 0;
    for (u32 l = 0; l < 32; ++l) {
        const float rounded = tiny ? 0.0F : std::nearbyint(hv[l] / dl);
        const int code = static_cast<int>(std::fmin(127.0F, std::fmax(-127.0F, rounded)));
        s += code;
        codes[l] = static_cast<i8>(code);
    }
    *delta = dl;
    *sum = s;
    return true;
}

void or_status(u32* status, u32 bits) {
    std::atomic_ref<u32>(*status).fetch_or(bits, std::memory_order_relaxed);
}

void validate_formats(const LayerWeights& weights) {
    if ((weights.gate_format != GateFormat::q4_k && weights.gate_format != GateFormat::q5_k) ||
        (weights.down_format != DownFormat::q5_1 && weights.down_format != DownFormat::q8_0))
        throw std::invalid_argument("unsupported routed-expert weight format");
}

unsigned gate_index(GateFormat format) { return format == GateFormat::q5_k ? 1U : 0U; }
unsigned down_index(DownFormat format) { return format == DownFormat::q8_0 ? 1U : 0U; }

void validate_job(const Job& j, std::vector<std::uint64_t>& destinations) {
    const auto& w = j.weights;
    validate_formats(w);
    const auto [hidden, ffn] = w.shape;
    if (!hidden || hidden % 256 || !ffn || ffn % 128)
        throw std::invalid_argument("routed-expert widths must be positive multiples of 256 and 128");
    if (!j.rows || !j.assignments || !j.rawdots || !j.status || !w.gate || !w.up || !w.down)
        throw std::invalid_argument("routed-expert job has a null operand");

    constexpr auto max_bytes = std::numeric_limits<std::size_t>::max();
    const auto gate_limit = max_bytes / ffn / (hidden / 256) / detail::kGateBlockBytes[gate_index(w.gate_format)];
    const auto down_limit = max_bytes / hidden / (ffn / 32) / detail::kDownBlockBytes[down_index(w.down_format)];
    const auto stride = j.rawdot_row_stride;
    destinations.clear();
    destinations.reserve(j.count);
    for (u32 a = 0; a < j.count; ++a) {
        const auto& as = j.assignments[a];
        const auto end = (std::uint64_t{as.slot} + 1U) * hidden;
        if (as.row >= j.row_count || as.expert >= j.expert_count || as.expert >= std::min(gate_limit, down_limit) ||
            end > stride || stride > max_bytes / sizeof(float) || as.row > (max_bytes / sizeof(float) - end) / stride)
            throw std::invalid_argument("routed-expert assignment outside the layer or output row");
        const auto& x = j.rows[as.row];
        if (!x.codes || !x.deltas || !x.sums) throw std::invalid_argument("routed-expert row has a null operand");
        destinations.push_back((std::uint64_t{as.row} << 32U) | as.slot);
    }
    if (!std::is_sorted(destinations.begin(), destinations.end()))
        std::sort(destinations.begin(), destinations.end());
    if (std::adjacent_find(destinations.begin(), destinations.end()) != destinations.end())
        throw std::invalid_argument("routed-expert duplicate output slot");
}

std::size_t gate_row_offset(const LayerWeights& w, u32 expert, u32 o) {
    const u32 blocks = w.shape.hidden / 256;
    return (static_cast<std::size_t>(expert) * w.shape.ffn + o) * blocks * detail::kGateBlockBytes[gate_index(w.gate_format)];
}
std::size_t down_row_offset(const LayerWeights& w, u32 expert, u32 o) {
    const u32 groups = w.shape.ffn / 32;
    return (static_cast<std::size_t>(expert) * w.shape.hidden + o) * groups * detail::kDownBlockBytes[down_index(w.down_format)];
}

}  // namespace

// ---- detail ----------------------------------------------------------------------------------------------------------
namespace detail {
float half_to_float(u16 h) noexcept {
    const u32 s = (h >> 15) & 1U, e = (h >> 10) & 31U, m = h & 1023U;
    if (e == 0) { const float v = std::ldexp(static_cast<float>(m), -24); return s ? -v : v; }
    if (e == 31) return f_of((s << 31) | 0x7f800000U | (m << 13));
    return f_of((s << 31) | ((e + 112U) << 23) | (m << 13));
}
const Kernels& scalar_kernels() noexcept {
    static const Kernels k = [] {
        Kernels t;
        t.name = "scalar";
        t.gate[0] = gate_row_scalar<false>; t.gate[1] = gate_row_scalar<true>;
        t.down[0] = down_row_scalar<true>;  t.down[1] = down_row_scalar<false>;
        return t;
    }();
    return k;
}

const Kernels* select_kernels(Kernel kernel) noexcept {
    if (kernel == Kernel::scalar) return &scalar_kernels();
    const bool automatic = kernel == Kernel::automatic;
#if defined(_M_X64) || defined(__x86_64__)
    const auto c = caps();
    if (c.avx2 && c.f16c) {
        if ((automatic || kernel == Kernel::avx512_vnni) && c.avx512f && c.avx512bw && c.avx512vnni)
            if (const auto* k = arch::avx512::vnni_kernels()) return k;
        if ((automatic || kernel == Kernel::avx_vnni) && c.avx_vnni)
            if (const auto* k = arch::avx2::vnni_kernels()) return k;
        if (automatic || kernel == Kernel::avx2) return arch::avx2::expert_kernels();
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const auto c = caps();
    if (c.neon) {
#if defined(STRIX_CPU_ARM_DOTPROD)
        if ((automatic || kernel == Kernel::dotprod) && c.dotprod) return arch::neon::dotprod_kernels();
#endif
        if (automatic || kernel == Kernel::neon) return arch::neon::expert_kernels();
    }
#endif
    return automatic ? &scalar_kernels() : nullptr;
}
}  // namespace detail

// ---- Gfx1151Exp probe table owner ------------------------------------------------------------------------------------
struct Gfx1151Exp::Data {
    std::vector<u32> bits, hard_in;
    std::vector<float> hard_out;
    numeric::gfx1151::Tables tables{};
};

Gfx1151Exp::Gfx1151Exp(const std::string& dir) : d_(std::make_unique<Data>()) {
    d_->bits = read_u32_file(dir + "/tbl_exp_pm.bin");
    // The shared view expects both signs' full bitmaps. Missing words in a short file mean no correction.
    constexpr std::size_t exp_bitmap_words = (2U * (25U << 23)) / 32U;
    if (d_->bits.size() < exp_bitmap_words) d_->bits.resize(exp_bitmap_words);

    const auto raw = read_u32_file(dir + "/hard_v_exp_f32.bin");
    const std::size_t n = raw.size() / 2;
    std::vector<std::pair<u32, u32>> v;
    for (std::size_t i = 0; i < n; ++i) {
        const u32 mag = raw[i] & 0x7fffffffU;
        if (mag >= (102U << 23) && mag < (127U << 23)) v.push_back({raw[i], raw[n + i]});
    }
    std::sort(v.begin(), v.end());
    for (auto& p : v) {
        if (!d_->hard_in.empty() && d_->hard_in.back() == p.first) continue;
        d_->hard_in.push_back(p.first);
        d_->hard_out.push_back(f_of(p.second));
    }
    d_->tables.exp_bits = d_->bits.data();
    d_->tables.exp_hard_in = d_->hard_in.data();
    d_->tables.exp_hard_out = d_->hard_out.data();
    d_->tables.exp_hard_n = static_cast<int>(d_->hard_in.size());
}
Gfx1151Exp::~Gfx1151Exp() = default;

float Gfx1151Exp::expf(float x) const noexcept {
    return numeric::gfx1151::amd_expf(d_->tables, x);
}

// ---- reference_run ---------------------------------------------------------------------------------------------------
void reference_run(const Job& job, const Gfx1151Exp& exp) {
    if (job.count == 0) return;
    const LayerWeights& w = job.weights;
    std::vector<std::uint64_t> destinations;
    validate_job(job, destinations);
    const u32 hidden = w.shape.hidden, ffn = w.shape.ffn, blocks = hidden / 256, groups = ffn / 32;
    const detail::Kernels& k = detail::scalar_kernels();
    std::vector<i8> hc(static_cast<std::size_t>(job.count) * ffn);
    std::vector<float> hd(static_cast<std::size_t>(job.count) * groups);
    std::vector<i32> hs(static_cast<std::size_t>(job.count) * groups);
    bool bad = false;
    for (u32 a = 0; a < job.count; ++a) {
        const Assignment& as = job.assignments[a];
        const RowA8* row = &job.rows[as.row];
        for (u32 grp = 0; grp < groups; ++grp) {
            float g[32], u[32];
            for (u32 l = 0; l < 32; ++l) {
                const u32 o = grp * 32 + l;
                k.gate[gate_index(w.gate_format)](w.gate + gate_row_offset(w, as.expert, o), blocks, &row, 1, &g[l]);
                k.gate[gate_index(w.gate_format)](w.up + gate_row_offset(w, as.expert, o), blocks, &row, 1, &u[l]);
            }
            if (!swiglu_quantize(exp, g, u, hc.data() + static_cast<std::size_t>(a) * ffn + grp * 32,
                                 hd.data() + static_cast<std::size_t>(a) * groups + grp,
                                 hs.data() + static_cast<std::size_t>(a) * groups + grp)) {
                bad = true;
                job.status[as.row] |= kNonfinite;
            }
        }
    }
    if (bad) return;
    for (u32 a = 0; a < job.count; ++a) {
        const Assignment& as = job.assignments[a];
        const i8* c = hc.data() + static_cast<std::size_t>(a) * ffn;
        const float* d = hd.data() + static_cast<std::size_t>(a) * groups;
        const i32* s = hs.data() + static_cast<std::size_t>(a) * groups;
        float* out = job.rawdots + static_cast<std::size_t>(as.row) * job.rawdot_row_stride + static_cast<std::size_t>(as.slot) * hidden;
        for (u32 o = 0; o < hidden; ++o)
            k.down[down_index(w.down_format)](w.down + down_row_offset(w, as.expert, o), groups, &c, &d, &s, 1, &out[o]);
    }
}

#if defined(__linux__)
namespace {

std::vector<std::vector<int>> expert_l3_domains() {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return {};

    std::vector<std::vector<int>> domains;
    cpu_set_t seen;
    CPU_ZERO(&seen);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &seen) || !CPU_ISSET(cpu, &allowed)) continue;
        const auto directory = std::filesystem::path{"/sys/devices/system/cpu"} /
                               ("cpu" + std::to_string(cpu)) / "cache";
        std::error_code error;
        auto entry = std::filesystem::directory_iterator(directory, error);
        for (const auto end = std::filesystem::directory_iterator{}; !error && entry != end; entry.increment(error)) {
            unsigned level = 0;
            if (!(std::ifstream(entry->path() / "level") >> level) || level != 3U) continue;
            std::string list;
            if (!(std::ifstream(entry->path() / "shared_cpu_list") >> list)) continue;
            std::vector<int> domain;
            try {
                domain = core::parse_core_list(list);
            } catch (const std::invalid_argument&) {
                continue;
            }
            std::erase_if(domain, [&](int member) {
                return member >= CPU_SETSIZE || !CPU_ISSET(member, &allowed) || CPU_ISSET(member, &seen);
            });
            if (std::find(domain.begin(), domain.end(), cpu) == domain.end()) continue;
            for (const int member : domain) CPU_SET(member, &seen);
            domains.push_back(std::move(domain));
            break;
        }
    }
    // Topology may be missing or incomplete in containers. Inherit affinity in that case.
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &allowed) && !CPU_ISSET(cpu, &seen)) return {};
    return domains;
}

std::vector<std::vector<int>> requested_expert_l3_domains(unsigned threads) {
    if (threads <= 1U || !strix::env_flag_default_off("STRIX_CPU_EXPERT_L3")) return {};
    return expert_l3_domains();
}

unsigned pin_expert_workers(std::vector<std::thread>& workers, const std::vector<std::vector<int>>& domains) {
    if (domains.size() < 2U) return 0U;
    unsigned pinned = 0U;
    for (std::size_t i = 0; i < workers.size(); ++i) {
        const auto& domain = domains[i % domains.size()];
        cpu_set_t set;
        CPU_ZERO(&set);
        for (const int member : domain) CPU_SET(member, &set);
        if (pthread_setaffinity_np(workers[i].native_handle(), sizeof(set), &set) == 0) ++pinned;
    }
    return pinned;
}

}  // namespace
#endif

// ---- Executor --------------------------------------------------------------------------------------------------------
#if defined(_MSC_VER)
#pragma warning(disable : 4324)  // cache-line aligned counters pad the struct on purpose
#endif
namespace {
// Retain capacity across jobs and align both the base and each assignment. A
// shorter verification window must not zero or reallocate a previous high-water mark.
template <class T>
struct ScratchRows {
    std::vector<T> buffer;
    std::size_t stride = 0;
    T* first = nullptr;

    void prepare(u32 count, u32 width) {
        constexpr std::size_t elements = kAlignment / sizeof(T);
        stride = (width + elements - 1) / elements * elements;
        if (count > (buffer.max_size() - elements) / stride) throw std::length_error("routed-expert scratch overflow");
        const auto size = count * stride;
        if (buffer.size() < size + elements) buffer.resize(size + elements);
        void* p = buffer.data();
        auto space = buffer.size() * sizeof(T);
        first = static_cast<T*>(std::align(kAlignment, size * sizeof(T), p, space));
    }

    T* operator[](u32 index) const noexcept { return first + index * stride; }
};
}  // namespace

struct Executor::Impl {
    unsigned nthreads = 1, l3_workers = 0;
    const Gfx1151Exp& exp;
    const detail::Kernels* kern = nullptr;
    std::vector<std::thread> workers;

    std::mutex m;
    std::condition_variable cv_wake, cv_idle;
    std::atomic<std::uint64_t> gen{0};
    const bool atomic_doorbell = strix::env_flag_default_off("STRIX_CPU_EXPERT_ATOMIC_DOORBELL");
    bool stop = false, job_active = false;
    unsigned inside = 0;

    // prepared job (read-only while participants run)
    const Job* job = nullptr;
    u32 hidden = 0, blocks = 0, groups = 0;
    detail::ClaimShape claims{};
    std::size_t n1 = 0, n2 = 0;
    std::vector<std::uint64_t> destinations;
    std::vector<u32> order, ex_id, ex_begin;                 // order: assignment indices grouped by expert
    std::vector<const RowA8*> row_ptr;                       // by order position
    std::vector<const i8*> c_ptr;
    std::vector<const float*> d_ptr;
    std::vector<const i32*> s_ptr;
    ScratchRows<i8> hcodes;
    ScratchRows<float> hdelta;
    ScratchRows<i32> hsum;
    alignas(kAlignment) std::atomic<std::size_t> next1{0};
    alignas(kAlignment) std::atomic<std::size_t> done1{0};
    alignas(kAlignment) std::atomic<std::size_t> next2{0};
    alignas(kAlignment) std::atomic<bool> bad{false};

    Impl(unsigned t, const Gfx1151Exp& e, Kernel kernel) : nthreads(t ? t : 1), exp(e), kern(detail::select_kernels(kernel)) {
        if (!kern) throw std::invalid_argument("routed-expert kernel unavailable on this host");
        // Read topology before starting joinable threads. A failure here can then unwind normally.
#if defined(__linux__)
        const auto domains = requested_expert_l3_domains(nthreads);
#endif
        try {
            for (unsigned i = 1; i < nthreads; ++i) workers.emplace_back([this] { worker(); });
        } catch (...) {
            stop_workers();
            throw;
        }
#if defined(__linux__)
        l3_workers = pin_expert_workers(workers, domains);
#endif
    }
    ~Impl() { stop_workers(); }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
            if (atomic_doorbell) gen.fetch_add(1, std::memory_order_release);
        }
        if (atomic_doorbell) gen.notify_all();
        else cv_wake.notify_all();
        for (auto& t : workers) t.join();
    }

    void worker() {
        std::uint64_t seen = 0;
        for (;;) {
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                if (gen.load(std::memory_order_acquire) != seen) { woke = true; break; }
                STRIX_PAUSE();
            }
            // Only the pool's CPU publisher notifies this word. GPU-produced
            // mapped doorbells still use the service thread's acquire polling.
            if (!woke && atomic_doorbell) gen.wait(seen, std::memory_order_acquire);
            std::unique_lock<std::mutex> lk(m);
            if (!woke && !atomic_doorbell)
                cv_wake.wait(lk, [&] { return stop || gen.load(std::memory_order_acquire) != seen; });
            if (stop) return;
            seen = gen.load(std::memory_order_acquire);
            if (!job_active) continue;
            ++inside;
            lk.unlock();
            participate();
            lk.lock();
            if (--inside == 0) cv_idle.notify_all();
        }
    }

    void prepare(const Job& j) {
        validate_job(j, destinations);
        job = &j;
        const auto shape = j.weights.shape;
        hidden = shape.hidden;
        blocks = hidden / 256;
        groups = shape.ffn / 32;
        const u32 n = j.count;
        order.resize(n); row_ptr.resize(n); c_ptr.resize(n); d_ptr.resize(n); s_ptr.resize(n);
        hcodes.prepare(n, shape.ffn);
        hdelta.prepare(n, groups);
        hsum.prepare(n, groups);
        ex_id.clear(); ex_begin.clear();
        ex_id.reserve(n);
        ex_begin.reserve(static_cast<std::size_t>(n) + 1);
        // Tie-break on original position to preserve assignment order without a stable-sort buffer.
        std::iota(order.begin(), order.end(), 0U);
        const auto before = [&](u32 x, u32 y) {
            const u32 a = j.assignments[x].expert, b = j.assignments[y].expert;
            return a == b ? x < y : a < b;
        };
        if (!std::is_sorted(order.begin(), order.end(), before)) std::sort(order.begin(), order.end(), before);
        for (u32 p = 0; p < n; ++p) {
            const auto& as = j.assignments[order[p]];
            if (ex_id.empty() || as.expert != ex_id.back()) {
                ex_id.push_back(as.expert);
                ex_begin.push_back(p);
            }
            row_ptr[p] = &j.rows[as.row];
            c_ptr[p] = hcodes[p];
            d_ptr[p] = hdelta[p];
            s_ptr[p] = hsum[p];
        }
        ex_begin.push_back(n);
        claims = detail::claim_shape(shape, static_cast<u32>(ex_id.size()), nthreads);
        n1 = ex_id.size() * groups;
        n2 = ex_id.size() * (hidden / claims.down_outputs);
        next1.store(0, std::memory_order_relaxed);
        done1.store(0, std::memory_order_relaxed);
        next2.store(0, std::memory_order_relaxed);
        bad.store(false, std::memory_order_relaxed);
    }

    void gate_item(std::size_t item) {
        const LayerWeights& w = job->weights;
        const auto e = item / groups;
        const u32 grp = static_cast<u32>(item % groups), expert = ex_id[e];
        const u32 begin = ex_begin[e], count = ex_begin[e + 1] - begin;
        const unsigned gf = gate_index(w.gate_format);
        float g[detail::kMaxAssign][kGateItemOutputs], u[detail::kMaxAssign][kGateItemOutputs];
        for (u32 c0 = 0; c0 < count; c0 += detail::kMaxAssign) {
            const u32 na = std::min(detail::kMaxAssign, count - c0), first = begin + c0;
            for (u32 l = 0; l < kGateItemOutputs; ++l) {
                const u32 o = grp * kGateItemOutputs + l;
                float tg[detail::kMaxAssign], tu[detail::kMaxAssign];
                kern->gate[gf](w.gate + gate_row_offset(w, expert, o), blocks, &row_ptr[first], na, tg);
                kern->gate[gf](w.up + gate_row_offset(w, expert, o), blocks, &row_ptr[first], na, tu);
                for (u32 a = 0; a < na; ++a) { g[a][l] = tg[a]; u[a][l] = tu[a]; }
            }
            for (u32 a = 0; a < na; ++a) {
                const u32 p = first + a;
                if (!swiglu_quantize(exp, g[a], u[a], hcodes[p] + grp * 32, hdelta[p] + grp, hsum[p] + grp)) {
                    bad.store(true, std::memory_order_relaxed);
                    or_status(job->status + job->assignments[order[p]].row, kNonfinite);
                }
            }
        }
    }

    void down_item(std::size_t item) {
        const LayerWeights& w = job->weights;
        const u32 per = hidden / claims.down_outputs;
        const auto e = item / per;
        const u32 o0 = static_cast<u32>(item % per) * claims.down_outputs, expert = ex_id[e];
        const u32 begin = ex_begin[e], count = ex_begin[e + 1] - begin;
        const unsigned df = down_index(w.down_format);
        for (u32 c0 = 0; c0 < count; c0 += detail::kMaxAssign) {
            const u32 na = std::min(detail::kMaxAssign, count - c0), first = begin + c0;
            for (u32 l = 0; l < claims.down_outputs; ++l) {
                const u32 o = o0 + l;
                float t[detail::kMaxAssign];
                kern->down[df](w.down + down_row_offset(w, expert, o), groups, &c_ptr[first], &d_ptr[first], &s_ptr[first], na, t);
                for (u32 a = 0; a < na; ++a) {
                    const Assignment& as = job->assignments[order[first + a]];
                    job->rawdots[static_cast<std::size_t>(as.row) * job->rawdot_row_stride + static_cast<std::size_t>(as.slot) * hidden + o] = t[a];
                }
            }
        }
    }

    void participate() {
        std::size_t completed = 0;
        for (;;) {
            if (next1.load(std::memory_order_relaxed) >= n1) break;
            const auto first = next1.fetch_add(claims.gate_groups, std::memory_order_relaxed);
            if (first >= n1) break;
            for (u32 g = 0; g < claims.gate_groups; ++g) gate_item(first + g);
            completed += claims.gate_groups;
        }
        // One release per active participant. All modifications are RMWs, so the acquire
        // of the final total observes every gate result, including any non-finite status.
        if (completed) done1.fetch_add(completed, std::memory_order_release);
        unsigned spins = 0;
        while (done1.load(std::memory_order_acquire) < n1) {
            STRIX_PAUSE();
            if (++spins > 20000) { std::this_thread::yield(); spins = 0; }
        }
        if (bad.load(std::memory_order_relaxed)) return;
        for (;;) {
            if (next2.load(std::memory_order_relaxed) >= n2) break;
            const auto i = next2.fetch_add(1, std::memory_order_relaxed);
            if (i >= n2) break;
            down_item(i);
        }
    }

    void run(const Job& j) {
        if (j.count == 0) return;
        prepare(j);
        if (workers.empty()) {
            for (std::size_t i = 0; i < n1; ++i) gate_item(i);
            if (!bad.load(std::memory_order_relaxed))
                for (std::size_t i = 0; i < n2; ++i) down_item(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m);
            job_active = true;
            gen.fetch_add(1, std::memory_order_release);
        }
        if (atomic_doorbell) gen.notify_all();
        else cv_wake.notify_all();
        participate();
        // Every down range has an owner (or the gate failed). The existing mutex
        // joins all owners and excludes late entrants, so no down counter is needed.
        std::unique_lock<std::mutex> lk(m);
        job_active = false;
        cv_idle.wait(lk, [&] { return inside == 0; });
    }
};

Executor::Executor(unsigned threads, const Gfx1151Exp& exp, bool allow_simd)
    : Executor(threads, exp, allow_simd ? Kernel::automatic : Kernel::scalar) {}
Executor::Executor(unsigned threads, const Gfx1151Exp& exp, Kernel kernel)
    : impl_(std::make_unique<Impl>(threads, exp, kernel)) {}
Executor::~Executor() = default;
void Executor::run(const Job& job) { impl_->run(job); }
void prefetch_gate_up(const LayerWeights& weights, std::uint32_t expert) noexcept {
    if (!weights.gate || !weights.up) return;
    // One cache line per output of the first tile. Touching a whole expert
    // here can displace the current job and compete with its resident copies.
    const auto lines = std::min(weights.shape.ffn, kGateItemOutputs);
    for (std::uint32_t output = 0; output < lines; ++output) {
        [[maybe_unused]] const auto offset = gate_row_offset(weights, expert, output);
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char*>(weights.gate + offset), _MM_HINT_T1);
        _mm_prefetch(reinterpret_cast<const char*>(weights.up + offset), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(weights.gate + offset, 0, 2);
        __builtin_prefetch(weights.up + offset, 0, 2);
#endif
    }
}

bool Executor::atomic_doorbell() const noexcept { return impl_->atomic_doorbell; }
unsigned Executor::l3_workers() const noexcept { return impl_->l3_workers; }
unsigned Executor::threads() const noexcept { return impl_->nthreads; }
const char* Executor::isa() const noexcept { return impl_->kern->name; }

}  // namespace strix::cpu::expert
