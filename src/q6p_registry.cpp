#include "strix/env_flags.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace strix::q6p {
namespace {
struct Registry {
    std::shared_mutex mutex;
    std::unordered_map<const void*, Tensor> tensors;
    std::map<std::uintptr_t, Tensor> ordered;
    std::atomic<std::uint64_t> hits{0};
};
Registry& registry() {
    static Registry instance;
    return instance;
}

// Encode one block into the existing row layout. Codes here are biased by 32.
void pack_block(unsigned char* row, BlockOffsets o, const unsigned char (&c)[32], std::uint16_t scale) {
    for (unsigned k = 0; k < 4U; ++k)
        for (unsigned i = 0; i < 4U; ++i)
            row[o.qs + 4U * k + i] = static_cast<unsigned char>((c[8U * k + i] & 15U) | (c[8U * k + 4U + i] & 15U) << 4U);
    for (unsigned j = 0; j < 2U; ++j)
        for (unsigned i = 0; i < 4U; ++i) {
            unsigned v = 0;
            for (unsigned f = 0; f < 4U; ++f) v |= (static_cast<unsigned>(c[16U * j + 4U * f + i]) >> 4U) << (2U * f);
            row[o.qh + 4U * j + i] = static_cast<unsigned char>(v);
        }
    row[o.d] = static_cast<unsigned char>(scale & 255U);
    row[o.d + 1U] = static_cast<unsigned char>(scale >> 8U);
}

std::uint16_t read_scale(const unsigned char* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<unsigned>(p[1]) << 8U));
}
}  // namespace

void register_tensor(const void* original_address, const Tensor& tensor) {
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    r.tensors[original_address] = tensor;
    r.ordered[reinterpret_cast<std::uintptr_t>(original_address)] = tensor;
}

void unregister_tensor(const void* original_address, const unsigned char* copy_address) noexcept {
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it != r.tensors.end() && it->second.base == copy_address) {
        r.tensors.erase(it);
        r.ordered.erase(reinterpret_cast<std::uintptr_t>(original_address));
    }
}

void clear() noexcept {
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    r.tensors.clear();
    r.ordered.clear();
}

const Tensor* find(const void* original_address) noexcept {
    if (!kernels_enabled()) return nullptr;
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it == r.tensors.end() || (it->second.lossy && iu4::suspended())) return nullptr;
    r.hits.fetch_add(1U, std::memory_order_relaxed);
    return &it->second;
}

std::optional<Tensor> find_q6p32_slice(const void* address, std::uint32_t rows, std::uint32_t cols,
                                       bool count_hit) noexcept {
    if (!kernels_enabled() || address == nullptr || rows == 0U || cols == 0U || (cols % 32U) != 0U)
        return std::nullopt;
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    if (const auto exact = r.tensors.find(address); exact != r.tensors.end()) {
        const auto& t = exact->second;
        if (t.kind != Kind::q6p32 || t.cols != cols || rows > t.rows || (t.lossy && iu4::suspended()))
            return std::nullopt;
        if (count_hit) r.hits.fetch_add(1U, std::memory_order_relaxed);
        return Tensor{t.base, rows, cols, t.kind, t.lossy, t.replace_decode_windows};
    }
    const auto addr_u = reinterpret_cast<std::uintptr_t>(address);
    auto it = r.ordered.upper_bound(addr_u);
    if (it == r.ordered.begin()) return std::nullopt;
    --it;
    const auto& t = it->second;
    if (t.kind != Kind::q6p32 || t.cols != cols || (t.lossy && iu4::suspended())) return std::nullopt;
    const std::uint64_t q8_row_bytes = (std::uint64_t{cols} / 32U) * 34U;
    const std::uint64_t offset = static_cast<std::uint64_t>(addr_u - it->first);
    if ((offset % q8_row_bytes) != 0U) return std::nullopt;
    const std::uint64_t row0 = offset / q8_row_bytes;
    if (row0 > t.rows || rows > t.rows - row0) return std::nullopt;
    if (count_hit) r.hits.fetch_add(1U, std::memory_order_relaxed);
    return Tensor{t.base + q6p32_bytes(row0, cols), rows, cols, t.kind, t.lossy, t.replace_decode_windows};
}

bool registered(const void* original_address) noexcept {
    if (!kernels_enabled()) return false;
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    return it != r.tensors.end() && !(it->second.lossy && iu4::suspended());
}

bool decode_window_copies(const void* const* original_addresses, unsigned count) noexcept {
    if (count == 0U || !kernels_enabled() || iu4::suspended()) return false;
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    for (unsigned i = 0; i < count; ++i) {
        const auto it = r.tensors.find(original_addresses[i]);
        if (it == r.tensors.end() || !it->second.lossy || !it->second.replace_decode_windows) return false;
    }
    return true;
}

std::uint64_t hits() noexcept { return registry().hits.load(std::memory_order_relaxed); }

bool kernels_enabled() noexcept {
    static const bool enabled = strix::envcfg::flag("STRIX_Q6P", true);
    return enabled;
}

std::uint64_t registered_count() noexcept {
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    return r.tensors.size();
}

std::uint64_t q8_copy_count() noexcept {
    auto& r = registry();
    const std::shared_lock lock(r.mutex);
    std::uint64_t n = 0;
    for (const auto& entry : r.tensors) n += entry.second.kind != Kind::bf16 ? 1U : 0U;
    return n;
}

namespace {
std::atomic<bool> derived_admitted{false};
unsigned char derived_identity[32]{};
}  // namespace
void admit_derived_content(const unsigned char (&identity)[32]) noexcept {
    std::memcpy(derived_identity, identity, 32U);
    derived_admitted.store(true, std::memory_order_release);
}
bool derived_content_admitted(const unsigned char* identity) noexcept {
    return derived_admitted.load(std::memory_order_acquire) && std::memcmp(derived_identity, identity, 32U) == 0;
}

bool to_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out) {
    const std::uint64_t blocks = cols / 32U, row_bytes = blocks * 26U;
    for (std::uint64_t r = 0; r < rows; ++r)
        for (std::uint64_t b = 0; b < blocks; ++b) {
            const unsigned char* block = q8 + (r * blocks + b) * 34U;
            unsigned char c[32];
            for (unsigned e = 0; e < 32U; ++e) {
                const int q = static_cast<signed char>(block[2U + e]);
                if (q < -32 || q > 31) return false;
                c[e] = static_cast<unsigned char>(q + 32);
            }
            pack_block(out + r * row_bytes, block_offsets(cols, b), c, read_scale(block));
        }
    return true;
}

void to_q8_0(const unsigned char* q6, std::uint64_t rows, std::uint64_t cols, unsigned char* out) {
    const std::uint64_t blocks = cols / 32U, row_bytes = blocks * 26U;
    for (std::uint64_t r = 0; r < rows; ++r)
        for (std::uint64_t b = 0; b < blocks; ++b) {
            const auto o = block_offsets(cols, b);
            const unsigned char* row = q6 + r * row_bytes;
            unsigned char* block = out + (r * blocks + b) * 34U;
            block[0] = row[o.d];
            block[1] = row[o.d + 1U];
            for (unsigned e = 0; e < 32U; ++e) {
                const unsigned k = e / 8U, i = e % 4U, upper = (e % 8U) >= 4U ? 4U : 0U;
                const unsigned lo = (row[o.qs + 4U * k + i] >> upper) & 0x0fU;
                const unsigned hi = (row[o.qh + 4U * (e / 16U) + i] >> (2U * ((e % 16U) / 4U))) & 3U;
                block[2U + e] = static_cast<unsigned char>(static_cast<signed char>(static_cast<int>(lo | hi << 4U) - 32));
            }
        }
}

namespace {
namespace fb = ::strix::numeric::f16_bits;

struct QuantizedBlock {
    unsigned char codes[32]{};
    std::uint16_t scale = 0U;
    double error = std::numeric_limits<double>::infinity();
};

QuantizedBlock search_block(const double (&values)[32], double peak, bool allow_min_scale) {
    QuantizedBlock best;
    for (const double step : requant_steps) {
        auto scale = fb::f32_to_f16_bits(static_cast<float>(peak / step));
        if (allow_min_scale && scale == 0U) scale = 1U;  // BF16 values can be smaller than an FP16 subnormal.
        const double d = static_cast<double>(fb::f16_bits_to_f32(scale));
        if (d == 0.0 || !std::isfinite(d)) continue;
        QuantizedBlock trial;
        trial.scale = scale;
        trial.error = 0.0;
        for (unsigned e = 0; e < 32U; ++e) {
            const auto code = std::lround(std::clamp(values[e] / d, -32.0, 31.0));
            trial.codes[e] = static_cast<unsigned char>(code + 32L);
            const double diff = values[e] - d * static_cast<double>(code);
            trial.error += diff * diff;
        }
        if (trial.error < best.error) best = trial;
    }
    return best;
}

constexpr unsigned kPackRows = 64U;

// Each worker owns disjoint rows. Q8_0 statistics are reduced in chunk order.
template <class Work>
void pack_chunks(std::uint64_t chunks, unsigned threads, Work pack) {
    if (threads == 0U) threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, chunks));
    if (threads <= 1U) {
        for (std::uint64_t chunk = 0; chunk < chunks; ++chunk) pack(chunk);
        return;
    }

    std::atomic<std::uint64_t> next{0};
    std::vector<std::jthread> pool;
    pool.reserve(threads - 1U);
    const auto work = [&] {
        for (std::uint64_t chunk = next++; chunk < chunks; chunk = next++) pack(chunk);
    };
    for (unsigned i = 1U; i < threads; ++i) pool.emplace_back(work);
    work();
}
}  // namespace

RequantStats requantize_q8_0_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out,
                                   unsigned threads) {
    if (cols % 32U != 0U) throw std::invalid_argument("q6p requantize: width is not a multiple of 32");
    if (rows == 0U || cols == 0U) return {};
    const auto blocks = cols / 32U, chunks = 1U + (rows - 1U) / kPackRows;
    const auto row_bytes = blocks * 26U;
    std::vector<RequantStats> parts(chunks);
    pack_chunks(chunks, threads, [&](std::uint64_t chunk) {
        auto& stats = parts[chunk];
        const auto first = chunk * kPackRows, end = first + std::min<std::uint64_t>(kPackRows, rows - first);
        for (auto row = first; row < end; ++row) {
            for (std::uint64_t block = 0; block < blocks; ++block) {
                const auto* in = q8 + (row * blocks + block) * 34U;
                const auto scale = read_scale(in);
                const double d = static_cast<double>(fb::f16_bits_to_f32(scale));
                unsigned char codes[32]{};
                int amax = 0;
                bool fits = true;
                double values[32], energy = 0.0;
                for (unsigned e = 0; e < 32U; ++e) {
                    const int code = static_cast<signed char>(in[2U + e]);
                    fits = fits && code >= -32 && code <= 31;
                    amax = std::max(amax, std::abs(code));
                    codes[e] = static_cast<unsigned char>(code + 32);
                    values[e] = d * code;
                    const auto square = values[e] * values[e];
                    stats.energy += square;
                    energy += square;
                }
                ++stats.blocks;
                auto* dest = out + row * row_bytes;
                const auto offset = block_offsets(cols, block);
                if (fits) {
                    ++stats.exact_blocks;
                    pack_block(dest, offset, codes, scale);
                    continue;
                }
                const auto best = search_block(values, d * amax, false);
                if (std::isfinite(best.error)) {
                    pack_block(dest, offset, best.codes, best.scale);
                    stats.error += best.error;
                } else {
                    std::fill_n(codes, 32U, static_cast<unsigned char>(32U));
                    pack_block(dest, offset, codes, scale);
                    stats.error += energy;
                }
            }
        }
    });
    RequantStats total;
    for (const auto& part : parts) {
        total.blocks += part.blocks;
        total.exact_blocks += part.exact_blocks;
        total.error += part.error;
        total.energy += part.energy;
    }
    return total;
}

bool quantize_bf16_q6p32(std::span<const std::uint16_t> bf16, std::size_t rows, std::size_t cols,
                         std::span<unsigned char> out, unsigned threads) {
    if (rows == 0U || cols == 0U || cols % 32U != 0U || rows > bf16.size() / cols ||
        rows > out.size() / (cols / 32U * 26U)) return false;
    std::atomic<bool> valid{true};
    const auto row_bytes = cols / 32U * 26U;
    pack_chunks(1U + (rows - 1U) / kPackRows, threads, [&](std::uint64_t chunk) {
        const auto first = static_cast<std::size_t>(chunk) * kPackRows;
        const auto end = first + std::min<std::size_t>(kPackRows, rows - first);
        for (auto row = first; row < end; ++row) {
            for (std::size_t block = 0; block < cols / 32U; ++block) {
                double values[32], peak = 0.0;
                for (unsigned e = 0; e < 32U; ++e) {
                    values[e] = numeric::bf16_bits::bf16_to_float(bf16[row * cols + block * 32U + e]);
                    if (!std::isfinite(values[e])) {
                        valid.store(false, std::memory_order_relaxed);
                        return;
                    }
                    peak = std::max(peak, std::abs(values[e]));
                }
                auto* dest = out.data() + row * row_bytes;
                const auto offset = block_offsets(cols, block);
                if (peak == 0.0) {
                    unsigned char zeros[32];
                    std::fill_n(zeros, 32U, static_cast<unsigned char>(32U));
                    pack_block(dest, offset, zeros, 0U);
                    continue;
                }
                const auto best = search_block(values, peak, true);
                if (!std::isfinite(best.error)) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
                pack_block(dest, offset, best.codes, best.scale);
            }
        }
    });
    return valid.load(std::memory_order_relaxed);
}

namespace {
// The Q6P32 grid as a codec of the shared calibrated row coder: one 32-element group per block, FP16 scale, signed
// linear codes in [-32, 31]; pack writes the Q8_0-form block (scale + 32 int8 codes) that to_q6p32 converts.
struct Q6P32Codec {
    static constexpr std::size_t elements = 32U, group = 32U, groups = 1U, bytes = 34U;
    struct State {
        std::uint16_t bits = 0;
        double s = 0.0;
    };
    static int clamp_code(double x) { return static_cast<int>(std::clamp(std::lround(x), -32L, 31L)); }
    weight::lowbit::EncodeStatus::Code begin(const float* w, const float* importance, State& st) const {
        namespace fb = ::strix::numeric::f16_bits;
        double amax = 0.0;
        for (std::size_t j = 0; j < group; ++j) amax = std::max(amax, std::fabs(static_cast<double>(w[j])));
        st = {};
        if (amax == 0.0) return weight::lowbit::EncodeStatus::ok;  // zero scale: every code 0, value 0
        double best = 0.0;
        bool found = false;
        for (const double k : requant_steps) {
            const std::uint16_t bits = fb::f32_to_f16_bits(static_cast<float>(amax / k));
            const double s = static_cast<double>(fb::f16_bits_to_f32(bits));
            if (s == 0.0 || !std::isfinite(s)) continue;
            double error = 0.0;
            for (std::size_t j = 0; j < group; ++j) {
                const double diff = static_cast<double>(w[j]) - s * clamp_code(static_cast<double>(w[j]) / s);
                error += (importance ? static_cast<double>(importance[j]) : 1.0) * diff * diff;
            }
            if (!found || error < best) {  // first candidate wins ties
                found = true;
                best = error;
                st.bits = bits;
                st.s = s;
            }
        }
        return found ? weight::lowbit::EncodeStatus::ok : weight::lowbit::EncodeStatus::scale_overflow;
    }
    int code(float w, const State& st) const { return st.s > 0.0 ? clamp_code(static_cast<double>(w) / st.s) : 0; }
    float value(int c, const State& st) const { return static_cast<float>(st.s) * static_cast<float>(c); }
    void pack(const int* q, const State* st, std::uint8_t* out) const {
        std::memcpy(out, &st[0].bits, 2U);
        for (std::size_t e = 0; e < elements; ++e) out[2U + e] = static_cast<std::uint8_t>(static_cast<signed char>(q[e]));
    }
};
}  // namespace

RequantStats requantize_q8_0_q6p32(const unsigned char* q8, std::uint64_t rows, std::uint64_t cols, unsigned char* out,
                                   const Q6P32Calibration& calibration, unsigned threads) {
    namespace fb = ::strix::numeric::f16_bits;
    if (cols % 32U != 0U) throw std::invalid_argument("q6p requantize: width is not a multiple of 32");
    if (calibration.factor == nullptr) throw std::invalid_argument("q6p calibrated requantize: no inverse-Hessian factor");
    if (threads == 0U) threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    const std::uint64_t blocks = cols / 32U;
    std::vector<float> w(static_cast<std::size_t>(rows * cols));
    RequantStats stats;
    for (std::uint64_t b = 0; b < rows * blocks; ++b) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, q8 + b * 34U, 2U);
        const float d = fb::f16_bits_to_f32(bits);
        for (unsigned e = 0; e < 32U; ++e) {
            const float v = d * static_cast<float>(static_cast<signed char>(q8[b * 34U + 2U + e]));
            w[b * 32U + e] = v;
            stats.energy += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    stats.blocks = rows * blocks;
    std::vector<unsigned char> coded(static_cast<std::size_t>(rows * blocks * 34U));
    weight::lowbit::gptq::Options opt;
    opt.importance = calibration.importance;
    opt.factor = calibration.factor;
    opt.dead = calibration.dead;
    opt.threads = threads;
    if (!weight::lowbit::gptq::encode_rows_with(Q6P32Codec{}, w.data(), rows, cols, coded.data(), opt))
        throw std::invalid_argument("q6p calibrated requantize: non-finite input, factor or scale");
    for (std::uint64_t b = 0; b < rows * blocks; ++b) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, coded.data() + b * 34U, 2U);
        const double s = static_cast<double>(fb::f16_bits_to_f32(bits));
        for (unsigned e = 0; e < 32U; ++e) {
            const double diff = static_cast<double>(w[b * 32U + e]) -
                                s * static_cast<double>(static_cast<signed char>(coded[b * 34U + 2U + e]));
            stats.error += diff * diff;
        }
    }
    if (!to_q6p32(coded.data(), rows, cols, out)) throw std::logic_error("q6p calibrated requantize: a code left [-32, 31]");
    return stats;
}

namespace iu4 {
namespace {
struct Registry {
    std::shared_mutex mutex;
    std::unordered_map<const void*, std::shared_ptr<const Tensor>> tensors;
    std::atomic<std::uint64_t> count{0}, tiled_count{0}, hits{0};
};
Registry& registry() {
    static Registry instance;
    return instance;
}
}  // namespace
void register_tensor(const void* original_address, const Tensor& tensor) {
    if (!tensor.backing) throw std::invalid_argument("onfly INT4 registration requires a backing lease");
    auto snapshot = std::make_shared<const Tensor>(tensor);
    auto& r = registry();
    {
        const std::unique_lock lock(r.mutex);
        r.tensors[original_address].swap(snapshot);
        const bool old_tiled = snapshot && rows_layout(snapshot->layout);
        const bool new_tiled = rows_layout(tensor.layout);
        if (new_tiled && !old_tiled) r.tiled_count.fetch_add(1U, std::memory_order_release);
        if (old_tiled && !new_tiled) r.tiled_count.fetch_sub(1U, std::memory_order_release);
        r.count.store(r.tensors.size(), std::memory_order_release);
    } // Release retired backing outside the registry lock.
}
void unregister_tensor(const void* original_address, const unsigned char* copy_address) noexcept {
    std::shared_ptr<const Tensor> retired;
    auto& r = registry();
    const std::unique_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it != r.tensors.end() && it->second->base == copy_address) {
        retired = std::move(it->second);
        if (rows_layout(retired->layout)) r.tiled_count.fetch_sub(1U, std::memory_order_release);
        r.tensors.erase(it);
    }
    r.count.store(r.tensors.size(), std::memory_order_release);
}
std::shared_ptr<const Tensor> find(const void* original_address, Layout layout) noexcept {
    auto& r = registry();
    if (!r.count.load(std::memory_order_acquire)) return nullptr;
    const std::shared_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it == r.tensors.end() || it->second->layout != layout) return nullptr;
    r.hits.fetch_add(1U, std::memory_order_relaxed);
    return it->second;
}
std::shared_ptr<const Tensor> find_q4_g64(const void* original_address, std::uint32_t rows, std::uint32_t cols) noexcept {
    if (suspended() || tap_active()) return nullptr;
    auto tensor = find(original_address, Layout::q4_g64);
    if (tensor && tensor->rows == rows && tensor->cols == cols) return tensor;
    return nullptr;
}
std::shared_ptr<const Tensor> find_q4_g64_h256(const void* original_address, std::uint32_t rows, std::uint32_t cols,
    std::uint32_t experts) noexcept {
    if (suspended() || tap_active()) return nullptr;
    auto tensor = find(original_address, Layout::q4_g64_h256);
    if (tensor && tensor->rows == rows && tensor->cols == cols && tensor->experts == experts) return tensor;
    return nullptr;
}
std::shared_ptr<const Tensor> find_rows(const void* original_address) noexcept {
    auto& r = registry();
    if (!r.count.load(std::memory_order_acquire)) return nullptr;
    const std::shared_lock lock(r.mutex);
    const auto it = r.tensors.find(original_address);
    if (it == r.tensors.end() || !rows_layout(it->second->layout)) return nullptr;
    r.hits.fetch_add(1U, std::memory_order_relaxed);
    return it->second;
}
bool rows_copy_current(const void* original_address, const unsigned char* copy_base) noexcept {
    const auto t = find_rows(original_address);
    return t && t->base == copy_base;
}
std::uint64_t count() noexcept { return registry().count.load(std::memory_order_acquire); }
std::uint64_t tiled_count() noexcept { return registry().tiled_count.load(std::memory_order_acquire); }
std::uint64_t hits() noexcept { return registry().hits.load(std::memory_order_relaxed); }

namespace {
struct Tap {
    std::mutex mutex;
    std::atomic<bool> active{false};
    std::string dir;
    std::unordered_map<const void*, std::uint32_t> ids;
    std::map<std::uint32_t, std::FILE*> files;
    std::FILE* index = nullptr;
    std::FILE* sites = nullptr;
};
Tap& tap() {
    static Tap instance;
    return instance;
}
std::FILE* open_or_throw(const std::string& path, const char* mode) {
    std::FILE* f = std::fopen(path.c_str(), mode);
    if (!f) throw std::runtime_error("IU4 calibration tap: cannot open " + path);
    return f;
}
}  // namespace
void tap_open(const std::string& dir) {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    if (t.active.load()) throw std::invalid_argument("IU4 calibration tap already open");
    std::filesystem::create_directories(dir);
    if (std::filesystem::exists(std::filesystem::path(dir) / "index.tsv"))
        throw std::invalid_argument("IU4 calibration tap: " + dir + " already holds a capture (use a new directory)");
    t.dir = dir;
    t.index = open_or_throw(dir + "/index.tsv", "w");
    t.sites = open_or_throw(dir + "/sites.tsv", "w");
    t.active.store(true, std::memory_order_release);
}
bool tap_active() noexcept { return tap().active.load(std::memory_order_acquire); }
std::uint32_t tap_name(const void* original_address, std::string_view name, std::uint32_t outputs, std::uint32_t inputs) {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    if (!t.active.load()) return kNoTap;
    const auto id = static_cast<std::uint32_t>(t.ids.size());
    if (!t.ids.emplace(original_address, id).second) return t.ids.at(original_address);
    std::fprintf(t.index, "%u\t%.*s\t%u\t%u\n", id, static_cast<int>(name.size()), name.data(), outputs, inputs);
    std::fflush(t.index);
    return id;
}
std::uint32_t tap_id(const void* original_address) noexcept {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    const auto it = t.ids.find(original_address);
    return it == t.ids.end() ? kNoTap : it->second;
}
unsigned tap_site_ids(const unsigned char* const* weights, const std::uint32_t* types, unsigned count,
                      std::uint32_t* ids) noexcept {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    unsigned named = 0;
    for (unsigned m = 0; m < count; ++m) {
        const auto it = t.ids.find(weights[m]);
        if (it != t.ids.end() && types[m] == 0U) ids[named++] = it->second;
    }
    return named;
}
void tap_append(std::span<const std::uint32_t> segment_ids, std::uint32_t width, const float* rows, std::uint32_t count) {
    auto& t = tap();
    const std::lock_guard lock(t.mutex);
    if (!t.active.load() || segment_ids.empty()) return;
    auto& file = t.files[segment_ids.front()];
    if (!file) {
        file = open_or_throw(t.dir + "/in-" + std::to_string(segment_ids.front()) + ".f32", "wb");
        std::fprintf(t.sites, "%u", segment_ids.front());
        for (const auto id : segment_ids.subspan(1)) std::fprintf(t.sites, "\t%u", id);
        std::fprintf(t.sites, "\t# width %u\n", width);
        std::fflush(t.sites);
    }
    if (std::fwrite(rows, sizeof(float) * width, count, file) != count)
        throw std::runtime_error("IU4 calibration tap: short write in " + t.dir);
}
}  // namespace iu4

namespace {
std::atomic<SingleRowBinding> single_row_binding{nullptr};
}  // namespace
void set_single_row_binding(SingleRowBinding binding) noexcept { single_row_binding.store(binding, std::memory_order_release); }
bool single_row_copy(const void* original_address, std::uint32_t width, std::uint32_t outputs) noexcept {
    if (const auto* q6 = find(original_address); q6 && q6->kind == Kind::q6p32 && q6->rows == outputs && q6->cols == width)
        return true;
    if (const auto binding = single_row_binding.load(std::memory_order_acquire); binding && binding(original_address, width, outputs))
        return true;
    return iu4_single_row_copy(original_address, width, outputs);
}
bool iu4_single_row_copy(const void* original_address, std::uint32_t width, std::uint32_t outputs) noexcept {
    if (!iu4::count() || iu4::suspended() || iu4::tap_active()) return false;
    if (width % 64U != 0U || !core::iu4_rows::supports_groups(width / 64U)) return false;
    const auto t = iu4::find_rows(original_address);
    return t && t->single_row && t->rows == outputs && t->cols == width;
}

}  // namespace strix::q6p
