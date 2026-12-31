#include "cuda/models/hy4/hy4_cuda_loader.hpp"

#include "strix/attn/cache_rows.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/env_flags.hpp"
#include "strix/hy4/presets.hpp"
#include "strix/q8_0_rule.hpp"
#include "strix/serve/json.hpp"
#include "strix/weight/confined_file.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/shard_name.hpp"

#include <cuda_runtime.h>
#ifdef STRIX_HY4_CUDA_CORE
#include "strix/cuda_core/nvfp4.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#endif

namespace strix::hy4::cuda_backend {
namespace {

#ifdef STRIX_HY4_CUDA_CORE
namespace cc = ::strix::cuda_core;
#include "cuda/core/dense/q8_0_to_bf16.inc"
#endif

struct NvmlMemInfo {
    std::uint64_t total = 0;
    std::uint64_t free = 0;
    std::uint64_t used = 0;
};

// Best-effort runtime NVML physical VRAM query (by PCI bus ID), zero link dependency.
// Needed on Windows WDDM where cudaMemGetInfo clamps its soft budget near ~80% of physical GDDR.
class RuntimeNvml {
public:
    explicit RuntimeNvml(const std::string& pci_bus_id) noexcept {
        if (pci_bus_id.empty()) return;
#if defined(_WIN32)
        lib_ = ::LoadLibraryA("nvml.dll");
        if (!lib_) return;
        auto sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(::GetProcAddress(lib_, name)); };
#else
        lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) return;
        auto sym = [&](const char* name) -> void* { return ::dlsym(lib_, name); };
#endif
        using InitFn = int (*)();
        using ShutdownFn = int (*)();
        using HandleByPciFn = int (*)(const char*, void**);
        using MemInfoFn = int (*)(void*, NvmlMemInfo*);

        const auto init_fn = reinterpret_cast<InitFn>(sym("nvmlInit_v2"));
        shutdown_fn_ = reinterpret_cast<ShutdownFn>(sym("nvmlShutdown"));
        const auto by_pci_fn = reinterpret_cast<HandleByPciFn>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
        mem_info_fn_ = reinterpret_cast<MemInfoFn>(sym("nvmlDeviceGetMemoryInfo"));
        if (!init_fn || !shutdown_fn_ || !by_pci_fn || !mem_info_fn_) {
            close_lib();
            return;
        }
        if (init_fn() != 0) {
            close_lib();
            return;
        }
        inited_ = true;
        if (by_pci_fn(pci_bus_id.c_str(), &device_) != 0 || device_ == nullptr) {
            cleanup();
        }
    }

    ~RuntimeNvml() { cleanup(); }
    RuntimeNvml(const RuntimeNvml&) = delete;
    RuntimeNvml& operator=(const RuntimeNvml&) = delete;

    [[nodiscard]] bool available() const noexcept { return inited_ && device_ != nullptr && mem_info_fn_ != nullptr; }

    [[nodiscard]] bool query(NvmlMemInfo& out) const noexcept {
        if (!available()) return false;
        return mem_info_fn_(device_, &out) == 0;
    }

private:
    void close_lib() noexcept {
        if (!lib_) return;
#if defined(_WIN32)
        ::FreeLibrary(lib_);
#else
        ::dlclose(lib_);
#endif
        lib_ = nullptr;
    }

    void cleanup() noexcept {
        if (inited_ && shutdown_fn_) (void)shutdown_fn_();
        inited_ = false;
        device_ = nullptr;
        shutdown_fn_ = nullptr;
        mem_info_fn_ = nullptr;
        close_lib();
    }

#if defined(_WIN32)
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    bool inited_ = false;
    void* device_ = nullptr;
    int (*shutdown_fn_)() = nullptr;
    int (*mem_info_fn_)(void*, NvmlMemInfo*) = nullptr;
};

struct DeviceOutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4 cuda loader: ") + what + ": " + cudaGetErrorString(err));
    }
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) {
    if (a <= 1ULL) return v;
    if (!std::has_single_bit(a)) {
        throw std::invalid_argument("hy4 cuda loader: alignment must be a power of two");
    }
    const std::uint64_t mask = a - 1ULL;
    if (v > std::numeric_limits<std::uint64_t>::max() - mask) {
        throw std::overflow_error("hy4 cuda loader: align_up overflow");
    }
    return (v + mask) & ~mask;
}

std::string blk(std::uint32_t layer, std::string_view suffix) {
    return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

std::string moe_scale_tensor_name(std::string_view weight_name) {
    if (weight_name.ends_with(".weight")) {
        return std::string(weight_name.substr(0U, weight_name.size() - 7U)) + ".scales";
    }
    return std::string(weight_name) + ".scales";
}

bool quantize_group_f32_to_int4_g128(const float* src, std::uint8_t* dst) noexcept {
    namespace g128 = ::strix::weight::int4_g128;
    namespace sf = ::strix::weight::scalar_float;

    float max_abs = 0.0F;
    for (std::uint32_t j = 0U; j < g128::kGroupSize; ++j) {
        const float v = src[j];
        if (!g128::is_finite_f32(v)) return false;
        const float a = std::fabs(v);
        if (a > max_abs) max_abs = a;
    }
    const float scale = max_abs / static_cast<float>(g128::kQMax);
    if (!g128::is_finite_f32(scale)) return false;
    if (scale <= 0.0F) {
        g128::write_u32_le(dst, 0U);
        for (std::uint32_t w = 0U; w < g128::kWordsPerGroup; ++w) {
            g128::write_u32_le(dst + 4U + w * 4U, 0x88888888U);
        }
        return true;
    }
    const double inv_scale = 1.0 / static_cast<double>(scale);
    g128::write_u32_le(dst, sf::f2u(scale));
    for (std::uint32_t w = 0U; w < g128::kWordsPerGroup; ++w) {
        int q[8];
        for (unsigned j = 0U; j < 8U; ++j) {
            const long long rounded = std::llround(static_cast<double>(src[w * 8U + j]) * inv_scale);
            const long long clamped = std::clamp<long long>(rounded, g128::kQMin, g128::kQMax);
            q[j] = static_cast<int>(clamped);
        }
        g128::write_u32_le(dst + 4U + w * 4U, g128::pack_8_signed(q));
    }
    return true;
}

TensorEncoding resolve_head_encoding(TensorEncoding enc, std::uint32_t ggml_type) noexcept {
    if (enc == TensorEncoding::bf16 || ggml_type == dfly::kGgmlBf16) return TensorEncoding::bf16;
    if (enc == TensorEncoding::f32 || ggml_type == dfly::kGgmlF32) return TensorEncoding::f32;
    if (enc == TensorEncoding::q8_0 || ggml_type == dfly::kGgmlQ8_0) return TensorEncoding::q8_0;
    return TensorEncoding::ggml_raw;
}

std::size_t source_group_bytes_for_head(TensorEncoding enc) noexcept {
    namespace g128 = ::strix::weight::int4_g128;
    switch (enc) {
    case TensorEncoding::bf16: return g128::kGroupSize * 2U;                                          // 256 B
    case TensorEncoding::f32:  return g128::kGroupSize * 4U;                                          // 512 B
    case TensorEncoding::q8_0: return (g128::kGroupSize / q8_0::group_values) * q8_0::block_bytes;    // 136 B
    default: return 0U;
    }
}

bool quantize_encoded_groups_to_int4_g128(TensorEncoding enc,
                                          std::span<const std::uint8_t> src,
                                          std::span<std::uint8_t> dst) noexcept {
    switch (enc) {
    case TensorEncoding::bf16: return quantize_bf16_to_int4_g128(src, dst);
    case TensorEncoding::f32: {
        if (src.size() % sizeof(float) != 0U) return false;
        const std::size_t elems = src.size() / sizeof(float);
        namespace g128 = ::strix::weight::int4_g128;
        namespace sf = ::strix::weight::scalar_float;
        if (elems % g128::kGroupSize != 0U) return false;
        const std::size_t groups = elems / g128::kGroupSize;
        if (dst.size() != groups * g128::kRowBlockBytes) return false;
        float grp[g128::kGroupSize];
        for (std::size_t g = 0U; g < groups; ++g) {
            const std::uint8_t* p = src.data() + g * g128::kGroupSize * sizeof(float);
            for (std::uint32_t j = 0U; j < g128::kGroupSize; ++j) {
                grp[j] = sf::u2f(g128::read_u32_le(p + j * sizeof(float)));
            }
            if (!quantize_group_f32_to_int4_g128(grp, dst.data() + g * g128::kRowBlockBytes)) return false;
        }
        return true;
    }
    case TensorEncoding::q8_0: return quantize_q8_0_to_int4_g128(src, dst);
    default: return false;
    }
}

bool quantize_encoded_groups_parallel(TensorEncoding enc,
                                      std::span<const std::uint8_t> src,
                                      std::span<std::uint8_t> dst,
                                      unsigned threads) {
    namespace g128 = ::strix::weight::int4_g128;
    const std::size_t src_gbytes = source_group_bytes_for_head(enc);
    if (src_gbytes == 0U || src.size() % src_gbytes != 0U) return false;
    const std::size_t groups = src.size() / src_gbytes;
    if (dst.size() != groups * g128::kRowBlockBytes) return false;
    if (groups == 0U) return true;
    if (threads <= 1U || groups < 8192U) {
        return quantize_encoded_groups_to_int4_g128(enc, src, dst);
    }
    const unsigned workers = static_cast<unsigned>(std::min<std::size_t>(threads, groups / 4096U));
    if (workers <= 1U) {
        return quantize_encoded_groups_to_int4_g128(enc, src, dst);
    }
    std::atomic<bool> ok{true};
    std::vector<std::thread> pool;
    pool.reserve(workers);
    const std::size_t per = (groups + workers - 1U) / workers;
    for (unsigned t = 0U; t < workers; ++t) {
        const std::size_t g0 = std::size_t{t} * per;
        const std::size_t g1 = std::min(groups, g0 + per);
        if (g0 >= g1) continue;
        pool.emplace_back([&, g0, g1] {
            const auto s_sub = src.subspan(g0 * src_gbytes, (g1 - g0) * src_gbytes);
            const auto d_sub = dst.subspan(g0 * g128::kRowBlockBytes, (g1 - g0) * g128::kRowBlockBytes);
            if (!quantize_encoded_groups_to_int4_g128(enc, s_sub, d_sub)) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : pool) th.join();
    return ok.load(std::memory_order_relaxed);
}

bool tensor_in_depth(std::string_view name, std::uint32_t depth) {
    if (depth == 0U) return true;
    if (!name.starts_with("blk.")) return true;
    const auto dot = name.find('.', 4U);
    if (dot == std::string_view::npos) return true;
    try {
        const auto layer = static_cast<std::uint32_t>(std::stoul(std::string(name.substr(4U, dot - 4U))));
        return layer < depth;
    } catch (...) {
        return true;
    }
}

void accumulate_encoding(LoadSummary& summary, const TensorDesc& desc) noexcept {
    switch (desc.encoding) {
    case TensorEncoding::int4_g128:
        summary.int4_g128.bytes += desc.byte_size;
        ++summary.int4_g128.tensors;
        break;
    case TensorEncoding::q8_0:
        summary.q8_0.bytes += desc.byte_size;
        ++summary.q8_0.tensors;
        break;
    case TensorEncoding::bf16:
        summary.bf16.bytes += desc.byte_size;
        ++summary.bf16.tensors;
        break;
    case TensorEncoding::f32:
        summary.f32.bytes += desc.byte_size;
        ++summary.f32.tensors;
        break;
    case TensorEncoding::ggml_raw:
        summary.ggml_raw.bytes += desc.byte_size;
        ++summary.ggml_raw.tensors;
        break;
    }
}

struct PinnedUploadRing {
    static constexpr std::size_t kSlots = 2U;
    std::array<std::uint8_t*, kSlots> buf{};
    std::array<cudaEvent_t, kSlots> ev{};
    std::size_t slot_bytes = 0;
    std::size_t cur = 0;
    cudaStream_t stream = nullptr;

    explicit PinnedUploadRing(std::size_t total_staging_bytes) {
        slot_bytes = std::max<std::size_t>(1ULL << 20U, total_staging_bytes / kSlots);
        try {
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
            for (std::size_t i = 0; i < kSlots; ++i) {
                cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&buf[i]), slot_bytes, cudaHostAllocDefault), "cudaHostAlloc");
                cuda_check(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming), "cudaEventCreateWithFlags");
                cuda_check(cudaEventRecord(ev[i], stream), "cudaEventRecord init");
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~PinnedUploadRing() { cleanup(); }

    void cleanup() noexcept {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        for (std::size_t i = 0; i < kSlots; ++i) {
            if (ev[i] != nullptr) {
                (void)cudaEventDestroy(ev[i]);
                ev[i] = nullptr;
            }
            if (buf[i] != nullptr) {
                (void)cudaFreeHost(buf[i]);
                buf[i] = nullptr;
            }
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    PinnedUploadRing(const PinnedUploadRing&) = delete;
    PinnedUploadRing& operator=(const PinnedUploadRing&) = delete;

    void upload(std::uint8_t* dst, std::span<const std::uint8_t> src) {
        std::size_t pos = 0;
        while (pos < src.size()) {
            const std::size_t n = std::min(slot_bytes, src.size() - pos);
            cuda_check(cudaEventSynchronize(ev[cur]), "cudaEventSynchronize upload slot");
            std::memcpy(buf[cur], src.data() + pos, n);
            cuda_check(cudaMemcpyAsync(dst + pos, buf[cur], n, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync H2D");
            cuda_check(cudaEventRecord(ev[cur], stream), "cudaEventRecord upload slot");
            cur = (cur + 1U) % kSlots;
            pos += n;
        }
    }

    void sync() {
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize upload ring");
    }
};

// Reads raw bytes from a file at an exact offset via standard buffered std::ifstream (reference oracle for
// direct-I/O Engram RowReader memcmp verification).
void read_file_exact_ref(const std::filesystem::path& file, std::uint64_t offset, std::span<std::uint8_t> out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("hy4 cuda loader: reference ifstream failed to open " + file.string());
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) throw std::runtime_error("hy4 cuda loader: reference ifstream seek failed on " + file.string());
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!in || static_cast<std::size_t>(in.gcount()) != out.size()) {
        throw std::runtime_error("hy4 cuda loader: reference ifstream short read on " + file.string());
    }
}

dfly::Geometry resolve_dfly_geometry(const std::filesystem::path& shard,
                                     const std::filesystem::path& checkpoint_path,
                                     const Config& trunk_config,
                                     bool& shared_base_head) {
    shared_base_head = false;
    auto shard_geo = dfly::Geometry::from_shard(shard);
    // Merge only dfly_* keys actually present in config.json (preserving v4.1 defaults detected from the shard).
    std::filesystem::path cfg_path;
    std::error_code ec;
    if (const auto sibling = shard.parent_path() / "config.json"; std::filesystem::is_regular_file(sibling, ec)) {
        cfg_path = sibling;
    } else if (is_hf_checkpoint_path(checkpoint_path)) {
        const auto dir_cfg = resolve_hf_checkpoint_dir(checkpoint_path) / "config.json";
        if (std::filesystem::is_regular_file(dir_cfg, ec)) cfg_path = dir_cfg;
    }
    if (!cfg_path.empty()) {
        std::error_code sz_ec;
        const auto sz = std::filesystem::file_size(cfg_path, sz_ec);
        if (!sz_ec && sz <= weight::kSafetensorsManifestMaxBytes) {
            std::ifstream in(cfg_path, std::ios::binary);
            if (in) {
                std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                const auto root = serve::parse_json_unique(text, 32U << 20U, 262144U);
                if (root.is_object()) {
                    const auto cfg_geo = dfly::Geometry::from_config_json(cfg_path);
                    if (root.find("dfly_target_kv_layers") != nullptr) shard_geo.target_kv_layers = cfg_geo.target_kv_layers;
                    if (root.find("dfly_mask_token_id") != nullptr) shard_geo.mask_id = cfg_geo.mask_id;
                    if (root.find("dfly_target_index_topk") != nullptr) shard_geo.target_index_topk = cfg_geo.target_index_topk;
                    if (root.find("dfly_attn_causal") != nullptr) shard_geo.attn_causal = cfg_geo.attn_causal;
                    if (root.find("dfly_sample_from_anchor") != nullptr) shard_geo.sample_from_anchor = cfg_geo.sample_from_anchor;
                    if (root.find("dfly_rms_norm_eps") != nullptr ||
                        (root.find("text_config") && root.find("text_config")->is_object() &&
                         root.find("text_config")->find("rms_norm_eps") != nullptr)) {
                        shard_geo.eps = cfg_geo.eps;
                    }
                    const bool has_block_key =
                        root.find("dfly_block_size") != nullptr ||
                        (root.find("speculative_config") && root.find("speculative_config")->is_object() &&
                         root.find("speculative_config")->find("num_speculative_tokens") != nullptr);
                    if (has_block_key && cfg_geo.block != 0U) {
                        shard_geo.block = cfg_geo.block;
                    }
                    // P1-2: Honor shared base lm_head provenance (-394.4 MB VRAM & 100% head alignment with base model).
                    if (shard_geo.has_own_lm_head &&
                        ::strix::envcfg::flag("STRIX_HY4_DFLY_SHARE_BASE_HEAD", true) &&
                        (!cfg_geo.has_own_lm_head || cfg_geo.lm_head_from_base)) {
                        shard_geo.has_own_lm_head = false;
                        shared_base_head = true;
                    }
                }
            }
        }
    }
    // Validate DFly2 geometry compatibility against the trunk checkpoint config.
    if (shard_geo.hidden != trunk_config.hidden || shard_geo.kv_lora != trunk_config.kv_lora ||
        shard_geo.rope != trunk_config.qk_rope || shard_geo.nope != trunk_config.qk_nope ||
        shard_geo.v_head != trunk_config.v_head) {
        throw std::runtime_error("hy4 cuda loader: DFly2 geometry incompatible with trunk checkpoint dimensions");
    }
    if (shard_geo.vocab != 0U && shard_geo.vocab != trunk_config.vocab) {
        throw std::runtime_error("hy4 cuda loader: DFly2 vocab incompatible with trunk checkpoint vocab");
    }
    if (!shard_geo.target_kv_layers.empty()) {
        if (shard_geo.target_kv_layers.size() != shard_geo.layers) {
            throw std::runtime_error("hy4 cuda loader: DFly2 target_kv_layers count != DFly2 layer count");
        }
        for (const std::uint32_t tl : shard_geo.target_kv_layers) {
            if (tl >= trunk_config.layers || trunk_config.indexed.at(tl) == 0U) {
                throw std::runtime_error("hy4 cuda loader: DFly2 target_kv_layer " + std::to_string(tl) +
                                         " is out of range or not an indexed trunk layer");
            }
        }
    }
    return shard_geo;
}

}  // namespace

// ---- INT4 g128 quantization & split-scale helpers ----

bool quantize_f32_to_int4_g128(std::span<const float> src, std::span<std::uint8_t> out_blocks) noexcept {
    namespace g128 = ::strix::weight::int4_g128;
    if (src.size() % g128::kGroupSize != 0U) return false;
    const std::size_t groups = src.size() / g128::kGroupSize;
    if (out_blocks.size() != groups * g128::kRowBlockBytes) return false;
    for (std::size_t g = 0U; g < groups; ++g) {
        if (!quantize_group_f32_to_int4_g128(src.data() + g * g128::kGroupSize,
                                             out_blocks.data() + g * g128::kRowBlockBytes)) {
            return false;
        }
    }
    return true;
}

bool quantize_bf16_to_int4_g128(std::span<const std::uint8_t> src_bf16_bytes,
                                std::span<std::uint8_t> out_blocks) noexcept {
    namespace g128 = ::strix::weight::int4_g128;
    namespace sf = ::strix::weight::scalar_float;
    constexpr std::size_t kGroupBf16Bytes = g128::kGroupSize * 2U;
    if (src_bf16_bytes.size() % kGroupBf16Bytes != 0U) return false;
    const std::size_t groups = src_bf16_bytes.size() / kGroupBf16Bytes;
    if (out_blocks.size() != groups * g128::kRowBlockBytes) return false;
    float grp[g128::kGroupSize];
    for (std::size_t g = 0U; g < groups; ++g) {
        const std::uint8_t* p = src_bf16_bytes.data() + g * kGroupBf16Bytes;
        for (std::uint32_t j = 0U; j < g128::kGroupSize; ++j) {
            grp[j] = sf::u2f(std::uint32_t{g128::read_u16_le(p + j * 2U)} << 16U);
        }
        if (!quantize_group_f32_to_int4_g128(grp, out_blocks.data() + g * g128::kRowBlockBytes)) return false;
    }
    return true;
}

bool quantize_q8_0_to_int4_g128(std::span<const std::uint8_t> src_q8_bytes,
                                std::span<std::uint8_t> out_blocks) noexcept {
    namespace g128 = ::strix::weight::int4_g128;
    constexpr std::size_t kQ8BlocksPerGroup = g128::kGroupSize / q8_0::group_values;  // 4
    constexpr std::size_t kGroupQ8Bytes = kQ8BlocksPerGroup * q8_0::block_bytes;      // 136
    if (src_q8_bytes.size() % kGroupQ8Bytes != 0U) return false;
    const std::size_t groups = src_q8_bytes.size() / kGroupQ8Bytes;
    if (out_blocks.size() != groups * g128::kRowBlockBytes) return false;
    float grp[g128::kGroupSize];
    for (std::size_t g = 0U; g < groups; ++g) {
        const std::uint8_t* base = src_q8_bytes.data() + g * kGroupQ8Bytes;
        for (std::size_t b = 0U; b < kQ8BlocksPerGroup; ++b) {
            const std::uint8_t* blk_p = base + b * q8_0::block_bytes;
            const float d = ::strix::weight::ieee_half::decode(g128::read_u16_le(blk_p));
            if (!g128::is_finite_f32(d)) return false;
            const std::size_t dst_off = b * q8_0::group_values;
            for (std::uint32_t j = 0U; j < q8_0::group_values; ++j) {
                const auto q = static_cast<std::int8_t>(blk_p[2U + j]);
                grp[dst_off + j] = d * static_cast<float>(q);
            }
        }
        if (!quantize_group_f32_to_int4_g128(grp, out_blocks.data() + g * g128::kRowBlockBytes)) return false;
    }
    return true;
}

bool split_int4_g128_blocks(std::span<const std::uint8_t> interleaved_blocks,
                            std::span<std::uint8_t> out_nibbles,
                            std::span<float> out_scales) noexcept {
    namespace g128 = ::strix::weight::int4_g128;
    namespace sf = ::strix::weight::scalar_float;
    if (interleaved_blocks.size() % g128::kRowBlockBytes != 0U) return false;
    const std::size_t groups = interleaved_blocks.size() / g128::kRowBlockBytes;
    if (out_nibbles.size() != groups * g128::kCodeBytesPerGroup || out_scales.size() != groups) return false;
    for (std::size_t g = 0U; g < groups; ++g) {
        const std::uint8_t* src = interleaved_blocks.data() + g * g128::kRowBlockBytes;
        const float scale = sf::u2f(g128::read_u32_le(src));
        if (!g128::is_finite_f32(scale)) return false;
        out_scales[g] = scale;
        std::memcpy(out_nibbles.data() + g * g128::kCodeBytesPerGroup, src + 4U, g128::kCodeBytesPerGroup);
    }
    return true;
}

// ---- DeviceArena ----

DeviceArena::~DeviceArena() { release(); }

DeviceArena::DeviceArena(DeviceArena&& other) noexcept
    : slabs_(std::move(other.slabs_)),
      requested_bytes_(other.requested_bytes_),
      allocated_bytes_(other.allocated_bytes_) {
    other.slabs_.clear();
    other.requested_bytes_ = 0;
    other.allocated_bytes_ = 0;
}

DeviceArena& DeviceArena::operator=(DeviceArena&& other) noexcept {
    if (this != &other) {
        release();
        slabs_ = std::move(other.slabs_);
        requested_bytes_ = other.requested_bytes_;
        allocated_bytes_ = other.allocated_bytes_;
        other.slabs_.clear();
        other.requested_bytes_ = 0;
        other.allocated_bytes_ = 0;
    }
    return *this;
}

std::vector<DeviceArena::Reservation> DeviceArena::plan(const std::vector<std::uint64_t>& sizes,
                                                        std::uint64_t max_slab_bytes,
                                                        std::uint64_t align_bytes) {
    release();
    std::vector<Reservation> out;
    out.reserve(sizes.size());
    const std::uint64_t align = std::max<std::uint64_t>(16ULL, align_bytes);
    if (!std::has_single_bit(align)) {
        throw std::invalid_argument("hy4 cuda loader: DeviceArena align_bytes must be a power of two");
    }
    const std::uint64_t cap = std::max<std::uint64_t>(align, max_slab_bytes);

    std::uint64_t cur_offset = 0;
    for (const std::uint64_t sz : sizes) {
        if (requested_bytes_ > std::numeric_limits<std::uint64_t>::max() - sz) {
            throw std::overflow_error("hy4 cuda loader: DeviceArena requested_bytes overflow");
        }
        requested_bytes_ += sz;
        const std::uint64_t padded = align_up(std::max<std::uint64_t>(sz, 1ULL), align);
        if (slabs_.empty() || (cur_offset > 0ULL && (padded > cap || cur_offset > cap - padded))) {
            if (!slabs_.empty()) {
                slabs_.back().bytes = cur_offset;
                allocated_bytes_ += cur_offset;
            }
            slabs_.push_back(Slab{nullptr, 0ULL});
            cur_offset = 0ULL;
        }
        if (cur_offset > std::numeric_limits<std::uint64_t>::max() - padded) {
            throw std::overflow_error("hy4 cuda loader: DeviceArena slab offset overflow");
        }
        out.push_back(Reservation{slabs_.size() - 1U, cur_offset, sz});
        cur_offset += padded;
    }
    if (!slabs_.empty()) {
        slabs_.back().bytes = cur_offset;
        allocated_bytes_ += cur_offset;
    }
    return out;
}

void DeviceArena::commit() {
    for (std::size_t i = 0; i < slabs_.size(); ++i) {
        if (slabs_[i].bytes == 0ULL) continue;
        const cudaError_t err = cudaMalloc(&slabs_[i].ptr, static_cast<std::size_t>(slabs_[i].bytes));
        if (err != cudaSuccess) {
            const auto failed_bytes = slabs_[i].bytes;
            release();
            const auto message = "hy4 cuda loader: cudaMalloc failed on slab " + std::to_string(i) + " (" +
                                 std::to_string(failed_bytes) + " B): " + cudaGetErrorString(err);
            if (err == cudaErrorMemoryAllocation) throw DeviceOutOfMemory(message);
            throw std::runtime_error(message);
        }
    }
}

void* DeviceArena::resolve(const Reservation& res) const noexcept {
    if (res.slab_index >= slabs_.size()) return nullptr;
    const auto& slab = slabs_[res.slab_index];
    if (slab.ptr == nullptr || res.offset > slab.bytes || res.byte_size > slab.bytes - res.offset) return nullptr;
    return static_cast<std::uint8_t*>(slab.ptr) + res.offset;
}

void DeviceArena::release() noexcept {
    for (auto& s : slabs_) {
        if (s.ptr != nullptr) {
            (void)cudaFree(s.ptr);
            s.ptr = nullptr;
        }
    }
    slabs_.clear();
    requested_bytes_ = 0;
    allocated_bytes_ = 0;
}

// ---- Host process RAM helper ----

ProcessMemoryInfo query_process_memory_bytes() noexcept {
    ProcessMemoryInfo info{};
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (::K32GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) {
        info.current_rss_bytes = static_cast<std::uint64_t>(pmc.WorkingSetSize);
        info.peak_rss_bytes = static_cast<std::uint64_t>(pmc.PeakWorkingSetSize);
    }
#else
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.starts_with("VmRSS:")) {
            std::istringstream iss(line.substr(6U));
            std::uint64_t kb = 0;
            if (iss >> kb) info.current_rss_bytes = kb * 1024ULL;
        } else if (line.starts_with("VmHWM:")) {
            std::istringstream iss(line.substr(6U));
            std::uint64_t kb = 0;
            if (iss >> kb) info.peak_rss_bytes = kb * 1024ULL;
        }
    }
#endif
    return info;
}

// ---- KV + Indexer cache VRAM budget ----

KvCacheBudgetRow estimate_kv_cache_budget(const Config& config,
                                          std::uint32_t context,
                                          std::uint32_t max_rows,
                                          std::uint64_t available_vram_bytes) {
    namespace cr = strix::attn::cache_rows;
    namespace gi = strix::attn::group_indexer;

    KvCacheBudgetRow row{};
    row.context = context;
    row.max_rows = max_rows;
    const std::uint64_t latent_width = std::uint64_t{config.kv_lora} + config.qk_rope;

    for (std::uint32_t l = 0; l < config.layers; ++l) {
        if (config.indexed.at(l) == 0U) {
            const std::uint64_t ring = cr::window_ring(config.window, max_rows);
            row.sliding_latent_bytes += 2ULL * ring * latent_width;
        } else {
            row.indexed_latent_bytes += 2ULL * std::uint64_t{context} * latent_width;
            const std::uint64_t tring = gi::token_ring_slots(preset::indexer, max_rows);
            const std::uint64_t groups = gi::group_cache_slots(preset::indexer, context);
            row.indexer_token_ring_bytes += 2ULL * tring * config.index_dim;
            row.indexer_group_key_bytes += 2ULL * groups * config.index_dim;
        }
    }
    row.total_kv_bytes = row.sliding_latent_bytes + row.indexed_latent_bytes +
                         row.indexer_token_ring_bytes + row.indexer_group_key_bytes;
    row.fits_in_vram = row.total_kv_bytes <= available_vram_bytes;
    row.free_after_kv_bytes = row.fits_in_vram ? (available_vram_bytes - row.total_kv_bytes) : 0ULL;
    return row;
}

// ---- DFly2 shard auto-discovery ----

std::optional<std::filesystem::path> discover_dfly_shard(const std::filesystem::path& checkpoint_path) {
    if (!is_hf_checkpoint_path(checkpoint_path)) return std::nullopt;
    std::error_code ec;
    const bool is_custom_manifest =
        checkpoint_path.extension() == ".json" && checkpoint_path.filename() != "config.json" &&
        std::filesystem::is_regular_file(checkpoint_path, ec);
    const auto dir = is_custom_manifest ? checkpoint_path.parent_path() : resolve_hf_checkpoint_dir(checkpoint_path);
    const auto idx_path = is_custom_manifest ? checkpoint_path : (dir / "model.safetensors.index.json");
    if (!std::filesystem::is_regular_file(idx_path, ec)) return std::nullopt;

    const auto manifest_size = std::filesystem::file_size(idx_path, ec);
    if (ec || manifest_size == 0ULL || manifest_size > weight::kSafetensorsManifestMaxBytes) return std::nullopt;

    std::ifstream in(idx_path, std::ios::binary);
    if (!in) return std::nullopt;
    std::string text(static_cast<std::size_t>(manifest_size), '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in && static_cast<std::size_t>(in.gcount()) != text.size()) return std::nullopt;

    const auto root = serve::parse_json_unique(text, 32U << 20U, 262144U);
    if (!root.is_object()) return std::nullopt;
    const auto* wm = root.find("weight_map");
    if (!wm || !wm->is_object()) return std::nullopt;

    std::set<std::string> shards;
    for (const auto& [k, v] : wm->as_object()) {
        if (k.starts_with("model.dfly_layers.") && v.is_string()) {
            const auto& name = v.as_string();
            if (!weight::safetensors_shard_name_ok(name)) {
                throw std::runtime_error("hy4 cuda loader: invalid DFly2 shard name in manifest: " + name);
            }
            shards.insert(name);
        }
    }
    if (shards.size() != 1U) return std::nullopt;
    const std::string shard_name = *shards.begin();
    // Validate shard lives inside `dir` as a regular non-symlink file (no traversal / symlink escape).
    weight::ConfinedDirectory confined(dir);
    (void)confined.open(std::filesystem::path(shard_name));
    return dir / shard_name;
}

// ---- Hy4CudaForwardScaffold ----

Hy4CudaForwardScaffold::~Hy4CudaForwardScaffold() { release(); }

void Hy4CudaForwardScaffold::release() noexcept {
    engram_reader_.reset();
    dfly_.reset();
    layers_.clear();
    globals_ = {};
    tensors_.clear();
    nvfp4_arena_.release();
    dfly_arena_.release();
    trunk_arena_.release();
}

const DeviceTensor* Hy4CudaForwardScaffold::find_tensor(std::string_view name) const noexcept {
    const auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
}

void Hy4CudaForwardScaffold::bind_trunk_views(std::uint32_t active_layers) {
    const auto req = [&](std::string_view name) -> const DeviceTensor* {
        const auto* t = find_tensor(name);
        if (!t) throw std::runtime_error("hy4 cuda loader: missing required trunk tensor " + std::string(name));
        return t;
    };
    const auto opt = [&](std::string_view name) -> const DeviceTensor* { return find_tensor(name); };

    globals_.token_embd = req("token_embd.weight");
    globals_.output = req("output.weight");
    globals_.output_norm = req("output_norm.weight");
    globals_.output_hc_fn = req("output_hc_fn.weight");
    globals_.output_hc_base = req("output_hc_base.weight");
    globals_.output_hc_scale = req("output_hc_scale.weight");

    std::set<std::uint32_t> engram_set(config_.engram_layers.begin(), config_.engram_layers.end());
    layers_.clear();
    layers_.resize(active_layers);

    for (std::uint32_t l = 0; l < active_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer = l;
        lw.heads = config_.heads.at(l);
        lw.indexed = config_.indexed.at(l) != 0U;
        lw.dense = config_.dense.at(l) != 0U;
        lw.has_engram = engram_set.count(l) != 0U;

        lw.attn_norm = req(blk(l, "attn_norm.weight"));
        lw.ffn_norm = req(blk(l, "ffn_norm.weight"));
        lw.attn_q_a_norm = req(blk(l, "attn_q_a_norm.weight"));
        lw.attn_kv_a_norm = req(blk(l, "attn_kv_a_norm.weight"));
        lw.post_attention_norm = req(blk(l, "post_attention_norm.weight"));
        lw.post_ffw_norm = req(blk(l, "post_ffw_norm.weight"));
        lw.attn_sinks = req(blk(l, "attn_sinks.weight"));

        lw.hc_attn_fn = req(blk(l, "hc_attn_fn.weight"));
        lw.hc_attn_base = req(blk(l, "hc_attn_base.weight"));
        lw.hc_attn_scale = req(blk(l, "hc_attn_scale.weight"));
        lw.hc_ffn_fn = req(blk(l, "hc_ffn_fn.weight"));
        lw.hc_ffn_base = req(blk(l, "hc_ffn_base.weight"));
        lw.hc_ffn_scale = req(blk(l, "hc_ffn_scale.weight"));

        lw.attn_q_a = req(blk(l, "attn_q_a.weight"));
        lw.attn_kv_a_mqa = req(blk(l, "attn_kv_a_mqa.weight"));
        lw.attn_q_b = req(blk(l, "attn_q_b.weight"));
        lw.attn_k_b = req(blk(l, "attn_k_b.weight"));
        lw.attn_v_b = req(blk(l, "attn_v_b.weight"));
        lw.attn_gate = req(blk(l, "attn_gate.weight"));
        lw.attn_output = req(blk(l, "attn_output.weight"));

        if (lw.indexed) {
            lw.indexer_k_norm = req(blk(l, "indexer.k_norm.weight"));
            lw.indexer_ape = req(blk(l, "indexer_compressor_ape.weight"));
            lw.indexer_compressor_norm = req(blk(l, "indexer_compressor_norm.weight"));
            lw.indexer_attn_k = req(blk(l, "indexer.attn_k.weight"));
            lw.indexer_attn_q_b = req(blk(l, "indexer.attn_q_b.weight"));
            lw.indexer_proj = req(blk(l, "indexer.proj.weight"));
            lw.indexer_compressor_gate = req(blk(l, "indexer_compressor_gate.weight"));
            lw.indexer_compressor_value = req(blk(l, "indexer_compressor_value.weight"));
        }

        if (lw.dense) {
            lw.ffn_gate = req(blk(l, "ffn_gate.weight"));
            lw.ffn_up = req(blk(l, "ffn_up.weight"));
            lw.ffn_down = req(blk(l, "ffn_down.weight"));
        } else {
            lw.ffn_gate_inp = req(blk(l, "ffn_gate_inp.weight"));
            lw.exp_probs_b = req(blk(l, "exp_probs_b.bias"));
            lw.ffn_routed_down = req(blk(l, "ffn_routed_down.weight"));
            lw.ffn_routed_up = req(blk(l, "ffn_routed_up.weight"));
            lw.ffn_gate_shexp = req(blk(l, "ffn_gate_shexp.weight"));
            lw.ffn_up_shexp = req(blk(l, "ffn_up_shexp.weight"));
            lw.ffn_down_shexp = req(blk(l, "ffn_down_shexp.weight"));
            lw.ffn_gate_up_exps = opt(blk(l, "ffn_gate_up_exps.weight"));
            if (lw.ffn_gate_up_exps != nullptr) {
                lw.ffn_gate_exps = nullptr;
                lw.ffn_up_exps = nullptr;
            } else {
                lw.ffn_gate_exps = req(blk(l, "ffn_gate_exps.weight"));
                lw.ffn_up_exps = req(blk(l, "ffn_up_exps.weight"));
            }
            lw.ffn_down_exps = req(blk(l, "ffn_down_exps.weight"));
            if (summary_.moe_split_scales) {
                lw.ffn_gate_exps_scales = req(blk(l, "ffn_gate_exps.scales"));
                lw.ffn_up_exps_scales = req(blk(l, "ffn_up_exps.scales"));
                lw.ffn_down_exps_scales = req(blk(l, "ffn_down_exps.scales"));
            }
        }

        if (lw.has_engram) {
            lw.engram_kv = opt(blk(l, "engram_kv.weight"));
            lw.engram_kv_b = opt(blk(l, "engram_kv_b.weight"));
            lw.engram_gate = opt(blk(l, "engram_gate.weight"));
            lw.engram_hc_scale = opt(blk(l, "engram_hc_scale.weight"));
            lw.engram_lookup_norm = opt(blk(l, "engram_lookup_norm.weight"));
            lw.engram_pre_gamma = opt(blk(l, "engram_pre_gamma.weight"));
        }
    }
}

void Hy4CudaForwardScaffold::bind_dfly_views() {
    if (!dfly_.has_value()) return;
    auto& d = *dfly_;
    const auto req = [&](const std::string& name) -> const DeviceTensor* {
        const auto* t = find_tensor(name);
        if (!t) throw std::runtime_error("hy4 cuda loader: missing required DFly2 tensor " + name);
        return t;
    };
    const auto opt = [&](const std::string& name) -> const DeviceTensor* { return find_tensor(name); };

    d.layers.clear();
    d.layers.resize(d.geometry.layers);
    for (std::uint32_t i = 0; i < d.geometry.layers; ++i) {
        auto& dl = d.layers[i];
        dl.layer = i;
        const auto nm = [&](const char* suffix) { return dfly::block_name(d.first_block, i, suffix); };
        dl.attn_norm = req(nm("attn_norm.weight"));
        dl.attn_q_a = req(nm("attn_q_a.weight"));
        dl.attn_q_a_norm = req(nm("attn_q_a_norm.weight"));
        dl.attn_q_b = req(nm("attn_q_b.weight"));
        dl.attn_kv_a_mqa = req(nm("attn_kv_a_mqa.weight"));
        dl.attn_kv_a_norm = req(nm("attn_kv_a_norm.weight"));
        dl.attn_k_b = req(nm("attn_k_b.weight"));
        dl.attn_v_b = req(nm("attn_v_b.weight"));
        dl.attn_gate = req(nm("attn_gate.weight"));
        dl.attn_output = req(nm("attn_output.weight"));
        dl.post_attention_norm = opt(nm("post_attention_norm.weight"));
        dl.attn_sinks = req(nm("attn_sinks.weight"));
        dl.ffn_norm = req(nm("ffn_norm.weight"));
        dl.ffn_gate = req(nm("ffn_gate.weight"));
        dl.ffn_up = req(nm("ffn_up.weight"));
        dl.ffn_down = req(nm("ffn_down.weight"));
    }

    d.enorm = req("dfly.enorm");
    d.hnorm = req("dfly.hnorm");
    d.eh_proj = req("dfly.eh_proj");
    d.fusion_gate0 = opt("dfly.fusion_gate0");
    d.fusion_gate1 = opt("dfly.fusion_gate1");
    d.fusion_gate2 = opt("dfly.fusion_gate2");
    d.final_norm = req("dfly.final_norm");

    if (d.geometry.has_hidden_correction) {
        d.hc_hnorm = req("dfly.hc_hnorm");
        d.hc_enorm = req("dfly.hc_enorm");
        d.hc_gate = req("dfly.hc_gate");
        d.hc_up = req("dfly.hc_up");
        d.hc_down = req("dfly.hc_down");
    }
    if (dfly_uses_logit_correction(d.geometry)) {
        d.lc_hnorm = req("dfly.lc_hnorm");
        d.lc_enorm = req("dfly.lc_enorm");
        d.lc_gate_h = req("dfly.lc_gate_h");
        d.lc_gate_e = req("dfly.lc_gate_e");
        d.lc_up_h = req("dfly.lc_up_h");
        d.lc_up_e = req("dfly.lc_up_e");
        d.lc_down = req("dfly.lc_down");
        d.lc_out = req("dfly.lc_out");
        d.lc_slot_scale = req("dfly.lc_slot_scale");
    }
    if (d.geometry.has_own_lm_head) {
        d.lm_head = req("dfly.lm_head");
    }
    d.lm_head_int4 = opt("dfly.lm_head_int4");
    if (summary_.dfly_int4_head && d.lm_head_int4 == nullptr) {
        throw std::runtime_error("hy4 cuda loader: missing required DFly2 tensor dfly.lm_head_int4");
    }
    if (d.has_confidence) {
        d.confidence_weight = req("dfly.confidence.weight");
        d.confidence_bias_tensor = req("dfly.confidence.bias");
    }
}

std::unique_ptr<Hy4CudaForwardScaffold> Hy4CudaForwardScaffold::load(const LoaderOptions& options) {
    if (options.checkpoint_path.empty()) {
        throw std::invalid_argument("hy4 cuda loader: checkpoint_path is empty");
    }

    auto out = std::unique_ptr<Hy4CudaForwardScaffold>(new Hy4CudaForwardScaffold());
    auto& sum = out->summary_;
    const auto t_start = std::chrono::steady_clock::now();

    const auto mem_before = query_process_memory_bytes();
    sum.host_rss_before = mem_before.current_rss_bytes;

    // 1. Select CUDA device and query initial VRAM state.
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (options.device_index < 0 || options.device_index >= device_count) {
        throw std::invalid_argument("hy4 cuda loader: invalid CUDA device index " + std::to_string(options.device_index) +
                                    " (available: " + std::to_string(device_count) + ")");
    }
    cuda_check(cudaSetDevice(options.device_index), "cudaSetDevice");
    sum.device_index = options.device_index;

    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, options.device_index), "cudaGetDeviceProperties");
    sum.device_name = prop.name;
    sum.sm_major = prop.major;
    sum.sm_minor = prop.minor;
    char bus_id[32]{};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), options.device_index) == cudaSuccess) {
        sum.pci_bus_id = bus_id;
    }

    std::size_t free_b = 0, total_b = 0;
    cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo before load");
    sum.vram_total_bytes = static_cast<std::uint64_t>(total_b);
    sum.vram_free_before = static_cast<std::uint64_t>(free_b);

    RuntimeNvml nvml(sum.pci_bus_id);
    if (NvmlMemInfo mi{}; nvml.query(mi)) {
        sum.nvml_available = true;
        sum.nvml_total_bytes = mi.total;
        sum.nvml_used_before = mi.used;
        sum.nvml_free_before = mi.free;
        sum.nvml_used_after_trunk = mi.used;
        sum.nvml_free_after_trunk = mi.free;
        sum.nvml_used_after_dfly = mi.used;
        sum.nvml_free_after_dfly = mi.free;
    }

    // 2. Open TensorSource (PackTensorSource for HF checkpoints, GgufTensorSource for GGUF) and HF assets.
    const auto t_open0 = std::chrono::steady_clock::now();
    std::array<std::filesystem::path, 1> parts{options.checkpoint_path};
    auto source = open_hy4_tensor_source(parts);
    out->config_ = source->config();
    out->source_identity_ = source->identity_tag();
    out->engram_tables_ = source->engram_tables();
    if (is_hf_checkpoint_path(options.checkpoint_path)) {
        out->hf_assets_ = load_hf_checkpoint_assets(options.checkpoint_path);
    }
    const auto t_open1 = std::chrono::steady_clock::now();
    sum.open_seconds = std::chrono::duration<double>(t_open1 - t_open0).count();

    const std::uint32_t active_layers =
        (options.depth > 0U && options.depth < out->config_.layers) ? options.depth : out->config_.layers;

    // 3. Filter trunk tensors, plan 256-byte aligned slab arena, and commit device allocations.
    namespace g128 = ::strix::weight::int4_g128;
    const bool moe_split_scales = ::strix::envcfg::flag("STRIX_HY4_MOE_SPLIT_SCALES", options.moe_split_scales);
    const bool want_fused_gate_up =
        !moe_split_scales && ::strix::envcfg::flag("STRIX_HY4_FUSED_GATE_UP", options.moe_fused_gate_up);
    sum.moe_split_scales = moe_split_scales;

    std::unordered_map<std::string_view, const TensorDesc*> source_by_name;
    source_by_name.reserve(source->tensors().size() * 2U);
    for (const auto& desc : source->tensors()) {
        source_by_name.emplace(desc.name, &desc);
    }

    struct FusedPairPlan {
        std::string fused_name;
        std::size_t res_idx = 0U;
        std::uint64_t total_bytes = 0ULL;
        std::uint64_t expert_bytes = 0ULL;
        std::vector<std::uint64_t> dims;
        std::uint32_t ggml_type = 0U;
    };
    std::unordered_map<std::string, FusedPairPlan> fused_pairs;
    if (want_fused_gate_up) {
        constexpr std::string_view kGateSuffix = ".ffn_gate_exps.weight";
        for (const auto& desc : source->tensors()) {
            if (!tensor_in_depth(desc.name, options.depth)) continue;
            if (desc.encoding != TensorEncoding::int4_g128 || !desc.name.ends_with(kGateSuffix)) continue;
            if (desc.dims.size() != 3U || desc.dims[2] == 0ULL || (desc.byte_size % desc.dims[2]) != 0ULL) continue;
            const std::string prefix = desc.name.substr(0U, desc.name.size() - kGateSuffix.size());
            const std::string up_name = prefix + ".ffn_up_exps.weight";
            const auto up_it = source_by_name.find(up_name);
            if (up_it == source_by_name.end()) continue;
            const TensorDesc& up_desc = *up_it->second;
            if (up_desc.encoding != TensorEncoding::int4_g128 || up_desc.dims != desc.dims ||
                up_desc.byte_size != desc.byte_size) {
                continue;
            }
            FusedPairPlan fp{};
            fp.fused_name = prefix + ".ffn_gate_up_exps.weight";
            fp.total_bytes = desc.byte_size * 2ULL;
            fp.expert_bytes = desc.byte_size / desc.dims[2];
            fp.dims = {desc.dims[0], desc.dims[1] * 2ULL, desc.dims[2]};
            fp.ggml_type = desc.ggml_type;
            fused_pairs.emplace(prefix, std::move(fp));
        }
    }
    sum.moe_fused_gate_up = !fused_pairs.empty();

    struct TrunkPlanEntry {
        const TensorDesc* desc = nullptr;
        std::size_t main_res_idx = 0U;
        std::size_t scale_res_idx = std::numeric_limits<std::size_t>::max();
        std::uint64_t main_bytes = 0ULL;
        std::uint64_t scale_bytes = 0ULL;
        std::uint64_t interleave_expert_bytes = 0ULL;
        std::uint64_t interleave_half = 0ULL;  // 0 = gate, 1 = up
        bool register_tensor = true;
    };
    std::vector<TrunkPlanEntry> wanted;
    wanted.reserve(source->tensors().size());
    std::vector<std::uint64_t> sizes;
    sizes.reserve(source->tensors().size() * (moe_split_scales ? 2U : 1U));
    for (auto& [prefix, fp] : fused_pairs) {
        fp.res_idx = sizes.size();
        sizes.push_back(fp.total_bytes);
    }
    for (const auto& desc : source->tensors()) {
        if (!tensor_in_depth(desc.name, options.depth)) continue;
        TrunkPlanEntry entry{};
        entry.desc = &desc;
        constexpr std::string_view kGateSuffix = ".ffn_gate_exps.weight";
        constexpr std::string_view kUpSuffix = ".ffn_up_exps.weight";
        if (!fused_pairs.empty() && (desc.name.ends_with(kGateSuffix) || desc.name.ends_with(kUpSuffix))) {
            const bool is_up = desc.name.ends_with(kUpSuffix);
            const std::size_t suf_len = is_up ? kUpSuffix.size() : kGateSuffix.size();
            const std::string prefix = desc.name.substr(0U, desc.name.size() - suf_len);
            if (const auto fp_it = fused_pairs.find(prefix); fp_it != fused_pairs.end()) {
                entry.main_bytes = desc.byte_size;
                entry.main_res_idx = fp_it->second.res_idx;
                entry.interleave_expert_bytes = fp_it->second.expert_bytes;
                entry.interleave_half = is_up ? 1ULL : 0ULL;
                entry.register_tensor = false;
                wanted.push_back(entry);
                accumulate_encoding(sum, desc);
                continue;
            }
        }
        if (moe_split_scales && desc.encoding == TensorEncoding::int4_g128) {
            if (desc.byte_size % g128::kRowBlockBytes != 0ULL || desc.dims.empty() ||
                (desc.dims[0] % g128::kGroupSize != 0ULL)) {
                throw std::runtime_error("hy4 cuda loader: cannot split int4_g128 scales for misaligned tensor " +
                                         desc.name);
            }
            const std::uint64_t total_groups = desc.byte_size / g128::kRowBlockBytes;
            entry.main_bytes = total_groups * g128::kCodeBytesPerGroup;
            entry.scale_bytes = total_groups * sizeof(float);
            entry.main_res_idx = sizes.size();
            sizes.push_back(entry.main_bytes);
            entry.scale_res_idx = sizes.size();
            sizes.push_back(entry.scale_bytes);
        } else {
            entry.main_bytes = desc.byte_size;
            entry.main_res_idx = sizes.size();
            sizes.push_back(desc.byte_size);
        }
        wanted.push_back(entry);
        accumulate_encoding(sum, desc);
    }

    const auto reservations = out->trunk_arena_.plan(sizes, options.max_slab_bytes, 256ULL);
    out->trunk_arena_.commit();
    sum.trunk_requested_bytes = out->trunk_arena_.requested_bytes();
    sum.trunk_allocated_bytes = out->trunk_arena_.allocated_bytes();
    sum.trunk_slabs = out->trunk_arena_.slab_count();

    std::vector<std::uint8_t*> dst_ptrs(wanted.size(), nullptr);
    std::vector<std::uint8_t*> scale_dst_ptrs(wanted.size(), nullptr);
    out->tensors_.reserve(wanted.size() * (moe_split_scales ? 2U : 1U) + 128U);
    for (const auto& [prefix, fp] : fused_pairs) {
        void* ptr = out->trunk_arena_.resolve(reservations[fp.res_idx]);
        out->tensors_.emplace(
            fp.fused_name,
            DeviceTensor{fp.fused_name, ptr, TensorEncoding::int4_g128, fp.ggml_type, fp.dims, fp.total_bytes});
    }
    for (std::size_t i = 0; i < wanted.size(); ++i) {
        const auto& e = wanted[i];
        const auto& d = *e.desc;
        void* ptr = out->trunk_arena_.resolve(reservations[e.main_res_idx]);
        dst_ptrs[i] = static_cast<std::uint8_t*>(ptr);
        if (e.register_tensor) {
            out->tensors_.emplace(d.name, DeviceTensor{d.name, ptr, d.encoding, d.ggml_type, d.dims, e.main_bytes});
        }
        if (e.scale_res_idx != std::numeric_limits<std::size_t>::max()) {
            void* sptr = out->trunk_arena_.resolve(reservations[e.scale_res_idx]);
            scale_dst_ptrs[i] = static_cast<std::uint8_t*>(sptr);
            std::vector<std::uint64_t> sdims = d.dims;
            sdims[0] /= g128::kGroupSize;
            const std::string sname = moe_scale_tensor_name(d.name);
            out->tensors_.emplace(sname, DeviceTensor{sname, sptr, TensorEncoding::f32, 0U, std::move(sdims), e.scale_bytes});
        }
    }

    // 4. Parallel streaming upload: each worker owns a double-buffered pinned host staging ring + CUDA stream
    //    and streams tensors directly from PackTensorSource (OVERLAPPED positioned reads on Windows) into VRAM.
    const auto t_trunk0 = std::chrono::steady_clock::now();
    const unsigned hw_threads = std::max(1U, std::thread::hardware_concurrency());
    const unsigned n_threads = std::clamp(options.loader_threads == 0U ? 8U : options.loader_threads, 1U,
                                          std::min<unsigned>(32U, hw_threads));
    sum.loader_threads = n_threads;

    // Schedule largest tensors first (INT4 g128 expert banks) to prevent tail stragglers across workers.
    std::vector<std::size_t> order(wanted.size());
    for (std::size_t i = 0; i < wanted.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return wanted[a].desc->byte_size > wanted[b].desc->byte_size;
    });

    std::atomic<std::size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mutex;
    std::exception_ptr first_error;

    const auto worker_fn = [&] {
        try {
            cuda_check(cudaSetDevice(options.device_index), "worker cudaSetDevice");
            PinnedUploadRing ring(options.staging_bytes_per_thread);
            std::vector<std::uint8_t> nibble_buf;
            std::vector<float> scale_buf;
            std::array<std::uint8_t, g128::kRowBlockBytes> carry{};
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) break;
                const std::size_t pos = next_idx.fetch_add(1U, std::memory_order_relaxed);
                if (pos >= order.size()) break;
                const std::size_t idx = order[pos];
                const auto& entry = wanted[idx];
                const auto& desc = *entry.desc;
                std::uint8_t* dst = dst_ptrs[idx];
                std::uint8_t* scale_dst = scale_dst_ptrs[idx];
                const std::uint64_t expert_bytes = entry.interleave_expert_bytes;
                const std::uint64_t interleave_half = entry.interleave_half;
                std::uint64_t written = 0;
                std::size_t carry_len = 0U;
                std::uint64_t groups_uploaded = 0ULL;
                source->stream_tensor(desc.name, [&](std::uint64_t offset, std::span<const std::uint8_t> chunk) {
                    if (offset > desc.byte_size || chunk.size() > desc.byte_size - offset) {
                        throw std::runtime_error("hy4 cuda loader: streamed chunk out of range for " + desc.name);
                    }
                    if (chunk.empty()) return;
                    if (expert_bytes != 0ULL) {
                        std::uint64_t src_pos = offset;
                        std::size_t rem = chunk.size();
                        const std::uint8_t* p = chunk.data();
                        while (rem > 0U) {
                            const std::uint64_t e = src_pos / expert_bytes;
                            const std::uint64_t in_e = src_pos % expert_bytes;
                            const std::size_t take = static_cast<std::size_t>(
                                std::min<std::uint64_t>(rem, expert_bytes - in_e));
                            const std::uint64_t dst_off = (2ULL * e + interleave_half) * expert_bytes + in_e;
                            ring.upload(dst + dst_off, std::span<const std::uint8_t>(p, take));
                            src_pos += take;
                            p += take;
                            rem -= take;
                        }
                        written += chunk.size();
                        return;
                    }
                    if (scale_dst == nullptr) {
                        ring.upload(dst + offset, chunk);
                        written += chunk.size();
                        return;
                    }
                    // Opt-in split-scale int4_g128 path: de-interleave 68 B/group -> 64 B nibbles + 4 B FP32 scale.
                    if (carry_len == 0U && (offset % g128::kRowBlockBytes == 0ULL) &&
                        (chunk.size() % g128::kRowBlockBytes == 0U)) {
                        const std::uint64_t group0 = offset / g128::kRowBlockBytes;
                        const std::size_t ngroups = chunk.size() / g128::kRowBlockBytes;
                        nibble_buf.resize(ngroups * g128::kCodeBytesPerGroup);
                        scale_buf.resize(ngroups);
                        if (!split_int4_g128_blocks(chunk, nibble_buf, scale_buf)) {
                            throw std::runtime_error("hy4 cuda loader: failed to split int4_g128 blocks for " + desc.name);
                        }
                        ring.upload(dst + group0 * g128::kCodeBytesPerGroup, nibble_buf);
                        ring.upload(scale_dst + group0 * sizeof(float),
                                    std::span<const std::uint8_t>(
                                        reinterpret_cast<const std::uint8_t*>(scale_buf.data()),
                                        ngroups * sizeof(float)));
                        written += chunk.size();
                        groups_uploaded += ngroups;
                        return;
                    }
                    if (offset != written) {
                        throw std::runtime_error("hy4 cuda loader: non-contiguous unaligned int4_g128 chunk for " +
                                                 desc.name);
                    }
                    std::size_t cur_off = 0U;
                    if (carry_len > 0U) {
                        const std::size_t need = g128::kRowBlockBytes - carry_len;
                        const std::size_t take = std::min(need, chunk.size());
                        std::memcpy(carry.data() + carry_len, chunk.data(), take);
                        carry_len += take;
                        cur_off += take;
                        if (carry_len == g128::kRowBlockBytes) {
                            std::array<std::uint8_t, g128::kCodeBytesPerGroup> one_nib{};
                            float one_scale = 0.0F;
                            if (!split_int4_g128_blocks(carry, one_nib, std::span<float>(&one_scale, 1U))) {
                                throw std::runtime_error("hy4 cuda loader: failed to split carried int4_g128 block for " +
                                                         desc.name);
                            }
                            ring.upload(dst + groups_uploaded * g128::kCodeBytesPerGroup, one_nib);
                            ring.upload(scale_dst + groups_uploaded * sizeof(float),
                                        std::span<const std::uint8_t>(
                                            reinterpret_cast<const std::uint8_t*>(&one_scale), sizeof(float)));
                            ++groups_uploaded;
                            carry_len = 0U;
                        }
                    }
                    const std::size_t rem = chunk.size() - cur_off;
                    const std::size_t full_groups = rem / g128::kRowBlockBytes;
                    if (full_groups > 0U) {
                        const std::size_t full_bytes = full_groups * g128::kRowBlockBytes;
                        nibble_buf.resize(full_groups * g128::kCodeBytesPerGroup);
                        scale_buf.resize(full_groups);
                        if (!split_int4_g128_blocks(chunk.subspan(cur_off, full_bytes), nibble_buf, scale_buf)) {
                            throw std::runtime_error("hy4 cuda loader: failed to split int4_g128 chunk for " + desc.name);
                        }
                        ring.upload(dst + groups_uploaded * g128::kCodeBytesPerGroup, nibble_buf);
                        ring.upload(scale_dst + groups_uploaded * sizeof(float),
                                    std::span<const std::uint8_t>(
                                        reinterpret_cast<const std::uint8_t*>(scale_buf.data()),
                                        full_groups * sizeof(float)));
                        groups_uploaded += full_groups;
                        cur_off += full_bytes;
                    }
                    const std::size_t tail = chunk.size() - cur_off;
                    if (tail > 0U) {
                        std::memcpy(carry.data(), chunk.data() + cur_off, tail);
                        carry_len = tail;
                    }
                    written += chunk.size();
                });
                if (written != desc.byte_size || carry_len != 0U) {
                    throw std::runtime_error("hy4 cuda loader: incomplete stream for " + desc.name);
                }
            }
            ring.sync();
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(err_mutex);
            if (!first_error) first_error = std::current_exception();
        }
    };

    if (n_threads == 1U) {
        worker_fn();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker_fn);
        for (auto& th : pool) th.join();
    }
    if (first_error) std::rethrow_exception(first_error);

    if (options.nvfp4_dense) {
#ifdef STRIX_HY4_CUDA_CORE
        if (!cc::nvfp4_supported())
            throw std::runtime_error("Hy4 NVFP4 dense requires a native CUDA image and matching device");
        static_assert(cc::kNvfp4MaxRows >= 16U);
        sum.nvfp4_cohort_max_rows = ::strix::envcfg::number<std::uint32_t>(
            "STRIX_HY4_CUDA_TURBO_MAX_ROWS", 8U, 8U, 16U);
        if (sum.nvfp4_cohort_max_rows != 8U && sum.nvfp4_cohort_max_rows != 16U)
            throw std::invalid_argument("STRIX_HY4_CUDA_TURBO_MAX_ROWS must be 8 or 16");
        std::size_t workspace_bytes = 0;
        std::vector<DeviceTensor*> compact;
        std::vector<std::uint64_t> tile_sizes;
        std::size_t scratch_bytes = 0;
        // Same trunk roles as kTurboDecodeQ6Set. Keep original operands for prefill.
        for (std::uint32_t layer = 0; layer < active_layers; ++layer) {
            for (const auto* role : {"attn_gate", "attn_output", "attn_q_a", "attn_q_b", "attn_kv_a_mqa",
                                     "indexer.attn_k", "indexer.attn_q_b", "ffn_gate_shexp", "ffn_up_shexp",
                                     "ffn_down_shexp", "ffn_routed_up", "ffn_routed_down"}) {
                const auto it = out->tensors_.find(blk(layer, role) + ".weight");
                if (it == out->tensors_.end()) continue;
                auto& t = it->second;
                if (t.dims.size() != 2 || t.dims[0] > UINT32_MAX || t.dims[1] > UINT32_MAX) continue;
                const auto in = static_cast<std::uint32_t>(t.dims[0]);
                const auto rows = static_cast<std::uint32_t>(t.dims[1]);
                if (!in || !rows || !cc::nvfp4_shape_ok(rows, in)) continue;
                const auto enc = resolve_head_encoding(t.encoding, t.ggml_type);
                if (enc != TensorEncoding::q8_0 && enc != TensorEncoding::bf16) continue;
                const auto n = std::size_t{rows} * in;
                const bool q8 = enc == TensorEncoding::q8_0;
                if (t.byte_size != (q8 ? n / 32 * 34 : n * 2))
                    throw std::runtime_error("Hy4 NVFP4 dense size mismatch: " + t.name);
                if (q8) scratch_bytes = std::max(scratch_bytes, n * 2);
                compact.push_back(&t);
                tile_sizes.push_back(cc::nvfp4_bytes(rows, in));
                // Reserve four simultaneous split-K jobs at the cohort limit before graph capture.
                t.nvfp4_splits = ::strix::split_k::Plan{}.splits(rows, in);
                workspace_bytes = std::max(workspace_bytes,
                    4 * sizeof(float) * sum.nvfp4_cohort_max_rows * rows * t.nvfp4_splits);
            }
        }
        if (compact.empty()) throw std::runtime_error("Hy4 NVFP4 dense found no eligible weights");
        auto& arena = out->nvfp4_arena_;
        const auto tiles = arena.plan(tile_sizes, options.max_slab_bytes, 256ULL);
        // Packing scratch dies before graph workspace allocation. Keep the driver cushion
        // in addition to the latter. The forward planner sizes KV and prefill after DFly.
        const std::size_t reserve_bytes = (1536ULL << 20) + workspace_bytes;
        const auto nvfp4_bytes = arena.allocated_bytes();
        std::size_t cuda_free = 0, total_bytes = 0;
        cuda_check(cudaMemGetInfo(&cuda_free, &total_bytes), "NVFP4 memory headroom");
        // Use the same PCI-matched physical budget as forward planning. WDDM can
        // exhaust the CUDA soft budget while physical memory is still available.
        NvmlMemInfo physical{};
#if defined(_WIN32)
        const bool use_nvml = !prop.tccDriver && nvml.query(physical) && physical.total &&
                              physical.free <= physical.total;
#else
        constexpr bool use_nvml = false;
#endif
        const auto free_bytes = use_nvml ? physical.free : cuda_free;
        const auto accounting = " free_bytes=" + std::to_string(free_bytes) +
            " source=" + (use_nvml ? "NVML" : "CUDA") + " cuda_free_bytes=" + std::to_string(cuda_free) +
            " nvfp4_bytes=" + std::to_string(nvfp4_bytes) + " scratch_bytes=" + std::to_string(scratch_bytes) +
            " reserve_bytes=" + std::to_string(reserve_bytes);
        cc::UniqueHandle<void*, cudaFree> scratch;
        const auto allocate_pack = [&]() {
            if (free_bytes < nvfp4_bytes ||
                free_bytes - nvfp4_bytes < std::max(reserve_bytes, scratch_bytes))
                throw DeviceOutOfMemory("insufficient CUDA memory headroom");
            arena.commit();
            if (scratch_bytes) {
                const auto err = cudaMalloc(scratch.put(), scratch_bytes);
                if (err == cudaErrorMemoryAllocation) throw DeviceOutOfMemory("NVFP4 BF16 scratch allocation failed");
                cuda_check(err, "NVFP4 BF16 scratch");
            }
        };
        // A physical snapshot cannot guarantee allocation. Only recover before
        // publishing any packed pointers, and only for the implicit TURBO route.
        bool allocated = false;
        try {
            allocate_pack();
            allocated = true;
        } catch (const DeviceOutOfMemory& e) {
            if (!options.nvfp4_dense_implicit)
                throw std::runtime_error("Hy4 NVFP4 dense: " + std::string(e.what()) + accounting);
            arena.release();
            if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
            std::fprintf(stderr, "Hy4 warning: skipping TURBO NVFP4 dense: %s%s\n", e.what(), accounting.c_str());
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) + accounting);
        }
        if (allocated) {
            std::fprintf(stderr, "Hy4 NVFP4 dense pack:%s\n", accounting.c_str());
            for (std::size_t i = 0; i < compact.size(); ++i) {
                auto& t = *compact[i];
                const void* src = t.data;
                if (resolve_head_encoding(t.encoding, t.ggml_type) == TensorEncoding::q8_0) {
                    const auto blocks = t.byte_size / 34;
                    dequant_q8_0_to_bf16_kernel<<<static_cast<unsigned>((blocks + 7) / 8), 256>>>(
                        static_cast<const std::uint8_t*>(src), static_cast<__nv_bfloat16*>(scratch.get()), blocks);
                    cuda_check(cudaGetLastError(), "NVFP4 Q8_0 to BF16");
                    src = scratch.get();
                }
                void* dst = arena.resolve(tiles[i]);
                cuda_check(cc::nvfp4_quantize_bf16(src, static_cast<std::uint32_t>(t.dims[1]),
                           static_cast<std::uint32_t>(t.dims[0]), dst, &t.nvfp4_scale, nullptr), "NVFP4 dense pack");
                t.nvfp4_data = dst;
            }
            cuda_check(cudaStreamSynchronize(nullptr), "NVFP4 dense ready");
            sum.nvfp4_dense_bytes = arena.requested_bytes();
            sum.trunk_allocated_bytes += arena.allocated_bytes();
            sum.trunk_slabs += arena.slab_count();
            sum.nvfp4_workspace_bytes = workspace_bytes;
        }
#else
        throw std::runtime_error("Hy4 NVFP4 dense requires CUDA core");
#endif
    }

    const auto t_trunk1 = std::chrono::steady_clock::now();
    sum.trunk_load_seconds = std::chrono::duration<double>(t_trunk1 - t_trunk0).count();
    if (sum.trunk_load_seconds > 0.0) {
        sum.trunk_gb_per_s = static_cast<double>(sum.trunk_requested_bytes) / (1e9 * sum.trunk_load_seconds);
    }

    sum.trunk_requested_bytes += sum.nvfp4_dense_bytes;
    cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo after trunk");
    sum.vram_free_after_trunk = static_cast<std::uint64_t>(free_b);
    sum.vram_free_after_dfly = sum.vram_free_after_trunk;
    if (NvmlMemInfo mi{}; nvml.query(mi)) {
        sum.nvml_used_after_trunk = mi.used;
        sum.nvml_free_after_trunk = mi.free;
        sum.nvml_used_after_dfly = mi.used;
        sum.nvml_free_after_dfly = mi.free;
    }

    out->bind_trunk_views(active_layers);

    // 5. Optional DFly2 v4.1 sidecar pack & upload (reusing hy4_dfly_pack.cpp).
    std::filesystem::path dfly_path = options.dfly_shard;
    if (options.load_dfly && dfly_path.empty()) {
        if (auto found = discover_dfly_shard(options.checkpoint_path)) {
            dfly_path = *found;
        }
    }
    if (options.load_dfly && !dfly_path.empty()) {
        const auto t_dp0 = std::chrono::steady_clock::now();
        bool shared_base_head = false;
        const auto geo = resolve_dfly_geometry(dfly_path, options.checkpoint_path, out->config_, shared_base_head);
        const std::uint32_t first_block = out->config_.layers + 1U;
        const bool use_lc = dfly_uses_logit_correction(geo);
        const bool full_lc = use_lc && ::strix::envcfg::flag("STRIX_HY4_DFLY_FULL_LC", true);
        const bool native_lc_int4 = full_lc && options.dfly_format == dfly::PackFormat::q8_0;
        const bool want_int4_draft_head = ::strix::envcfg::flag("STRIX_HY4_DFLY_INT4_HEAD", options.dfly_int4_head);
        auto weights = dfly::shard_weights(dfly_path);
        auto pack = dfly::build_pack(geo, *weights, first_block, options.dfly_format, options.dfly_confidence,
                                     native_lc_int4);
        weights.reset();  // Drop decoded FP32 host shard cache immediately before H2D upload.

        // Split [lc_gate; lc_up] [2*H, lc_ff] into hidden-half (*_h) and embed-half (*_e) [H, lc_ff]
        // so W_h @ lc_hnorm(y) is batched once across all k slots while W_e stays L2-resident on Blackwell.
        std::vector<dfly::PackTensor> upload_tensors;
        upload_tensors.reserve(pack.tensors.size() + 2U);
        for (auto& pt : pack.tensors) {
            if (use_lc && (pt.name == "dfly.lc_gate" || pt.name == "dfly.lc_up")) {
                if (pt.dims.size() != 2U || pt.dims[0] != 2ULL * geo.hidden || pt.dims[1] != geo.lc_ff) {
                    throw std::runtime_error("hy4 cuda loader: unexpected shape for " + pt.name);
                }
                const std::uint64_t full_row = pt.bytes.size() / geo.lc_ff;
                if ((full_row & 1ULL) != 0ULL || full_row * geo.lc_ff != pt.bytes.size()) {
                    throw std::runtime_error("hy4 cuda loader: misaligned half-row bytes for " + pt.name);
                }
                const std::uint64_t half_row = full_row / 2ULL;
                const std::size_t half_bytes = static_cast<std::size_t>(half_row * geo.lc_ff);
                dfly::PackTensor th{pt.name + "_h", pt.ggml_type, {geo.hidden, geo.lc_ff},
                                    std::vector<std::uint8_t>(half_bytes)};
                dfly::PackTensor te{pt.name + "_e", pt.ggml_type, {geo.hidden, geo.lc_ff},
                                    std::vector<std::uint8_t>(half_bytes)};
                for (std::uint64_t r = 0; r < geo.lc_ff; ++r) {
                    const std::uint8_t* src = pt.bytes.data() + r * full_row;
                    std::memcpy(th.bytes.data() + r * half_row, src, static_cast<std::size_t>(half_row));
                    std::memcpy(te.bytes.data() + r * half_row, src + half_row, static_cast<std::size_t>(half_row));
                }
                upload_tensors.push_back(std::move(th));
                upload_tensors.push_back(std::move(te));
                continue;
            }
            upload_tensors.push_back(std::move(pt));
        }

        const auto t_dp1 = std::chrono::steady_clock::now();
        sum.dfly_pack_seconds = std::chrono::duration<double>(t_dp1 - t_dp0).count();

        // Optional compact int4_g128 draft head view (STRIX_HY4_DFLY_INT4_HEAD=1, default false):
        // quantizes the shared base (or private DFly2) lm_head into 68 B/group int4_g128 (~197 MB vs 742 MB BF16,
        // saving ~545 MB reads per DFly2 block) in bounded host chunks and stores it in dfly_arena_.
        std::uint64_t int4_head_bytes = 0ULL;
        std::uint64_t int4_head_cols = 0ULL;
        std::uint64_t int4_head_rows = 0ULL;
        TensorEncoding int4_head_src_enc = TensorEncoding::ggml_raw;
        std::size_t int4_head_private_idx = std::numeric_limits<std::size_t>::max();
        if (want_int4_draft_head) {
            int4_head_cols = out->config_.hidden;
            int4_head_rows = out->config_.vocab;
            if (int4_head_cols == 0ULL || (int4_head_cols % g128::kGroupSize != 0ULL) || int4_head_rows == 0ULL) {
                throw std::runtime_error("hy4 cuda loader: STRIX_HY4_DFLY_INT4_HEAD requires hidden % 128 == 0");
            }
            int4_head_bytes = int4_head_rows * g128::row_block_bytes(static_cast<std::size_t>(int4_head_cols));
            if (geo.has_own_lm_head) {
                for (std::size_t i = 0U; i < upload_tensors.size(); ++i) {
                    if (upload_tensors[i].name == "dfly.lm_head") {
                        int4_head_private_idx = i;
                        int4_head_src_enc = resolve_head_encoding(TensorEncoding::ggml_raw, upload_tensors[i].ggml_type);
                        break;
                    }
                }
                if (int4_head_private_idx == std::numeric_limits<std::size_t>::max() ||
                    source_group_bytes_for_head(int4_head_src_enc) == 0U) {
                    throw std::runtime_error(
                        "hy4 cuda loader: STRIX_HY4_DFLY_INT4_HEAD requires BF16/F32/Q8_0 dfly.lm_head");
                }
            } else {
                const auto* base_head = source->find("output.weight");
                if (!base_head) {
                    throw std::runtime_error("hy4 cuda loader: STRIX_HY4_DFLY_INT4_HEAD missing base output.weight");
                }
                int4_head_src_enc = resolve_head_encoding(base_head->encoding, base_head->ggml_type);
                const std::size_t src_gbytes = source_group_bytes_for_head(int4_head_src_enc);
                const std::uint64_t expected_src_bytes =
                    int4_head_rows * (int4_head_cols / g128::kGroupSize) * src_gbytes;
                if (src_gbytes == 0U || base_head->byte_size != expected_src_bytes) {
                    throw std::runtime_error(
                        "hy4 cuda loader: STRIX_HY4_DFLY_INT4_HEAD requires BF16/F32/Q8_0 base output.weight");
                }
            }
        }

        std::vector<std::uint64_t> dfly_sizes;
        dfly_sizes.reserve(upload_tensors.size() + (want_int4_draft_head ? 1U : 0U));
        for (const auto& pt : upload_tensors) dfly_sizes.push_back(pt.bytes.size());
        const std::size_t int4_head_res_idx = dfly_sizes.size();
        if (want_int4_draft_head) dfly_sizes.push_back(int4_head_bytes);
        const auto dfly_res = out->dfly_arena_.plan(dfly_sizes, options.max_slab_bytes, 256ULL);
        out->dfly_arena_.commit();
        sum.dfly_requested_bytes = out->dfly_arena_.requested_bytes();
        sum.dfly_allocated_bytes = out->dfly_arena_.allocated_bytes();
        sum.dfly_slabs = out->dfly_arena_.slab_count();

        Hy4CudaDflyWeights dw{};
        dw.shard_path = dfly_path;
        dw.geometry = geo;
        dw.format = options.dfly_format;
        dw.first_block = first_block;
        dw.has_confidence = options.dfly_confidence;
        dw.shared_base_head = shared_base_head;
        dw.full_lc = full_lc;

        const auto t_du0 = std::chrono::steady_clock::now();
        PinnedUploadRing ring(options.staging_bytes_per_thread);
        for (std::size_t i = 0; i < upload_tensors.size(); ++i) {
            const auto& pt = upload_tensors[i];
            if (options.dfly_confidence && pt.name == "dfly.confidence.bias" && pt.bytes.size() == sizeof(float)) {
                std::memcpy(&dw.confidence_bias, pt.bytes.data(), sizeof(float));
            }
            if (use_lc && pt.name == "dfly.lc_slot_scale") {
                if (pt.bytes.size() != std::size_t{geo.lc_slots} * sizeof(float)) {
                    throw std::runtime_error("hy4 cuda loader: dfly.lc_slot_scale byte size mismatch");
                }
                dw.lc_slot_scale_host.resize(geo.lc_slots);
                std::memcpy(dw.lc_slot_scale_host.data(), pt.bytes.data(), pt.bytes.size());
            }
            void* dst = out->dfly_arena_.resolve(dfly_res[i]);
            if (!pt.bytes.empty()) {
                ring.upload(static_cast<std::uint8_t*>(dst), pt.bytes);
            }
            TensorEncoding enc = TensorEncoding::ggml_raw;
            if (pt.ggml_type == dfly::kGgmlF32) enc = TensorEncoding::f32;
            else if (pt.ggml_type == dfly::kGgmlBf16) enc = TensorEncoding::bf16;
            else if (pt.ggml_type == dfly::kGgmlQ8_0) enc = TensorEncoding::q8_0;
            else if (pt.ggml_type == dfly::kGgmlInt4G128) enc = TensorEncoding::int4_g128;
            out->tensors_.emplace(pt.name, DeviceTensor{pt.name, dst, enc, pt.ggml_type, pt.dims, pt.bytes.size()});
            sum.dfly.bytes += pt.bytes.size();
            ++sum.dfly.tensors;
        }
        if (want_int4_draft_head) {
            auto* head_dst = static_cast<std::uint8_t*>(out->dfly_arena_.resolve(dfly_res[int4_head_res_idx]));
            const std::size_t src_gbytes = source_group_bytes_for_head(int4_head_src_enc);
            constexpr std::size_t kBatchGroups = 65536U;  // ~16 MiB BF16 -> 4.45 MiB int4_g128 staging
            const std::size_t batch_src_bytes = kBatchGroups * src_gbytes;
            std::vector<std::uint8_t> out_chunk;
            std::uint64_t dst_off = 0ULL;

            const auto flush_groups = [&](std::span<const std::uint8_t> grp_src) {
                const std::size_t ngroups = grp_src.size() / src_gbytes;
                if (ngroups == 0U) return;
                out_chunk.resize(ngroups * g128::kRowBlockBytes);
                if (!quantize_encoded_groups_parallel(int4_head_src_enc, grp_src, out_chunk, n_threads)) {
                    throw std::runtime_error("hy4 cuda loader: non-finite weight while quantizing dfly.lm_head_int4");
                }
                if (dst_off > int4_head_bytes || out_chunk.size() > int4_head_bytes - dst_off) {
                    throw std::runtime_error("hy4 cuda loader: dfly.lm_head_int4 upload overflow");
                }
                ring.upload(head_dst + dst_off, out_chunk);
                dst_off += out_chunk.size();
            };

            if (int4_head_private_idx != std::numeric_limits<std::size_t>::max()) {
                const auto& src_bytes = upload_tensors[int4_head_private_idx].bytes;
                if (src_bytes.size() % src_gbytes != 0U) {
                    throw std::runtime_error("hy4 cuda loader: misaligned dfly.lm_head bytes for int4_g128 draft head");
                }
                for (std::size_t pos = 0U; pos < src_bytes.size(); pos += batch_src_bytes) {
                    const std::size_t n = std::min(batch_src_bytes, src_bytes.size() - pos);
                    flush_groups(std::span<const std::uint8_t>(src_bytes.data() + pos, n));
                }
            } else {
                std::vector<std::uint8_t> stage;
                stage.reserve(batch_src_bytes + src_gbytes);
                std::uint64_t expected_in_off = 0ULL;
                source->stream_tensor("output.weight", [&](std::uint64_t offset, std::span<const std::uint8_t> chunk) {
                    if (offset != expected_in_off) {
                        throw std::runtime_error(
                            "hy4 cuda loader: non-contiguous output.weight stream while building dfly.lm_head_int4");
                    }
                    expected_in_off += chunk.size();
                    if (chunk.empty()) return;
                    const std::size_t old_sz = stage.size();
                    stage.resize(old_sz + chunk.size());
                    std::memcpy(stage.data() + old_sz, chunk.data(), chunk.size());
                    if (stage.size() >= batch_src_bytes) {
                        const std::size_t full_bytes = (stage.size() / src_gbytes) * src_gbytes;
                        flush_groups(std::span<const std::uint8_t>(stage.data(), full_bytes));
                        const std::size_t tail = stage.size() - full_bytes;
                        if (tail > 0U) {
                            std::memmove(stage.data(), stage.data() + full_bytes, tail);
                        }
                        stage.resize(tail);
                    }
                });
                if (!stage.empty()) {
                    if (stage.size() % src_gbytes != 0U) {
                        throw std::runtime_error("hy4 cuda loader: misaligned trailing output.weight bytes");
                    }
                    flush_groups(stage);
                }
            }
            if (dst_off != int4_head_bytes) {
                throw std::runtime_error("hy4 cuda loader: incomplete dfly.lm_head_int4 quantization");
            }
            out->tensors_.emplace(
                "dfly.lm_head_int4",
                DeviceTensor{"dfly.lm_head_int4", head_dst, TensorEncoding::int4_g128, dfly::kGgmlInt4G128,
                             {int4_head_cols, int4_head_rows}, int4_head_bytes});
            sum.dfly.bytes += int4_head_bytes;
            ++sum.dfly.tensors;
            sum.dfly_int4_head = true;
            sum.dfly_int4_head_bytes = int4_head_bytes;
        }
        ring.sync();
        const auto t_du1 = std::chrono::steady_clock::now();
        sum.dfly_upload_seconds = std::chrono::duration<double>(t_du1 - t_du0).count();

        out->dfly_ = std::move(dw);
        out->bind_dfly_views();

        cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo after dfly");
        sum.vram_free_after_dfly = static_cast<std::uint64_t>(free_b);
        if (NvmlMemInfo mi{}; nvml.query(mi)) {
            sum.nvml_used_after_dfly = mi.used;
            sum.nvml_free_after_dfly = mi.free;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    sum.total_seconds = std::chrono::duration<double>(t_end - t_start).count();
    if (sum.total_seconds > 0.0) {
        sum.total_gb_per_s = static_cast<double>(sum.total_resident_bytes()) / (1e9 * sum.total_seconds);
    }

    const auto mem_after = query_process_memory_bytes();
    sum.host_rss_after = mem_after.current_rss_bytes;
    sum.host_peak_rss = mem_after.peak_rss_bytes;
    sum.host_avail_after = engram::available_host_memory_bytes();

    return out;
}

void Hy4CudaForwardScaffold::init_engram_reader(bool direct_io,
                                                unsigned threads,
                                                std::optional<std::uint64_t> payload_cache_bytes) {
    if (engram_tables_.empty()) {
        throw std::runtime_error("hy4 cuda loader: checkpoint has no Engram tables");
    }
    const std::uint64_t budget =
        payload_cache_bytes.has_value() ? *payload_cache_bytes : engram::default_payload_cache_budget();
    const engram::ReaderOptions ro{
        .row_bytes = engram_tables_.row_format.bytes(),
        .threads = std::clamp(threads, 1U, 256U),
        .direct_io = direct_io,
        .payload_cache_bytes = budget,
        .ring_io = true,
        .ring_depth = 256U,
        .cache_i8_bf16 = false,
        .disk_row_scale = engram_tables_.row_format.scale,
    };
    if (engram_tables_.tables.size() == 1U) {
        engram_reader_ = std::make_unique<engram::RowReader>(engram_tables_.tables.front().file, engram_tables_.tables, ro);
    } else {
        engram_reader_ = std::make_unique<engram::RowReader>(engram_tables_.tables, ro);
    }
}

EngramSmokeReport Hy4CudaForwardScaffold::verify_engram_reader(const EngramSmokeConfig& cfg) {
    if (engram_tables_.empty()) {
        throw std::runtime_error("hy4 cuda loader: checkpoint has no Engram tables");
    }

    EngramSmokeReport rep{};
    rep.shard_count = engram_tables_.tables.size();
    rep.row_bytes = engram_tables_.row_format.bytes();
    rep.host_avail_bytes = engram::available_host_memory_bytes();
    rep.cache_budget_bytes =
        cfg.payload_cache_bytes.has_value() ? *cfg.payload_cache_bytes : engram::default_payload_cache_budget();
    for (const auto& t : engram_tables_.tables) {
        rep.total_table_rows += t.rows;
        rep.total_table_bytes += t.rows * std::uint64_t{rep.row_bytes};
        rep.shard_paths.push_back(t.file);
    }

    init_engram_reader(cfg.direct_io, cfg.reader_threads, rep.cache_budget_bytes);
    rep.direct_io_active = engram_reader_->direct_io();

    // Build test requests covering every shard:
    //   1. Boundary rows: row 0 and last row (rows - 1) of every shard.
    //   2. Page-straddling rows: rows whose [offset, offset + row_bytes) crosses a 4096 B page boundary
    //      (critical for Windows FILE_FLAG_NO_BUFFERING 2-page alignment handling).
    //   3. Deterministic PRNG rows spread uniformly across all shards.
    std::vector<engram::RowRequest> reqs;
    reqs.reserve(static_cast<std::size_t>(cfg.random_samples) + engram_tables_.tables.size() * 4U);

    constexpr std::uint64_t kPage = 4096ULL;
    for (std::uint32_t ti = 0; ti < engram_tables_.tables.size(); ++ti) {
        const auto& t = engram_tables_.tables[ti];
        if (t.rows == 0ULL) continue;
        reqs.push_back(engram::RowRequest{ti, 0ULL});
        ++rep.boundary_rows;
        if (t.rows > 1ULL) {
            reqs.push_back(engram::RowRequest{ti, t.rows - 1ULL});
            ++rep.boundary_rows;
        }
        // Find a row near the start that straddles a 4 KiB page boundary.
        for (std::uint64_t r = 1ULL; r < std::min<std::uint64_t>(t.rows, 256ULL); ++r) {
            const std::uint64_t off = t.file_offset + r * rep.row_bytes;
            if ((off % kPage) + rep.row_bytes > kPage) {
                reqs.push_back(engram::RowRequest{ti, r});
                ++rep.page_straddling_rows;
                break;
            }
        }
    }

    std::mt19937_64 rng(cfg.seed);
    for (std::uint32_t i = 0; i < cfg.random_samples; ++i) {
        const auto ti = static_cast<std::uint32_t>(i % engram_tables_.tables.size());
        const auto& t = engram_tables_.tables[ti];
        std::uniform_int_distribution<std::uint64_t> dist(0ULL, t.rows - 1ULL);
        const std::uint64_t r = dist(rng);
        const std::uint64_t off = t.file_offset + r * rep.row_bytes;
        if ((off % kPage) + rep.row_bytes > kPage) ++rep.page_straddling_rows;
        reqs.push_back(engram::RowRequest{ti, r});
    }

    rep.rows_tested = static_cast<std::uint32_t>(reqs.size());
    std::vector<std::uint8_t> cold_out(reqs.size() * rep.row_bytes);
    std::vector<std::uint8_t> warm_out(reqs.size() * rep.row_bytes);
    std::vector<std::uint8_t> ref_row(rep.row_bytes);

    // Cold pass: exercises Windows FILE_FLAG_NO_BUFFERING direct reads + CLOCK payload insertion.
    const auto tc0 = std::chrono::steady_clock::now();
    engram_reader_->read(reqs, cold_out);
    const auto tc1 = std::chrono::steady_clock::now();
    rep.cold_read_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    rep.cold_stats = engram_reader_->stats();

    // Warm pass: exercises CLOCK payload cache hits for the same batch.
    const auto tw0 = std::chrono::steady_clock::now();
    engram_reader_->read(reqs, warm_out);
    const auto tw1 = std::chrono::steady_clock::now();
    rep.warm_read_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    rep.warm_stats = engram_reader_->stats();
    rep.cache_capacity_rows = rep.warm_stats.cache_capacity;
    rep.cache_storage_bytes = rep.warm_stats.cache_storage_bytes;

    // Independent byte-for-byte memcmp verification against buffered std::ifstream reads.
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const auto& r = reqs[i];
        const auto& t = engram_tables_.tables[r.table];
        const std::uint64_t off = t.file_offset + r.row * rep.row_bytes;
        read_file_exact_ref(t.file, off, ref_row);
        if (std::memcmp(cold_out.data() + i * rep.row_bytes, ref_row.data(), rep.row_bytes) != 0) {
            ++rep.cold_memcmp_mismatches;
        }
        if (std::memcmp(warm_out.data() + i * rep.row_bytes, ref_row.data(), rep.row_bytes) != 0) {
            ++rep.warm_memcmp_mismatches;
        }
    }

    return rep;
}

std::vector<KvCacheBudgetRow> Hy4CudaForwardScaffold::kv_budget_table(std::uint32_t max_rows) const {
    constexpr std::array<std::uint32_t, 6> kContexts = {4096U, 16384U, 32768U, 65536U, 131072U, 262144U};
    std::vector<KvCacheBudgetRow> table;
    table.reserve(kContexts.size());
    for (const std::uint32_t ctx : kContexts) {
        table.push_back(estimate_kv_cache_budget(config_, ctx, max_rows, summary_.effective_free_vram_bytes()));
    }
    return table;
}

}  // namespace strix::hy4::cuda_backend
