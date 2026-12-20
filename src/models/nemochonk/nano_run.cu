// Standalone multi-shard GGUF v3 resident runner for NemoChonk-Nano-95B-A7B-Preview.
// Reads ONLY {F32, BF16, MXFP4} directly from GGUF shards with zero disk repack.
// Reuses include/strix/exec/gpu_rows.cuh kernels and is portable across CUDA (sm_120a)
// and HIP (gfx1151, 1x and 2x Strix Halo).

#include "nano_mtp.cuh"
#include "nano_perf.cuh"
#include "strix/exec/gpu_rows.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define STRIX_NANO_API(x) hip##x
#else
#include <cuda_runtime.h>
#define STRIX_NANO_API(x) cuda##x
#endif

namespace strix::nemochonk::nano {
namespace gpu = exec::gpu_rows;
namespace sf = weight::scalar_float;
using Byte = std::uint8_t;
using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// GGUF v3 types and minimal multi-shard reader
// ---------------------------------------------------------------------------
enum class GgmlType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    BF16 = 30,
    MXFP4 = 39,
};

inline const char *type_name(GgmlType t) {
    switch (t) {
    case GgmlType::F32:
        return "F32";
    case GgmlType::F16:
        return "F16";
    case GgmlType::BF16:
        return "BF16";
    case GgmlType::MXFP4:
        return "MXFP4";
    default:
        return "UNKNOWN";
    }
}

inline size_t tensor_bytes(const std::vector<std::uint64_t> &dims, GgmlType t) {
    size_t n = 1;
    for (auto d : dims) {
        if (d == 0)
            throw std::runtime_error("zero tensor dim");
        if (n > SIZE_MAX / size_t(d))
            throw std::runtime_error("tensor element overflow");
        n *= size_t(d);
    }
    switch (t) {
    case GgmlType::F32:
        return n * 4;
    case GgmlType::F16:
    case GgmlType::BF16:
        return n * 2;
    case GgmlType::MXFP4:
        if (n % 32 != 0)
            throw std::runtime_error("MXFP4 element count not divisible by 32");
        return (n / 32) * 17;
    default:
        throw std::runtime_error("unsupported GGUF tensor type");
    }
}

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type = GgmlType::F32;
    std::uint64_t rel_offset = 0;
    std::uint64_t abs_offset = 0;
    size_t nbytes = 0;
    size_t shard_idx = 0;
    bool in_bounds = false;
    bool head_nonzero = false;
};

struct ShardMeta {
    std::string path;
    std::uint64_t file_size = 0;
    std::uint64_t data_start = 0;
    std::uint64_t expected_end = 0;
    std::uint32_t alignment = 32;
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
    size_t count_f32 = 0;
    size_t count_bf16 = 0;
    size_t count_mxfp4 = 0;
    size_t count_zero_head = 0;
    size_t count_past_eof = 0;
};

struct ModelConfig {
    unsigned n_layers = 40;
    unsigned hidden = 3072;
    unsigned vocab = 262144;
    unsigned hc_count = 3;
    unsigned attn_heads = 16;
    unsigned kv_heads = 1;
    unsigned head_dim = 256;
    unsigned idx_heads = 4;
    unsigned idx_dim = 128;
    unsigned idx_top_k = 2048;
    unsigned gdp_heads = 24;
    unsigned gdp_k = 128;
    unsigned gdp_v = 64;
    unsigned gdp_r = 3;
    unsigned gdp_t = 4;
    unsigned experts = 512;
    unsigned top_k = 10;
    unsigned latent = 768;
    float expert_scale = 3.16f;
    float expert_clamp = 16.0f;
    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;
    unsigned bos_id = 1;
    unsigned eos_id = 2;
};

namespace gguf_io {
template <class T> T read_pod(std::ifstream &f) {
    T v{};
    if (!f.read(reinterpret_cast<char *>(&v), sizeof(T)))
        throw std::runtime_error("unexpected EOF reading GGUF header");
    return v;
}
inline std::string read_str(std::ifstream &f) {
    auto n = read_pod<std::uint64_t>(f);
    if (n > (1ULL << 28))
        throw std::runtime_error("GGUF string too large");
    std::string s(size_t(n), '\0');
    if (n && !f.read(s.data(), std::streamsize(n)))
        throw std::runtime_error("unexpected EOF reading GGUF string");
    return s;
}
inline void skip_val(std::ifstream &f, std::uint32_t vt) {
    switch (vt) {
    case 0:
    case 1:
    case 7:
        f.seekg(1, std::ios::cur);
        return;
    case 2:
    case 3:
        f.seekg(2, std::ios::cur);
        return;
    case 4:
    case 5:
    case 6:
        f.seekg(4, std::ios::cur);
        return;
    case 10:
    case 11:
    case 12:
        f.seekg(8, std::ios::cur);
        return;
    case 8: {
        auto n = read_pod<std::uint64_t>(f);
        f.seekg(std::streamoff(n), std::ios::cur);
        return;
    }
    case 9: {
        auto et = read_pod<std::uint32_t>(f);
        auto len = read_pod<std::uint64_t>(f);
        if (et <= 7 && et != 8) {
            static const size_t kSz[8] = {1, 1, 2, 2, 4, 4, 4, 1};
            f.seekg(std::streamoff(len * kSz[et]), std::ios::cur);
        } else if (et >= 10 && et <= 12) {
            f.seekg(std::streamoff(len * 8), std::ios::cur);
        } else {
            for (std::uint64_t i = 0; i < len; ++i)
                skip_val(f, et);
        }
        return;
    }
    default:
        throw std::runtime_error("unknown GGUF value type " + std::to_string(vt));
    }
}
inline std::uint64_t read_uint_val(std::ifstream &f, std::uint32_t vt) {
    switch (vt) {
    case 4:
        return read_pod<std::uint32_t>(f);
    case 5:
        return static_cast<std::uint64_t>(read_pod<std::int32_t>(f));
    case 10:
        return read_pod<std::uint64_t>(f);
    case 11:
        return static_cast<std::uint64_t>(read_pod<std::int64_t>(f));
    default:
        skip_val(f, vt);
        return 0;
    }
}
inline float read_float_val(std::ifstream &f, std::uint32_t vt) {
    switch (vt) {
    case 6:
        return read_pod<float>(f);
    case 12:
        return static_cast<float>(read_pod<double>(f));
    default:
        skip_val(f, vt);
        return 0.f;
    }
}
} // namespace gguf_io

struct GgufSet {
    ModelConfig cfg;
    std::vector<ShardMeta> shards;
    std::map<std::string, TensorInfo> tensors;
    std::vector<std::string> vocab_tokens;

    void parse_shard(const std::string &path, bool read_vocab, bool probe_heads) {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot open shard: " + path);
        f.seekg(0, std::ios::end);
        const std::uint64_t file_size = std::uint64_t(f.tellg());
        f.seekg(0, std::ios::beg);

        char magic[4]{};
        f.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0)
            throw std::runtime_error("invalid GGUF magic in " + path);
        const auto ver = gguf_io::read_pod<std::uint32_t>(f);
        if (ver != 3)
            throw std::runtime_error("expected GGUF v3, got v" + std::to_string(ver));

        ShardMeta meta;
        meta.path = path;
        meta.file_size = file_size;
        meta.tensor_count = gguf_io::read_pod<std::uint64_t>(f);
        meta.kv_count = gguf_io::read_pod<std::uint64_t>(f);

        for (std::uint64_t i = 0; i < meta.kv_count; ++i) {
            auto key = gguf_io::read_str(f);
            auto vt = gguf_io::read_pod<std::uint32_t>(f);
            if (key == "general.alignment") {
                meta.alignment = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.block_count") {
                cfg.n_layers = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.embedding_length") {
                cfg.hidden = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.vocab_size") {
                cfg.vocab = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.hyper_connection.count") {
                cfg.hc_count = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.attention.head_count") {
                cfg.attn_heads = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.attention.key_length") {
                cfg.head_dim = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.attention.indexer.head_count") {
                cfg.idx_heads = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.attention.indexer.key_length") {
                cfg.idx_dim = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.attention.indexer.top_k") {
                cfg.idx_top_k = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.ssm.group_count") {
                cfg.gdp_heads = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.ssm.state_size") {
                cfg.gdp_k = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.ssm.conv_kernel") {
                cfg.gdp_t = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.expert_count") {
                cfg.experts = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.expert_used_count") {
                cfg.top_k = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.moe_latent_size") {
                cfg.latent = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "nemochonk.expert_weights_scale") {
                cfg.expert_scale = gguf_io::read_float_val(f, vt);
            } else if (key == "nemochonk.attention.layer_norm_rms_epsilon") {
                cfg.rms_eps = gguf_io::read_float_val(f, vt);
            } else if (key == "nemochonk.attention.layer_norm_epsilon") {
                cfg.ln_eps = gguf_io::read_float_val(f, vt);
            } else if (key == "tokenizer.ggml.bos_token_id") {
                cfg.bos_id = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (key == "tokenizer.ggml.eos_token_id") {
                cfg.eos_id = unsigned(gguf_io::read_uint_val(f, vt));
            } else if (read_vocab && key == "tokenizer.ggml.tokens" && vt == 9) {
                auto et = gguf_io::read_pod<std::uint32_t>(f);
                auto len = gguf_io::read_pod<std::uint64_t>(f);
                if (et == 8) {
                    vocab_tokens.reserve(size_t(len));
                    for (std::uint64_t j = 0; j < len; ++j)
                        vocab_tokens.push_back(gguf_io::read_str(f));
                } else {
                    for (std::uint64_t j = 0; j < len; ++j)
                        gguf_io::skip_val(f, et);
                }
            } else {
                gguf_io::skip_val(f, vt);
            }
        }

        const size_t shard_idx = shards.size();
        std::vector<TensorInfo> local;
        local.reserve(size_t(meta.tensor_count));
        for (std::uint64_t i = 0; i < meta.tensor_count; ++i) {
            TensorInfo ti;
            ti.name = gguf_io::read_str(f);
            auto nd = gguf_io::read_pod<std::uint32_t>(f);
            ti.dims.resize(nd);
            for (std::uint32_t d = 0; d < nd; ++d)
                ti.dims[d] = gguf_io::read_pod<std::uint64_t>(f);
            auto raw_type = gguf_io::read_pod<std::uint32_t>(f);
            ti.type = static_cast<GgmlType>(raw_type);
            ti.rel_offset = gguf_io::read_pod<std::uint64_t>(f);
            ti.shard_idx = shard_idx;
            ti.nbytes = tensor_bytes(ti.dims, ti.type);
            switch (ti.type) {
            case GgmlType::F32:
                ++meta.count_f32;
                break;
            case GgmlType::BF16:
                ++meta.count_bf16;
                break;
            case GgmlType::MXFP4:
                ++meta.count_mxfp4;
                break;
            default:
                throw std::runtime_error("unsupported tensor dtype " + std::to_string(raw_type) + " on " +
                                         ti.name);
            }
            local.push_back(std::move(ti));
        }

        const std::uint64_t pos = std::uint64_t(f.tellg());
        const std::uint64_t a = meta.alignment ? meta.alignment : 32;
        meta.data_start = ((pos + a - 1) / a) * a;
        meta.expected_end = meta.data_start;

        for (auto &ti : local) {
            ti.abs_offset = meta.data_start + ti.rel_offset;
            const std::uint64_t end = ti.abs_offset + ti.nbytes;
            meta.expected_end = std::max(meta.expected_end, end);
            ti.in_bounds = (end <= file_size);
            if (!ti.in_bounds)
                ++meta.count_past_eof;
            if (probe_heads && ti.abs_offset < file_size) {
                f.clear();
                f.seekg(std::streamoff(ti.abs_offset), std::ios::beg);
                Byte buf[64]{};
                size_t want = std::min<size_t>(sizeof(buf), std::min<size_t>(ti.nbytes, size_t(file_size - ti.abs_offset)));
                f.read(reinterpret_cast<char *>(buf), std::streamsize(want));
                for (size_t b = 0; b < want; ++b)
                    if (buf[b] != 0) {
                        ti.head_nonzero = true;
                        break;
                    }
                if (!ti.head_nonzero)
                    ++meta.count_zero_head;
            }
            tensors.emplace(ti.name, std::move(ti));
        }
        shards.push_back(std::move(meta));
    }

    bool all_intact() const {
        for (const auto &s : shards) {
            if (s.file_size < s.expected_end || s.count_past_eof > 0)
                return false;
        }
        return true;
    }

    const TensorInfo *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

// ---------------------------------------------------------------------------
// Portable CUDA/HIP kernels for resident execution
// ---------------------------------------------------------------------------
__global__ void hc_read_kernel(const float *lanes, const float *w, float *out, unsigned H, unsigned n_lanes) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H)
        return;
    float s = 0.f;
    for (unsigned i = 0; i < n_lanes; ++i)
        s += w[i] * lanes[size_t(i) * H + j];
    out[j] = s;
}

__global__ void hc_write_kernel(float *lanes, const float *mix, const float *w, const float *y, unsigned H,
                                unsigned n_lanes) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H)
        return;
    float old[8];
    for (unsigned i = 0; i < n_lanes; ++i)
        old[i] = lanes[size_t(i) * H + j];
    for (unsigned i = 0; i < n_lanes; ++i) {
        float acc = w[i] * y[j];
        for (unsigned k = 0; k < n_lanes; ++k)
            acc += mix[i * n_lanes + k] * old[k];
        lanes[size_t(i) * H + j] = acc;
    }
}

__global__ void add_vec_kernel(float *dst, const float *src, unsigned n) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        dst[j] += src[j];
}

__global__ void replicate_lanes_kernel(const float *emb, float *lanes, unsigned H, unsigned n_lanes) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H)
        return;
    float v = emb[j];
    for (unsigned i = 0; i < n_lanes; ++i)
        lanes[size_t(i) * H + j] = v;
}

__global__ void pack_gdp_qkv_kernel(const float *q, const float *k, const float *v, const float *tc,
                                    const float *beta_rh, float *out_qkv, float *out_taps, float *out_beta,
                                    unsigned heads) {
    // K=128, V=64, R=3, T=4 -> W = 704, q_w = 128, k_w = 384, v_w = 192.
    // GGUF stores ssm_conv1d as [Q | K | V] and stores K, V, and beta reflection-major [R, H, *],
    // while gpu_rows::recurrence expects head-major [H, Q | R*K | R*V] and beta [H, R].
    constexpr unsigned KD = 128, VD = 64, R = 3, QW = 128, KW = 384, W = 704, T = 4;
    unsigned h = blockIdx.x;
    if (h >= heads)
        return;
    if (threadIdx.x < R)
        out_beta[h * R + threadIdx.x] = beta_rh[threadIdx.x * heads + h];
    for (unsigned i = threadIdx.x; i < W; i += blockDim.x) {
        unsigned dst = h * W + i;
        float val;
        unsigned src;
        if (i < QW) {
            src = h * QW + i;
            val = q[src];
        } else if (i < QW + KW) {
            unsigned ki = i - QW;
            unsigned r = ki / KD, d = ki % KD;
            unsigned koff = (r * heads + h) * KD + d;
            src = heads * QW + koff;
            val = k[koff];
        } else {
            unsigned vi = i - QW - KW;
            unsigned r = vi / VD, d = vi % VD;
            unsigned voff = (r * heads + h) * VD + d;
            src = heads * (QW + KW) + voff;
            val = v[voff];
        }
        out_qkv[dst] = val;
        for (unsigned t = 0; t < T; ++t)
            out_taps[dst * T + t] = tc[src * T + t];
    }
}

__global__ void bf16_row_to_f32(const std::uint16_t *src, float *dst, unsigned n) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        dst[j] = sf::u2f(unsigned(src[j]) << 16U);
}

__global__ void copy_vec_kernel(const float *src, float *dst, unsigned n) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        dst[j] = src[j];
}

__global__ void check_finite_kernel(const float *x, unsigned n, unsigned *bad) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && !isfinite(x[j]))
        atomicExch(bad, 1U);
}

// ---------------------------------------------------------------------------
// Resident weight storage on device (native GGUF {F32, BF16, MXFP4} bytes)
// ---------------------------------------------------------------------------
struct ResidentTensor {
    const TensorInfo *info = nullptr;
    std::unique_ptr<gpu::Buffer<Byte>> dev;
};

struct ResidentStore {
    std::map<std::string, ResidentTensor> map;
    size_t total_bytes = 0;

    void load_shard(const GgufSet &set, size_t shard_idx, bool skip_invalid = false,
                    size_t chunk_bytes = 64ULL << 20) {
        const auto &meta = set.shards.at(shard_idx);
        std::ifstream f(meta.path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot open shard for upload: " + meta.path);

        // Sort tensors by file offset for sequential NVMe read throughput.
        std::vector<const TensorInfo *> list;
        for (const auto &[_, ti] : set.tensors) {
            if (ti.shard_idx == shard_idx)
                list.push_back(&ti);
        }
        std::sort(list.begin(), list.end(),
                  [](const TensorInfo *a, const TensorInfo *b) { return a->abs_offset < b->abs_offset; });

        std::vector<Byte> stage(chunk_bytes);
        for (const TensorInfo *ti : list) {
            if (!ti->in_bounds) {
                if (skip_invalid)
                    continue;
                throw std::runtime_error("tensor past EOF: " + ti->name);
            }
            auto buf = std::make_unique<gpu::Buffer<Byte>>(ti->nbytes);
            f.seekg(std::streamoff(ti->abs_offset), std::ios::beg);
            size_t done = 0;
            while (done < ti->nbytes) {
                size_t step = std::min(chunk_bytes, ti->nbytes - done);
                if (!f.read(reinterpret_cast<char *>(stage.data()), std::streamsize(step)))
                    throw std::runtime_error("short read on tensor " + ti->name);
                gpu::check(STRIX_NANO_API(Memcpy)(buf->p + done, stage.data(), step,
                                                  STRIX_NANO_API(MemcpyHostToDevice)));
                done += step;
            }
            total_bytes += ti->nbytes;
            map.emplace(ti->name, ResidentTensor{ti, std::move(buf)});
        }
    }

    void load_shard_fast(const GgufSet &set, size_t shard_idx, bool skip_invalid = false,
                         size_t chunk_bytes = 64ULL << 20) {
        const auto &meta = set.shards.at(shard_idx);
        std::vector<const TensorInfo *> list;
        for (const auto &[_, ti] : set.tensors) {
            if (ti.shard_idx == shard_idx)
                list.push_back(&ti);
        }
        std::sort(list.begin(), list.end(),
                  [](const TensorInfo *a, const TensorInfo *b) { return a->abs_offset < b->abs_offset; });
        total_bytes += perf::load_shard_pinned_async(
            meta.path, list,
            [&](const TensorInfo *ti) -> Byte * {
                auto buf = std::make_unique<gpu::Buffer<Byte>>(ti->nbytes);
                Byte *p = buf->p;
                map.emplace(ti->name, ResidentTensor{ti, std::move(buf)});
                return p;
            },
            skip_invalid, chunk_bytes);
    }

    const ResidentTensor &req(const std::string &name) const {
        auto it = map.find(name);
        if (it == map.end())
            throw std::runtime_error("missing resident tensor: " + name);
        return it->second;
    }

    const float *f32(const std::string &name) const {
        const auto &t = req(name);
        if (t.info->type != GgmlType::F32)
            throw std::runtime_error("expected F32 tensor: " + name);
        return reinterpret_cast<const float *>(t.dev->p);
    }

    const void *mat_ptr(const std::string &name, GgmlType &out_type) const {
        const auto &t = req(name);
        out_type = t.info->type;
        return t.dev->p;
    }
};

// Dispatch resident matvec using vectorized nano_perf kernels or legacy gpu_rows::matvec
inline void launch_matvec(const ResidentStore &store, const std::string &name, const float *x, float *y,
                          unsigned k, unsigned rows, float clamp = -1.f, bool fast = true,
                          STRIX_NANO_API(Stream_t) stream = nullptr) {
    GgmlType type{};
    const void *w = store.mat_ptr(name, type);
    if (fast) {
        if (type == GgmlType::BF16)
            perf::launch_matvec_bf16(w, x, y, k, rows, clamp, stream);
        else if (type == GgmlType::F32)
            perf::launch_matvec_f32(w, x, y, k, rows, clamp, stream);
        else if (type == GgmlType::MXFP4)
            perf::launch_matvec_b17(w, x, y, k, rows, clamp, stream);
        else
            throw std::runtime_error("unsupported matvec dtype for " + name);
        return;
    }
    if (type == GgmlType::BF16)
        gpu::matvec<gpu::Layout::bf16><<<rows, 256, 0, stream>>>(w, x, y, k, rows, clamp);
    else if (type == GgmlType::F32)
        gpu::matvec<gpu::Layout::dense><<<rows, 256, 0, stream>>>(w, x, y, k, rows, clamp);
    else if (type == GgmlType::MXFP4)
        gpu::matvec<gpu::Layout::b17><<<rows, 256, 0, stream>>>(w, x, y, k, rows, clamp);
    else
        throw std::runtime_error("unsupported matvec dtype for " + name);
}

inline void launch_norm(const float *src, float *dst, const float *gain, const float *bias, unsigned n,
                        float eps, bool fast = true, STRIX_NANO_API(Stream_t) stream = nullptr) {
    if (fast) {
        if (bias)
            perf::layernorm_fast_kernel<<<1, 256, 0, stream>>>(src, dst, gain, bias, n, eps);
        else
            perf::rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(src, dst, gain, n, eps);
        return;
    }
    copy_vec_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
    gpu::normalize<<<1, 256, 0, stream>>>(dst, gain, bias, n, eps);
}

// ---------------------------------------------------------------------------
// Full resident 40-layer NemoChonk-Nano forward runner
// ---------------------------------------------------------------------------
struct NanoRunner {
    ModelConfig cfg;
    ResidentStore store;
    unsigned capacity = 4096;

    // Recurrent GDP state (reusing gpu_rows::Recurrent<128, 64, 3, 4>)
    std::map<unsigned, std::unique_ptr<gpu::Recurrent<128, 64, 3, 4>>> gdp_state;
    // Pre-converted log_a = log(-ssm_a) per GDP layer on device
    std::map<unsigned, std::unique_ptr<gpu::Buffer<float>>> gdp_log_a;
    // Attention DSA caches (reusing gpu_rows::Cache for legacy, DeviceAttnCache for fast/graph)
    std::map<unsigned, std::unique_ptr<gpu::Cache>> attn_cache;
    std::map<unsigned, std::unique_ptr<perf::DeviceAttnCache>> fast_attn_cache;

    // Optimization controls & CUDA Graph state
    bool use_fast = true;
    bool use_graph = true;
    unsigned prefill_chunk = 256;
    STRIX_NANO_API(Stream_t) stream = nullptr;
    perf::DecodeGraph decode_graph;
    perf::CublasCtx cublas;
    std::unique_ptr<mtp::MtpDrafter<GgufSet, ResidentStore, ModelConfig>> mtp_drafter;

    // Batched prefill / MTP verify scratch (lazily sized to max_batch)
    struct PrefillScratch {
        unsigned cap = 0;
        std::unique_ptr<gpu::Buffer<float>> lanes, x, y, shortcut, h_all, h_raw_all;
        std::unique_ptr<gpu::Buffer<std::uint16_t>> x_bf16;
        std::unique_ptr<gpu::Buffer<float>> gdp_q, gdp_k, gdp_v, gdp_qkv, gdp_taps, gdp_beta, gdp_beta_hr,
            gdp_decay, gdp_gate, gdp_out;
        std::unique_ptr<gpu::Buffer<float>> dense_act;
        std::unique_ptr<gpu::Buffer<float>> attn_q, attn_k, attn_v, attn_out, idx_k;
        std::unique_ptr<gpu::Buffer<float>> moe_z, moe_mixed, moe_up, moe_logits, moe_weights, moe_act_orig,
            moe_slots_orig;
        std::unique_ptr<gpu::Buffer<float>> shexp_act, shexp_out;
        std::unique_ptr<gpu::Buffer<unsigned>> d_tok_ids, moe_ids, counts, offsets, cursors,
            sorted_orig_slot, sorted_tok;
    } pf;

    // Per-GDP-layer snapshots for exact MTP verify rollback: [max_snaps, state_floats]
    struct GdpSnap {
        std::unique_ptr<gpu::Buffer<float>> mem, hist;
        unsigned stride_mem = 0, stride_hist = 0, cap = 0;
    };
    std::map<unsigned, GdpSnap> gdp_snaps;

    // MTP speculative decode device buffers
    gpu::Buffer<float> mtp_emb_buf, mtp_prev_h, mtp_h_out, d_batch_part_val, d_batch_best_val;
    gpu::Buffer<unsigned> d_mtp_pos, d_batch_part_id, d_batch_best_id, d_draft_ids;

    // Persistent device scratch buffers (zero per-token cudaMalloc!)
    gpu::Buffer<float> lanes, x_buf, y_buf, shortcut_buf;
    gpu::Buffer<float> gdp_q, gdp_k, gdp_v, gdp_qkv, gdp_taps, gdp_beta, gdp_beta_hr, gdp_decay, gdp_gate,
        gdp_out;
    gpu::Buffer<float> dense_act;
    gpu::Buffer<float> attn_q, attn_k, attn_v, attn_out, idx_k, idx_qn, idx_q, idx_w;
    gpu::Buffer<float> moe_z, moe_mixed, moe_up, moe_logits, moe_weights, moe_act, moe_slot;
    gpu::Buffer<float> moe_act_grouped, moe_slots_grouped;
    gpu::Buffer<float> shexp_act, shexp_out;
    unsigned vocab_tile = 4096;
    unsigned argmax_blocks = 0;
    gpu::Buffer<float> vocab_logits, d_part_val, d_best_val;
    gpu::Buffer<unsigned> moe_ids, bad_flag, d_token_id, d_pos, d_part_id, d_best_id;

    NanoRunner(const ModelConfig &c, unsigned cap, unsigned tile, bool fast = true, bool graph = true)
        : cfg(c), capacity(cap), use_fast(fast), use_graph(graph), vocab_tile(tile),
          argmax_blocks((c.vocab + 7U) / 8U),
          lanes(size_t(c.hc_count) * c.hidden), x_buf(c.hidden), y_buf(c.hidden), shortcut_buf(c.hidden),
          gdp_q(size_t(c.gdp_heads) * 128), gdp_k(size_t(c.gdp_heads) * 384),
          gdp_v(size_t(c.gdp_heads) * 192), gdp_qkv(size_t(c.gdp_heads) * 704),
          gdp_taps(size_t(c.gdp_heads) * 704 * 4), gdp_beta(size_t(c.gdp_heads) * 3),
          gdp_beta_hr(size_t(c.gdp_heads) * 3),
          gdp_decay(c.gdp_heads), gdp_gate(size_t(c.gdp_heads) * 64), gdp_out(size_t(c.gdp_heads) * 64),
          dense_act(12288),
          attn_q(size_t(c.attn_heads) * c.head_dim), attn_k(c.head_dim), attn_v(c.head_dim),
          attn_out(size_t(c.attn_heads) * c.head_dim),
          idx_k(c.idx_dim), idx_qn(c.hidden), idx_q(size_t(c.idx_heads) * c.idx_dim), idx_w(c.idx_heads),
          moe_z(c.latent), moe_mixed(c.latent), moe_up(c.hidden), moe_logits(c.experts),
          moe_weights(c.top_k), moe_act(4096), moe_slot(c.latent),
          moe_act_grouped(size_t(c.top_k) * 4096), moe_slots_grouped(size_t(c.top_k) * c.latent),
          shexp_act(4096), shexp_out(c.hidden),
          vocab_logits(tile), d_part_val(argmax_blocks), d_best_val(1),
          moe_ids(c.top_k), bad_flag(1), d_token_id(1), d_pos(1), d_part_id(argmax_blocks), d_best_id(1),
          mtp_emb_buf(c.hidden), mtp_prev_h(c.hidden), mtp_h_out(c.hidden),
          d_batch_part_val(size_t(4) * argmax_blocks), d_batch_best_val(8),
          d_mtp_pos(1), d_batch_part_id(size_t(4) * argmax_blocks), d_batch_best_id(8), d_draft_ids(8) {
        if (use_fast)
            gpu::check(STRIX_NANO_API(StreamCreateWithFlags)(&stream, STRIX_NANO_API(StreamNonBlocking)));
    }

    ~NanoRunner() {
        decode_graph.reset();
        if (stream)
            (void)STRIX_NANO_API(StreamDestroy)(stream);
    }

    void init_layers(const GgufSet &set) {
        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            if (set.find(p + "ssm_a.weight") && store.map.count(p + "ssm_a.weight")) {
                gdp_state.emplace(l, std::make_unique<gpu::Recurrent<128, 64, 3, 4>>(cfg.gdp_heads));
                // GGUF stores ssm_a = -exp(A_log) (negative!). gpu_rows::recurrence computes
                // exp(max(floor, -exp(log_a) * softplus(dt + bias))), so log_a = log(-ssm_a).
                const auto &t = store.req(p + "ssm_a.weight");
                std::vector<float> a(cfg.gdp_heads);
                gpu::check(STRIX_NANO_API(Memcpy)(a.data(), t.dev->p, a.size() * sizeof(float),
                                                  STRIX_NANO_API(MemcpyDeviceToHost)));
                for (float &v : a) {
                    float neg = std::max(-v, 1e-12f);
                    v = std::log(neg);
                }
                auto buf = std::make_unique<gpu::Buffer<float>>(cfg.gdp_heads);
                buf->put(a);
                gdp_log_a.emplace(l, std::move(buf));
            }
            if (set.find(p + "indexer.attn_k.weight") && store.map.count(p + "indexer.attn_k.weight")) {
                if (use_fast)
                    fast_attn_cache.emplace(l, std::make_unique<perf::DeviceAttnCache>(
                                                   capacity, cfg.head_dim, cfg.idx_dim, cfg.idx_top_k));
                else
                    attn_cache.emplace(l, std::make_unique<gpu::Cache>(capacity, cfg.head_dim, cfg.idx_dim,
                                                                       cfg.idx_top_k, true));
            }
        }
    }

    void hc_read(const std::string &w_name, float *out) {
        hc_read_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(lanes.p, store.f32(w_name), out,
                                                                     cfg.hidden, cfg.hc_count);
    }

    void hc_read_norm(const std::string &hc_name, const std::string &norm_name, float *out) {
        if (use_fast) {
            perf::hc_read_rmsnorm_fused_kernel<<<1, 256, 0, stream>>>(
                lanes.p, store.f32(hc_name), store.f32(norm_name), out, cfg.hidden, cfg.hc_count,
                cfg.rms_eps);
        } else {
            hc_read(hc_name, y_buf.p);
            launch_norm(y_buf.p, out, store.f32(norm_name), nullptr, cfg.hidden, cfg.rms_eps, false, stream);
        }
    }

    void hc_write(const std::string &mix_name, const std::string &w_name, const float *y) {
        hc_write_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(lanes.p, store.f32(mix_name),
                                                                      store.f32(w_name), y, cfg.hidden,
                                                                      cfg.hc_count);
    }

    void hc_write_add(const std::string &mix_name, const std::string &w_name, const float *a, const float *b) {
        if (use_fast) {
            perf::hc_write_add_fused_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(
                lanes.p, store.f32(mix_name), store.f32(w_name), a, b, cfg.hidden, cfg.hc_count);
        } else {
            add_vec_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(const_cast<float *>(a), b,
                                                                         cfg.hidden);
            hc_write(mix_name, w_name, a);
        }
    }

    void gdp_block(unsigned l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        hc_read_norm(p + "hc_attn_read.weight", p + "attn_norm.weight", x_buf.p);

        launch_matvec(store, p + "attn_q.weight", x_buf.p, gdp_q.p, cfg.hidden, cfg.gdp_heads * 128, -1.f,
                      use_fast, stream);
        launch_matvec(store, p + "attn_k.weight", x_buf.p, gdp_k.p, cfg.hidden, cfg.gdp_heads * 384, -1.f,
                      use_fast, stream);
        launch_matvec(store, p + "attn_v.weight", x_buf.p, gdp_v.p, cfg.hidden, cfg.gdp_heads * 192, -1.f,
                      use_fast, stream);
        launch_matvec(store, p + "ssm_beta.weight", x_buf.p, gdp_beta.p, cfg.hidden, cfg.gdp_heads * 3, -1.f,
                      use_fast, stream);
        launch_matvec(store, p + "ssm_alpha.weight", x_buf.p, gdp_decay.p, cfg.hidden, cfg.gdp_heads, -1.f,
                      use_fast, stream);
        launch_matvec(store, p + "attn_gate.weight", x_buf.p, gdp_gate.p, cfg.hidden, cfg.gdp_heads * 64,
                      -1.f, use_fast, stream);

        pack_gdp_qkv_kernel<<<cfg.gdp_heads, 256, 0, stream>>>(
            gdp_q.p, gdp_k.p, gdp_v.p, store.f32(p + "ssm_conv1d.weight"), gdp_beta.p, gdp_qkv.p,
            gdp_taps.p, gdp_beta_hr.p, cfg.gdp_heads);
        auto &st = *gdp_state.at(l);
        gpu::recurrence<128, 64, 3, 4><<<cfg.gdp_heads, 256, 0, stream>>>(
            st.memory.p, st.history.p, gdp_qkv.p, gdp_taps.p, gdp_beta_hr.p, gdp_decay.p, gdp_log_a.at(l)->p,
            store.f32(p + "ssm_dt.bias"), gdp_gate.p, store.f32(p + "ssm_norm.weight"), gdp_out.p, -20.f,
            cfg.rms_eps, 1e-6f);

        launch_matvec(store, p + "attn_output.weight", gdp_out.p, y_buf.p, cfg.gdp_heads * 64, cfg.hidden,
                      -1.f, use_fast, stream);
        hc_write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", y_buf.p);
    }

    void attn_block(unsigned l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        hc_read_norm(p + "hc_attn_read.weight", p + "attn_norm.weight", x_buf.p);

        launch_matvec(store, p + "attn_q.weight", x_buf.p, attn_q.p, cfg.hidden, cfg.attn_heads * cfg.head_dim,
                      -1.f, use_fast, stream);
        launch_matvec(store, p + "attn_k.weight", x_buf.p, attn_k.p, cfg.hidden, cfg.head_dim, -1.f, use_fast,
                      stream);
        launch_matvec(store, p + "attn_v.weight", x_buf.p, attn_v.p, cfg.hidden, cfg.head_dim, -1.f, use_fast,
                      stream);

        launch_matvec(store, p + "indexer.attn_k.weight", x_buf.p, idx_k.p, cfg.hidden, cfg.idx_dim, -1.f,
                      use_fast, stream);
        launch_norm(idx_k.p, idx_k.p, store.f32(p + "indexer.k_norm.weight"),
                    store.f32(p + "indexer.k_norm.bias"), cfg.idx_dim, cfg.ln_eps, use_fast, stream);

        if (use_fast) {
            fast_attn_cache.at(l)->step_device(attn_q.p, attn_k.p, attn_v.p, idx_k.p, idx_q.p, idx_w.p,
                                               attn_out.p, cfg.attn_heads, d_pos.p, stream);
        } else {
            launch_norm(x_buf.p, idx_qn.p, store.f32(p + "indexer.q_norm.weight"),
                        store.f32(p + "indexer.q_norm.bias"), cfg.hidden, cfg.ln_eps, false, stream);
            launch_matvec(store, p + "indexer.attn_q_b.weight", idx_qn.p, idx_q.p, cfg.hidden,
                          cfg.idx_heads * cfg.idx_dim, -1.f, false, stream);
            launch_matvec(store, p + "indexer.proj.weight", x_buf.p, idx_w.p, cfg.hidden, cfg.idx_heads, -1.f,
                          false, stream);
            gpu::Ids ids;
            auto y = attn_cache.at(l)->step(attn_q.get(), attn_k.get(), attn_v.get(), idx_k.get(), idx_q.get(),
                                            idx_w.get(), ids);
            attn_out.put(y);
        }
        launch_matvec(store, p + "attn_output.weight", attn_out.p, y_buf.p, cfg.attn_heads * cfg.head_dim,
                      cfg.hidden, -1.f, use_fast, stream);
        hc_write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", y_buf.p);
    }

    void dense_ffn(unsigned l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        hc_read_norm(p + "hc_ffn_read.weight", p + "ffn_norm.weight", x_buf.p);
        launch_matvec(store, p + "ffn_up.weight", x_buf.p, dense_act.p, cfg.hidden, 12288, cfg.expert_clamp,
                      use_fast, stream);
        launch_matvec(store, p + "ffn_down.weight", dense_act.p, y_buf.p, 12288, cfg.hidden, -1.f, use_fast,
                      stream);
        hc_write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", y_buf.p);
    }

    void moe_ffn(unsigned l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        // Shared expert input (shortcut_buf was computed before attention/GDP mutated lanes)
        hc_read_norm(p + "hc_ffn_read.weight", p + "ffn_norm.weight", x_buf.p);

        launch_matvec(store, p + "ffn_gate_inp.weight", shortcut_buf.p, moe_logits.p, cfg.hidden, cfg.experts,
                      -1.f, use_fast, stream);
        if (use_fast)
            perf::route_fast_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                          cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
        else
            gpu::route<<<1, 1, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"), cfg.experts,
                                            cfg.top_k, moe_ids.p, moe_weights.p);
        launch_matvec(store, p + "ffn_latent_down.weight", shortcut_buf.p, moe_z.p, cfg.hidden, cfg.latent,
                      -1.f, use_fast, stream);

        const auto &up_exps = store.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = store.req(p + "ffn_down_exps.weight");
        if (use_fast) {
            // Device-indirect grouped MXFP4 experts + fused combine & RMSNorm (zero host syncs!).
            perf::launch_moe_b17_grouped(up_exps.dev->p, dn_exps.dev->p, moe_ids.p, moe_weights.p, moe_z.p,
                                         moe_act_grouped.p, moe_slots_grouped.p, moe_mixed.p,
                                         store.f32(p + "ffn_routed_norm.weight"), cfg.latent, 4096, cfg.top_k,
                                         cfg.expert_clamp, cfg.expert_scale, cfg.rms_eps, stream);
        } else {
            const size_t expert_bytes = size_t(4096) * (size_t(cfg.latent) / 32) * 17;
            auto ids = moe_ids.get();
            moe_mixed.zero();
            for (unsigned i = 0; i < cfg.top_k; ++i) {
                const size_t off = size_t(ids[i]) * expert_bytes;
                gpu::matvec<gpu::Layout::b17><<<4096, 256, 0, stream>>>(up_exps.dev->p + off, moe_z.p,
                                                                        moe_act.p, cfg.latent, 4096,
                                                                        cfg.expert_clamp);
                gpu::matvec<gpu::Layout::b17><<<cfg.latent, 256, 0, stream>>>(dn_exps.dev->p + off, moe_act.p,
                                                                              moe_slot.p, 4096, cfg.latent,
                                                                              -1.f);
                gpu::accumulate<<<(cfg.latent + 255) / 256, 256, 0, stream>>>(moe_mixed.p, moe_slot.p,
                                                                              cfg.latent, cfg.expert_scale,
                                                                              moe_weights.p, i);
            }
            gpu::normalize<<<1, 256, 0, stream>>>(moe_mixed.p, store.f32(p + "ffn_routed_norm.weight"),
                                                  nullptr, cfg.latent, cfg.rms_eps);
        }
        launch_matvec(store, p + "ffn_latent_up.weight", moe_mixed.p, moe_up.p, cfg.latent, cfg.hidden, -1.f,
                      use_fast, stream);

        launch_matvec(store, p + "ffn_up_shexp.weight", x_buf.p, shexp_act.p, cfg.hidden, 4096,
                      cfg.expert_clamp, use_fast, stream);
        launch_matvec(store, p + "ffn_down_shexp.weight", shexp_act.p, shexp_out.p, 4096, cfg.hidden, -1.f,
                      use_fast, stream);
        hc_write_add(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", moe_up.p, shexp_out.p);
    }

    // Graph-capture safe body: reads *d_token_id and *d_pos on device, zero host syncs.
    void forward_body_device() {
        const auto &emb = store.req("token_embd.weight");
        perf::embed_replicate_device_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(emb.dev->p), d_token_id.p, x_buf.p, lanes.p, cfg.hidden,
            cfg.hc_count);

        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            const bool has_moe = store.map.count(p + "ffn_up_exps.weight") != 0;
            // Shortcut MoE router input is read from the pre-attention lanes.
            if (has_moe && store.map.count(p + "hc_moe_read.weight"))
                hc_read_norm(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", shortcut_buf.p);
            if (gdp_state.count(l))
                gdp_block(l);
            else if (use_fast ? fast_attn_cache.count(l) : attn_cache.count(l))
                attn_block(l);
            if (store.map.count(p + "ffn_up.weight"))
                dense_ffn(l);
            else if (has_moe)
                moe_ffn(l);
        }
        hc_read_norm("hc_head_read.weight", "output_norm.weight", x_buf.p);
    }

    void argmax_body_device() {
        const auto &out_w = store.req("output.weight");
        gpu::check(STRIX_NANO_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
        perf::argmax_bf16_partial_kernel<8><<<argmax_blocks, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(out_w.dev->p), x_buf.p, d_part_val.p, d_part_id.p,
            bad_flag.p, cfg.hidden, cfg.vocab);
        perf::argmax_final_kernel<<<1, 256, 0, stream>>>(d_part_val.p, d_part_id.p, argmax_blocks, d_best_id.p,
                                                         d_best_val.p);
    }

    void forward_token(unsigned token_id, unsigned pos, bool capture_graph = false) {
        if (use_fast) {
            gpu::check(STRIX_NANO_API(MemcpyAsync)(d_token_id.p, &token_id, sizeof(unsigned),
                                                   STRIX_NANO_API(MemcpyHostToDevice), stream));
            gpu::check(STRIX_NANO_API(MemcpyAsync)(d_pos.p, &pos, sizeof(unsigned),
                                                   STRIX_NANO_API(MemcpyHostToDevice), stream));
            if (capture_graph && use_graph) {
                decode_graph.launch(stream, [&]() {
                    forward_body_device();
                    argmax_body_device();
                });
            } else {
                forward_body_device();
            }
            return;
        }
        const auto &emb = store.req("token_embd.weight");
        const auto *row =
            reinterpret_cast<const std::uint16_t *>(emb.dev->p) + size_t(token_id) * cfg.hidden;
        bf16_row_to_f32<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(row, x_buf.p, cfg.hidden);
        replicate_lanes_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(x_buf.p, lanes.p, cfg.hidden,
                                                                             cfg.hc_count);
        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            const bool has_moe = store.map.count(p + "ffn_up_exps.weight") != 0;
            // Shortcut MoE router input is read from the pre-attention lanes.
            if (has_moe && store.map.count(p + "hc_moe_read.weight")) {
                hc_read_norm(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", shortcut_buf.p);
            }
            if (gdp_state.count(l))
                gdp_block(l);
            else if (attn_cache.count(l))
                attn_block(l);
            if (store.map.count(p + "ffn_up.weight"))
                dense_ffn(l);
            else if (has_moe)
                moe_ffn(l);
        }
        hc_read("hc_head_read.weight", y_buf.p);
        launch_norm(y_buf.p, x_buf.p, store.f32("output_norm.weight"), nullptr, cfg.hidden, cfg.rms_eps,
                    false, stream);
    }

    unsigned read_device_argmax(bool &all_finite) {
        unsigned best_id = 0, bad = 0;
        gpu::check(STRIX_NANO_API(MemcpyAsync)(&best_id, d_best_id.p, sizeof(unsigned),
                                               STRIX_NANO_API(MemcpyDeviceToHost), stream));
        gpu::check(STRIX_NANO_API(MemcpyAsync)(&bad, bad_flag.p, sizeof(unsigned),
                                               STRIX_NANO_API(MemcpyDeviceToHost), stream));
        gpu::check(STRIX_NANO_API(StreamSynchronize)(stream));
        all_finite = (bad == 0);
        return best_id;
    }

    unsigned argmax_logits(bool &all_finite) {
        if (use_fast) {
            argmax_body_device();
            return read_device_argmax(all_finite);
        }
        const auto &out_w = store.req("output.weight");
        const auto *base = reinterpret_cast<const std::uint16_t *>(out_w.dev->p);
        float best_val = -std::numeric_limits<float>::infinity();
        unsigned best_id = 0;
        all_finite = true;
        bad_flag.zero();
        for (unsigned r = 0; r < cfg.vocab; r += vocab_tile) {
            unsigned rows = std::min(vocab_tile, cfg.vocab - r);
            gpu::matvec<gpu::Layout::bf16><<<rows, 256, 0, stream>>>(base + size_t(r) * cfg.hidden, x_buf.p,
                                                                     vocab_logits.p, cfg.hidden, rows, -1.f);
            check_finite_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(vocab_logits.p, rows, bad_flag.p);
            gpu::check(STRIX_NANO_API(StreamSynchronize)(stream));
            auto host = vocab_logits.get(rows);
            for (unsigned j = 0; j < rows; ++j) {
                if (!std::isfinite(host[j])) {
                    all_finite = false;
                    return 0;
                }
                if (host[j] > best_val) {
                    best_val = host[j];
                    best_id = r + j;
                }
            }
        }
        if (bad_flag.get()[0] != 0)
            all_finite = false;
        return best_id;
    }

    // -----------------------------------------------------------------------
    // Batched Prefill & MTP Verify
    // -----------------------------------------------------------------------
    void ensure_prefill_scratch(unsigned max_t) {
        if (pf.cap >= max_t)
            return;
        pf.cap = max_t;
        const size_t H = cfg.hidden;
        const size_t L = cfg.hc_count;
        const size_t T = max_t;
        const size_t max_k_bf16 = std::max<size_t>(12288, H);
        pf.lanes = std::make_unique<gpu::Buffer<float>>(T * L * H);
        pf.x = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.y = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.shortcut = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.h_all = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.h_raw_all = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.x_bf16 = std::make_unique<gpu::Buffer<std::uint16_t>>(T * max_k_bf16);
        pf.gdp_q = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 128);
        pf.gdp_k = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 384);
        pf.gdp_v = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 192);
        pf.gdp_qkv = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 704);
        pf.gdp_taps = std::make_unique<gpu::Buffer<float>>(size_t(cfg.gdp_heads) * 704 * 4);
        pf.gdp_beta = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 3);
        pf.gdp_beta_hr = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 3);
        pf.gdp_decay = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads);
        pf.gdp_gate = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 64);
        pf.gdp_out = std::make_unique<gpu::Buffer<float>>(T * cfg.gdp_heads * 64);
        pf.dense_act = std::make_unique<gpu::Buffer<float>>(T * 12288);
        pf.attn_q = std::make_unique<gpu::Buffer<float>>(T * cfg.attn_heads * cfg.head_dim);
        pf.attn_k = std::make_unique<gpu::Buffer<float>>(T * cfg.head_dim);
        pf.attn_v = std::make_unique<gpu::Buffer<float>>(T * cfg.head_dim);
        pf.attn_out = std::make_unique<gpu::Buffer<float>>(T * cfg.attn_heads * cfg.head_dim);
        pf.idx_k = std::make_unique<gpu::Buffer<float>>(T * cfg.idx_dim);
        pf.moe_z = std::make_unique<gpu::Buffer<float>>(T * cfg.latent);
        pf.moe_mixed = std::make_unique<gpu::Buffer<float>>(T * cfg.latent);
        pf.moe_up = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.moe_logits = std::make_unique<gpu::Buffer<float>>(T * cfg.experts);
        pf.moe_weights = std::make_unique<gpu::Buffer<float>>(T * cfg.top_k);
        pf.moe_act_orig = std::make_unique<gpu::Buffer<float>>(T * cfg.top_k * 4096);
        pf.moe_slots_orig = std::make_unique<gpu::Buffer<float>>(T * cfg.top_k * cfg.latent);
        pf.shexp_act = std::make_unique<gpu::Buffer<float>>(T * 4096);
        pf.shexp_out = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.d_tok_ids = std::make_unique<gpu::Buffer<unsigned>>(T);
        pf.moe_ids = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
        pf.counts = std::make_unique<gpu::Buffer<unsigned>>(cfg.experts);
        pf.offsets = std::make_unique<gpu::Buffer<unsigned>>(cfg.experts + 1);
        pf.cursors = std::make_unique<gpu::Buffer<unsigned>>(cfg.experts);
        pf.sorted_orig_slot = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
        pf.sorted_tok = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
    }

    void ensure_gdp_snaps(unsigned max_snaps) {
        if (!gdp_snaps.empty() && gdp_snaps.begin()->second.cap >= max_snaps)
            return;
        gdp_snaps.clear();
        for (const auto &[l, st] : gdp_state) {
            GdpSnap sn;
            sn.stride_mem = unsigned(st->memory.n);
            sn.stride_hist = unsigned(st->history.n);
            sn.cap = max_snaps;
            sn.mem = std::make_unique<gpu::Buffer<float>>(size_t(max_snaps) * sn.stride_mem);
            sn.hist = std::make_unique<gpu::Buffer<float>>(size_t(max_snaps) * sn.stride_hist);
            gdp_snaps.emplace(l, std::move(sn));
        }
    }

    void restore_gdp_snap(unsigned snap_idx) {
        for (auto &[l, st] : gdp_state) {
            const auto &sn = gdp_snaps.at(l);
            gpu::check(STRIX_NANO_API(MemcpyAsync)(st->memory.p,
                                                   sn.mem->p + size_t(snap_idx) * sn.stride_mem,
                                                   size_t(sn.stride_mem) * sizeof(float),
                                                   STRIX_NANO_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_NANO_API(MemcpyAsync)(st->history.p,
                                                   sn.hist->p + size_t(snap_idx) * sn.stride_hist,
                                                   size_t(sn.stride_hist) * sizeof(float),
                                                   STRIX_NANO_API(MemcpyDeviceToDevice), stream));
        }
    }

    void launch_matmat_batched(const std::string &name, const float *X, float *Y, unsigned T, unsigned k,
                               unsigned rows, float clamp = -1.f, bool reuse_x_bf16 = false) {
        GgmlType type{};
        const void *w = store.mat_ptr(name, type);
#if !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
        if (T > 8) {
            if (type == GgmlType::BF16) {
                if (!reuse_x_bf16) {
                    const size_t n = size_t(T) * k;
                    const unsigned grid = unsigned(std::min<size_t>((n + 255) / 256, 65535));
                    perf::f32_to_bf16_kernel<<<grid, 256, 0, stream>>>(X, pf.x_bf16->p, n);
                }
                cublas.gemm_bf16_f32(w, pf.x_bf16->p, Y, T, k, rows, clamp, stream);
                return;
            } else if (type == GgmlType::F32) {
                cublas.gemm_f32(w, X, Y, T, k, rows, clamp, stream);
                return;
            }
        }
#else
        (void)reuse_x_bf16;
#endif
        if (type == GgmlType::BF16)
            perf::launch_matmat_bf16(w, X, Y, T, k, rows, clamp, stream);
        else if (type == GgmlType::F32)
            perf::launch_matmat_f32(w, X, Y, T, k, rows, clamp, stream);
        else
            throw std::runtime_error("unsupported batched matmat dtype for " + name);
    }

    void gdp_block_batch(unsigned l, unsigned T, bool save_snaps) {
        const std::string p = "blk." + std::to_string(l) + ".";
        perf::hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_attn_read.weight"), store.f32(p + "attn_norm.weight"), pf.x->p,
            cfg.hidden, cfg.hc_count, cfg.rms_eps);

        // Cast X once and reuse x_bf16 across all 6 projections!
        bool x_cast = false;
#if !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
        if (T > 8) {
            const size_t n = size_t(T) * cfg.hidden;
            perf::f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                pf.x->p, pf.x_bf16->p, n);
            x_cast = true;
        }
#endif
        launch_matmat_batched(p + "attn_q.weight", pf.x->p, pf.gdp_q->p, T, cfg.hidden, cfg.gdp_heads * 128,
                              -1.f, x_cast);
        launch_matmat_batched(p + "attn_k.weight", pf.x->p, pf.gdp_k->p, T, cfg.hidden, cfg.gdp_heads * 384,
                              -1.f, x_cast);
        launch_matmat_batched(p + "attn_v.weight", pf.x->p, pf.gdp_v->p, T, cfg.hidden, cfg.gdp_heads * 192,
                              -1.f, x_cast);
        launch_matmat_batched(p + "ssm_beta.weight", pf.x->p, pf.gdp_beta->p, T, cfg.hidden,
                              cfg.gdp_heads * 3, -1.f, x_cast);
        launch_matmat_batched(p + "ssm_alpha.weight", pf.x->p, pf.gdp_decay->p, T, cfg.hidden, cfg.gdp_heads,
                              -1.f, x_cast);
        launch_matmat_batched(p + "attn_gate.weight", pf.x->p, pf.gdp_gate->p, T, cfg.hidden,
                              cfg.gdp_heads * 64, -1.f, x_cast);

        perf::pack_gdp_qkv_batch_kernel<<<dim3(cfg.gdp_heads, T), 256, 0, stream>>>(
            pf.gdp_q->p, pf.gdp_k->p, pf.gdp_v->p, store.f32(p + "ssm_conv1d.weight"), pf.gdp_beta->p,
            pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_beta_hr->p, cfg.gdp_heads);

        auto &st = *gdp_state.at(l);
        float *sm = nullptr, *sh = nullptr;
        unsigned ssm = 0, ssh = 0;
        if (save_snaps) {
            auto &sn = gdp_snaps.at(l);
            sm = sn.mem->p;
            sh = sn.hist->p;
            ssm = sn.stride_mem;
            ssh = sn.stride_hist;
        }
        perf::gdp_recurrence_batch_kernel<128, 64, 3, 4><<<cfg.gdp_heads, 256, 0, stream>>>(
            st.memory.p, st.history.p, pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
            gdp_log_a.at(l)->p, store.f32(p + "ssm_dt.bias"), pf.gdp_gate->p,
            store.f32(p + "ssm_norm.weight"), pf.gdp_out->p, T, sm, sh, ssm, ssh, -20.f, cfg.rms_eps, 1e-6f);

        launch_matmat_batched(p + "attn_output.weight", pf.gdp_out->p, pf.y->p, T, cfg.gdp_heads * 64,
                              cfg.hidden, -1.f, false);
        perf::hc_write_add_batch_kernel<<<dim3((cfg.hidden + 255) / 256, T), 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"), pf.y->p,
            nullptr, cfg.hidden, cfg.hc_count);
    }

    void attn_block_batch(unsigned l, unsigned T, unsigned pos0) {
        const std::string p = "blk." + std::to_string(l) + ".";
        perf::hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_attn_read.weight"), store.f32(p + "attn_norm.weight"), pf.x->p,
            cfg.hidden, cfg.hc_count, cfg.rms_eps);

        bool x_cast = false;
#if !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
        if (T > 8) {
            const size_t n = size_t(T) * cfg.hidden;
            perf::f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                pf.x->p, pf.x_bf16->p, n);
            x_cast = true;
        }
#endif
        launch_matmat_batched(p + "attn_q.weight", pf.x->p, pf.attn_q->p, T, cfg.hidden,
                              cfg.attn_heads * cfg.head_dim, -1.f, x_cast);
        launch_matmat_batched(p + "attn_k.weight", pf.x->p, pf.attn_k->p, T, cfg.hidden, cfg.head_dim, -1.f,
                              x_cast);
        launch_matmat_batched(p + "attn_v.weight", pf.x->p, pf.attn_v->p, T, cfg.hidden, cfg.head_dim, -1.f,
                              x_cast);
        launch_matmat_batched(p + "indexer.attn_k.weight", pf.x->p, pf.idx_k->p, T, cfg.hidden, cfg.idx_dim,
                              -1.f, x_cast);
        perf::layernorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.idx_k->p, pf.idx_k->p, store.f32(p + "indexer.k_norm.weight"),
            store.f32(p + "indexer.k_norm.bias"), cfg.idx_dim, cfg.ln_eps);

        auto &ac = *fast_attn_cache.at(l);
        perf::attn_cache_append_batch_kernel<<<T, 96, 0, stream>>>(
            ac.kv.p, ac.kv_scales.p, ac.index.p, ac.index_scales.p, pf.attn_k->p, pf.attn_v->p, pf.idx_k->p,
            pos0, ac.d, ac.m);
        perf::attn_prefill_dense_batch_kernel<<<dim3(cfg.attn_heads, T), 256, ac.d * sizeof(float), stream>>>(
            ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p, pos0, cfg.attn_heads, ac.d);
        ac.used = std::max(ac.used, pos0 + T);

        launch_matmat_batched(p + "attn_output.weight", pf.attn_out->p, pf.y->p, T,
                              cfg.attn_heads * cfg.head_dim, cfg.hidden, -1.f, false);
        perf::hc_write_add_batch_kernel<<<dim3((cfg.hidden + 255) / 256, T), 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"), pf.y->p,
            nullptr, cfg.hidden, cfg.hc_count);
    }

    void dense_ffn_batch(unsigned l, unsigned T) {
        const std::string p = "blk." + std::to_string(l) + ".";
        perf::hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_ffn_read.weight"), store.f32(p + "ffn_norm.weight"), pf.x->p,
            cfg.hidden, cfg.hc_count, cfg.rms_eps);
        launch_matmat_batched(p + "ffn_up.weight", pf.x->p, pf.dense_act->p, T, cfg.hidden, 12288,
                              cfg.expert_clamp, false);
        launch_matmat_batched(p + "ffn_down.weight", pf.dense_act->p, pf.y->p, T, 12288, cfg.hidden, -1.f,
                              false);
        perf::hc_write_add_batch_kernel<<<dim3((cfg.hidden + 255) / 256, T), 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_ffn_mix.weight"), store.f32(p + "hc_ffn_write.weight"), pf.y->p,
            nullptr, cfg.hidden, cfg.hc_count);
    }

    void moe_ffn_batch(unsigned l, unsigned T) {
        const std::string p = "blk." + std::to_string(l) + ".";
        perf::hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_ffn_read.weight"), store.f32(p + "ffn_norm.weight"), pf.x->p,
            cfg.hidden, cfg.hc_count, cfg.rms_eps);

        launch_matmat_batched(p + "ffn_gate_inp.weight", pf.shortcut->p, pf.moe_logits->p, T, cfg.hidden,
                              cfg.experts, -1.f, false);
        perf::route_fast_batch_kernel<<<T, 32, 0, stream>>>(
            pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, pf.moe_ids->p,
            pf.moe_weights->p);
        launch_matmat_batched(p + "ffn_latent_down.weight", pf.shortcut->p, pf.moe_z->p, T, cfg.hidden,
                              cfg.latent, -1.f, false);

        const auto &up_exps = store.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = store.req(p + "ffn_down_exps.weight");
        if (T <= 8) {
            perf::launch_moe_b17_compact_slots(
                up_exps.dev->p, dn_exps.dev->p, pf.moe_ids->p, pf.moe_weights->p, pf.moe_z->p,
                pf.moe_act_orig->p, pf.moe_slots_orig->p, pf.moe_mixed->p,
                store.f32(p + "ffn_routed_norm.weight"), T, cfg.latent, 4096, cfg.top_k, cfg.expert_clamp,
                cfg.expert_scale, cfg.rms_eps, stream);
        } else {
            perf::launch_moe_b17_expert_batched(
                up_exps.dev->p, dn_exps.dev->p, pf.moe_ids->p, pf.moe_weights->p, pf.moe_z->p,
                pf.moe_act_orig->p, pf.moe_slots_orig->p, pf.moe_mixed->p,
                store.f32(p + "ffn_routed_norm.weight"), pf.counts->p, pf.offsets->p, pf.cursors->p,
                pf.sorted_orig_slot->p, pf.sorted_tok->p, T, cfg.experts, cfg.latent, 4096, cfg.top_k,
                cfg.expert_clamp, cfg.expert_scale, cfg.rms_eps, stream);
        }

        launch_matmat_batched(p + "ffn_latent_up.weight", pf.moe_mixed->p, pf.moe_up->p, T, cfg.latent,
                              cfg.hidden, -1.f, false);
        launch_matmat_batched(p + "ffn_up_shexp.weight", pf.x->p, pf.shexp_act->p, T, cfg.hidden, 4096,
                              cfg.expert_clamp, false);
        launch_matmat_batched(p + "ffn_down_shexp.weight", pf.shexp_act->p, pf.shexp_out->p, T, 4096,
                              cfg.hidden, -1.f, false);
        perf::hc_write_add_batch_kernel<<<dim3((cfg.hidden + 255) / 256, T), 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_ffn_mix.weight"), store.f32(p + "hc_ffn_write.weight"),
            pf.moe_up->p, pf.shexp_out->p, cfg.hidden, cfg.hc_count);
    }

    // Batched forward over T tokens starting at position pos0.
    // Input tokens can come from host pointer (tok_ids_host) or already be in pf.d_tok_ids->p.
    // Leaves last token's normed hidden state in x_buf.p (and all T hidden states in pf.h_all->p).
    void forward_batch(const unsigned *tok_ids_host, unsigned T, unsigned pos0, bool save_gdp_snaps = false) {
        ensure_prefill_scratch(T);
        if (tok_ids_host) {
            gpu::check(STRIX_NANO_API(MemcpyAsync)(pf.d_tok_ids->p, tok_ids_host, T * sizeof(unsigned),
                                                   STRIX_NANO_API(MemcpyHostToDevice), stream));
        }
        const auto &emb = store.req("token_embd.weight");
        perf::embed_replicate_batch_kernel<<<T, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(emb.dev->p), pf.d_tok_ids->p, pf.lanes->p, T, cfg.hidden,
            cfg.hc_count);

        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool has_moe = store.map.count(p + "ffn_up_exps.weight") != 0;
            if (has_moe && store.map.count(p + "hc_moe_read.weight")) {
                perf::hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                    pf.lanes->p, store.f32(p + "hc_moe_read.weight"), store.f32(p + "ffn_pre_exp_norm.weight"),
                    pf.shortcut->p, cfg.hidden, cfg.hc_count, cfg.rms_eps);
            }
            if (gdp_state.count(l))
                gdp_block_batch(l, T, save_gdp_snaps);
            else if (fast_attn_cache.count(l))
                attn_block_batch(l, T, pos0);
            if (store.map.count(p + "ffn_up.weight"))
                dense_ffn_batch(l, T);
            else if (has_moe)
                moe_ffn_batch(l, T);
        }
        if (save_gdp_snaps) {
            for (unsigned t = 0; t < T; ++t) {
                hc_read_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(
                    pf.lanes->p + size_t(t) * cfg.hc_count * cfg.hidden, store.f32("hc_head_read.weight"),
                    pf.h_raw_all->p + size_t(t) * cfg.hidden, cfg.hidden, cfg.hc_count);
            }
        } else {
            for (unsigned t = 0; t < T; ++t) {
                hc_read_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(
                    pf.lanes->p + size_t(t) * cfg.hc_count * cfg.hidden, store.f32("hc_head_read.weight"),
                    pf.h_raw_all->p + size_t(t) * cfg.hidden, cfg.hidden, cfg.hc_count);
            }
        }
        perf::hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.lanes->p, store.f32("hc_head_read.weight"), store.f32("output_norm.weight"), pf.h_all->p,
            cfg.hidden, cfg.hc_count, cfg.rms_eps);
        // Copy last token's hidden state to x_buf for single-token argmax_logits / MTP prev_h
        gpu::check(STRIX_NANO_API(MemcpyAsync)(x_buf.p, pf.h_all->p + size_t(T - 1) * cfg.hidden,
                                               cfg.hidden * sizeof(float),
                                               STRIX_NANO_API(MemcpyDeviceToDevice), stream));
    }

    // Device-only argmax for an arbitrary hidden state vector `h` -> writes *out_id.
    void argmax_to_device(const float *h, unsigned *out_id, float *out_val = nullptr) {
        const auto &out_w = store.req("output.weight");
        gpu::check(STRIX_NANO_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
        perf::argmax_bf16_partial_kernel<8><<<argmax_blocks, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h, d_part_val.p, d_part_id.p, bad_flag.p,
            cfg.hidden, cfg.vocab);
        perf::argmax_final_kernel<<<1, 256, 0, stream>>>(d_part_val.p, d_part_id.p, argmax_blocks, out_id,
                                                         out_val ? out_val : d_best_val.p);
    }

    // Batched argmax over M <= 4 hidden states (reads output.weight ONCE!).
    void argmax_batch(const float *h_batch, unsigned M, unsigned *out_ids_host, bool &all_finite) {
        const auto &out_w = store.req("output.weight");
        gpu::check(STRIX_NANO_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
        perf::argmax_bf16_batch_partial_kernel<8, 4><<<argmax_blocks, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h_batch, d_batch_part_val.p,
            d_batch_part_id.p, bad_flag.p, M, cfg.hidden, cfg.vocab);
        perf::argmax_batch_final_kernel<<<M, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p,
                                                               argmax_blocks, d_batch_best_id.p,
                                                               d_batch_best_val.p);
        unsigned bad = 0;
        gpu::check(STRIX_NANO_API(MemcpyAsync)(out_ids_host, d_batch_best_id.p, M * sizeof(unsigned),
                                               STRIX_NANO_API(MemcpyDeviceToHost), stream));
        gpu::check(STRIX_NANO_API(MemcpyAsync)(&bad, bad_flag.p, sizeof(unsigned),
                                               STRIX_NANO_API(MemcpyDeviceToHost), stream));
        gpu::check(STRIX_NANO_API(StreamSynchronize)(stream));
        all_finite = (bad == 0);
    }
};

// ---------------------------------------------------------------------------
// Real-shard GPU benchmark (proves resident MXFP4/BF16/F32 + GDP on real data)
// ---------------------------------------------------------------------------
int benchmark_shard(const std::string &path) {
    GgufSet set;
    set.parse_shard(path, false, true);
    const auto &m = set.shards[0];
    std::cout << "Shard: " << path << "\n"
              << "  size=" << m.file_size << " expected=" << m.expected_end
              << " diff=" << (std::int64_t(m.file_size) - std::int64_t(m.expected_end)) << "\n"
              << "  dtypes: F32=" << m.count_f32 << " BF16=" << m.count_bf16 << " MXFP4=" << m.count_mxfp4
              << " zero_head=" << m.count_zero_head << " past_eof=" << m.count_past_eof << "\n";
    if (!set.all_intact()) {
        std::cerr << "ERROR: shard failed integrity bounds check\n";
        return 2;
    }

    ResidentStore store;
    auto t0 = Clock::now();
    store.load_shard_fast(set, 0, false);
    gpu::check(STRIX_NANO_API(DeviceSynchronize)());
    double load_s = std::chrono::duration<double>(Clock::now() - t0).count();

    size_t free_b = 0, total_b = 0;
    gpu::check(STRIX_NANO_API(MemGetInfo)(&free_b, &total_b));
    double used_gib = double(total_b - free_b) / double(1ULL << 30);
    std::cout << std::fixed << std::setprecision(3) << "  uploaded=" << (double(store.total_bytes) / double(1ULL << 30))
              << " GiB in " << load_s << " s (" << (double(store.total_bytes) / double(1ULL << 30) / load_s)
              << " GiB/s) | VRAM used=" << used_gib << " / " << (double(total_b) / double(1ULL << 30))
              << " GiB\n";

    // Live micro-benchmark of resident MXFP4 expert pair (blk.3.ffn_{up,down}_exps.weight)
    const unsigned latent = set.cfg.latent, inter = 4096;
    const size_t expert_bytes = size_t(inter) * (size_t(latent) / 32) * 17;
    if (store.map.count("blk.3.ffn_up_exps.weight") && store.map.count("blk.3.ffn_down_exps.weight")) {
        const auto &up = store.req("blk.3.ffn_up_exps.weight");
        const auto &dn = store.req("blk.3.ffn_down_exps.weight");
        gpu::Buffer<float> z(latent), act(inter), out(latent);
        std::vector<float> hz(latent);
        for (unsigned i = 0; i < latent; ++i)
            hz[i] = 0.01f * std::sin(float(i));
        z.put(hz);
        constexpr int iters = 100;
        // warmup
        for (int i = 0; i < 10; ++i) {
            gpu::matvec<gpu::Layout::b17><<<inter, 256>>>(up.dev->p, z.p, act.p, latent, inter, 16.f);
            gpu::matvec<gpu::Layout::b17><<<latent, 256>>>(dn.dev->p, act.p, out.p, inter, latent, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        auto b0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const size_t off = size_t(i % 512) * expert_bytes;
            gpu::matvec<gpu::Layout::b17><<<inter, 256>>>(up.dev->p + off, z.p, act.p, latent, inter, 16.f);
            gpu::matvec<gpu::Layout::b17><<<latent, 256>>>(dn.dev->p + off, act.p, out.p, inter, latent, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - b0).count() / iters;
        auto ho = out.get();
        bool finite = true;
        float maxabs = 0.f;
        for (float v : ho) {
            if (!std::isfinite(v))
                finite = false;
            maxabs = std::max(maxabs, std::abs(v));
        }
        std::cout << "  MXFP4 b17 expert pair (blk.3, legacy): " << ms << " ms/expert"
                  << " (~" << (ms * 10.0) << " ms/layer@top10, " << (2.0 * expert_bytes / (ms * 1e6))
                  << " GB/s eff) finite=" << (finite ? "yes" : "NO") << " maxabs=" << maxabs << "\n";
        if (!finite)
            return 3;

        // Fast vectorized b17 benchmark (side-by-side A/B)
        for (int i = 0; i < 10; ++i) {
            perf::launch_matvec_b17(up.dev->p, z.p, act.p, latent, inter, 16.f);
            perf::launch_matvec_b17(dn.dev->p, act.p, out.p, inter, latent, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        auto fb0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const size_t off = size_t(i % 512) * expert_bytes;
            perf::launch_matvec_b17(up.dev->p + off, z.p, act.p, latent, inter, 16.f);
            perf::launch_matvec_b17(dn.dev->p + off, act.p, out.p, inter, latent, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        double fms = std::chrono::duration<double, std::milli>(Clock::now() - fb0).count() / iters;
        auto fho = out.get();
        bool ffinite = true;
        float fmaxabs = 0.f;
        for (float v : fho) {
            if (!std::isfinite(v))
                ffinite = false;
            fmaxabs = std::max(fmaxabs, std::abs(v));
        }
        std::cout << "  MXFP4 b17 expert pair (blk.3, FAST):   " << fms << " ms/expert"
                  << " (~" << (fms * 10.0) << " ms/layer@top10, " << (2.0 * expert_bytes / (fms * 1e6))
                  << " GB/s eff, " << (ms / std::max(fms, 1e-6)) << "x) finite="
                  << (ffinite ? "yes" : "NO") << " maxabs=" << fmaxabs << "\n";
        if (!ffinite)
            return 3;
    }

    // Live micro-benchmark of resident BF16 projection (blk.0.ffn_up.weight [3072, 12288])
    if (store.map.count("blk.0.ffn_up.weight") && store.map.count("blk.0.ffn_down.weight")) {
        const auto &up = store.req("blk.0.ffn_up.weight");
        const auto &dn = store.req("blk.0.ffn_down.weight");
        gpu::Buffer<float> x(3072), act(12288), out(3072);
        std::vector<float> hx(3072, 0.02f);
        x.put(hx);
        constexpr int iters = 50;
        for (int i = 0; i < 5; ++i) {
            gpu::matvec<gpu::Layout::bf16><<<12288, 256>>>(up.dev->p, x.p, act.p, 3072, 12288, 16.f);
            gpu::matvec<gpu::Layout::bf16><<<3072, 256>>>(dn.dev->p, act.p, out.p, 12288, 3072, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        auto b0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            gpu::matvec<gpu::Layout::bf16><<<12288, 256>>>(up.dev->p, x.p, act.p, 3072, 12288, 16.f);
            gpu::matvec<gpu::Layout::bf16><<<3072, 256>>>(dn.dev->p, act.p, out.p, 12288, 3072, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - b0).count() / iters;
        auto ho = out.get();
        bool finite = true;
        float maxabs = 0.f;
        for (float v : ho) {
            if (!std::isfinite(v))
                finite = false;
            maxabs = std::max(maxabs, std::abs(v));
        }
        std::cout << "  BF16 dense FFN pair (blk.0, legacy):   " << ms << " ms/call"
                  << " (" << (double(up.info->nbytes + dn.info->nbytes) / (ms * 1e6))
                  << " GB/s eff) finite=" << (finite ? "yes" : "NO") << " maxabs=" << maxabs << "\n";
        if (!finite)
            return 3;

        // Fast vectorized BF16 benchmark (side-by-side A/B)
        for (int i = 0; i < 5; ++i) {
            perf::launch_matvec_bf16(up.dev->p, x.p, act.p, 3072, 12288, 16.f);
            perf::launch_matvec_bf16(dn.dev->p, act.p, out.p, 12288, 3072, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        auto fb0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            perf::launch_matvec_bf16(up.dev->p, x.p, act.p, 3072, 12288, 16.f);
            perf::launch_matvec_bf16(dn.dev->p, act.p, out.p, 12288, 3072, -1.f);
        }
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        double fms = std::chrono::duration<double, std::milli>(Clock::now() - fb0).count() / iters;
        auto fho = out.get();
        bool ffinite = true;
        float fmaxabs = 0.f;
        for (float v : fho) {
            if (!std::isfinite(v))
                ffinite = false;
            fmaxabs = std::max(fmaxabs, std::abs(v));
        }
        std::cout << "  BF16 dense FFN pair (blk.0, FAST):     " << fms << " ms/call"
                  << " (" << (double(up.info->nbytes + dn.info->nbytes) / (fms * 1e6))
                  << " GB/s eff, " << (ms / std::max(fms, 1e-6)) << "x) finite="
                  << (ffinite ? "yes" : "NO") << " maxabs=" << fmaxabs << "\n";
        if (!ffinite)
            return 3;
    }

    // Live smoke test of gpu_rows::Recurrent<128, 64, 3, 4> on real blk.0.ssm_a/ssm_dt/ssm_norm
    if (store.map.count("blk.0.ssm_a.weight") && store.map.count("blk.0.ssm_dt.bias") &&
        store.map.count("blk.0.ssm_norm.weight")) {
        std::vector<float> a(24);
        gpu::check(STRIX_NANO_API(Memcpy)(a.data(), store.f32("blk.0.ssm_a.weight"), 24 * sizeof(float),
                                          STRIX_NANO_API(MemcpyDeviceToHost)));
        for (float &v : a)
            v = std::log(std::max(-v, 1e-12f));
        gpu::Buffer<float> log_a(24), qkv(24 * 704), taps(24 * 704 * 4), beta(24 * 3), decay(24),
            gate(24 * 64), out(24 * 64);
        log_a.put(a);
        qkv.put(std::vector<float>(24 * 704, 0.05f));
        taps.put(std::vector<float>(24 * 704 * 4, 0.25f));
        beta.put(std::vector<float>(24 * 3, 0.0f));
        decay.put(std::vector<float>(24, 0.0f));
        gate.put(std::vector<float>(24 * 64, 0.5f));
        gpu::Recurrent<128, 64, 3, 4> st(24);
        gpu::recurrence<128, 64, 3, 4><<<24, 256>>>(
            st.memory.p, st.history.p, qkv.p, taps.p, beta.p, decay.p, log_a.p,
            store.f32("blk.0.ssm_dt.bias"), gate.p, store.f32("blk.0.ssm_norm.weight"), out.p, -20.f, 1e-5f,
            1e-6f);
        gpu::check(STRIX_NANO_API(DeviceSynchronize)());
        auto ho = out.get();
        bool finite = true;
        float maxabs = 0.f;
        for (float v : ho) {
            if (!std::isfinite(v))
                finite = false;
            maxabs = std::max(maxabs, std::abs(v));
        }
        std::cout << "  GDP Recurrent<128,64,3,4>(24) on blk.0 ssm_a/dt/norm: finite="
                  << (finite ? "yes" : "NO") << " maxabs=" << maxabs << "\n";
        if (!finite)
            return 3;
    }
    return 0;
}

std::vector<unsigned> parse_ids(const std::string &s) {
    std::vector<unsigned> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty())
            ids.push_back(unsigned(std::stoul(tok)));
    }
    return ids;
}

std::vector<std::string> discover_shards(const std::string &dir) {
    std::vector<std::string> out;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf")
            out.push_back(entry.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --model-dir <dir>         Directory containing GGUF shards\n"
              << "  --shard <path>            Add explicit GGUF shard (repeatable)\n"
              << "  --validate-only           Parse & integrity-check shards without GPU upload\n"
              << "  --benchmark-shard <path>  Upload real shard & benchmark MXFP4/BF16/GDP kernels\n"
              << "  --prompt-ids <csv>        Comma-separated input token IDs (default: 1)\n"
              << "  --max-tokens <N>          Tokens to generate (default: 16)\n"
              << "  --ctx <N>                 Attention KV cache capacity (default: 4096)\n"
              << "  --vocab-tile <N>          Logit projection tile rows (default: 4096)\n"
              << "  --no-graph                Disable CUDA Graph capture/replay for decode\n"
              << "  --legacy-kernels          Use baseline gpu_rows kernels for A/B comparison\n"
              << "  --sync-load               Use single-threaded sync shard upload for A/B\n"
              << "  --prefill-chunk <N>       Chunk size for batched prefill (default: 256; 1=ref)\n"
              << "  --mtp <path>              Optional MTP drafter GGUF (loads blk.40.* only)\n"
              << "  --mtp-draft <K>           MTP speculative draft depth (default: 0)\n"
              << "  --mtp-h-first             Concat [h; emb] instead of [emb; h] in MTP eh_proj\n"
              << "  --mtp-pre-norm            Feed pre-output_norm hc_head_read to MTP hnorm\n"
              << "  --device <idx>            GPU device index (default: 0)\n";
}

} // namespace strix::nemochonk::nano

int main(int argc, char **argv) try {
    using namespace strix::nemochonk::nano;
    std::vector<std::string> shard_paths;
    std::string model_dir, bench_shard, mtp_path;
    std::string prompt_ids_str = "1";
    bool validate_only = false, use_graph = true, use_fast = true, sync_load = false;
    bool mtp_h_first = false, mtp_pre_norm = false;
    unsigned max_tokens = 16, ctx = 4096, vocab_tile = 4096, prefill_chunk = 256, mtp_draft = 0;
    int device = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model-dir")
            model_dir = next();
        else if (a == "--shard")
            shard_paths.push_back(next());
        else if (a == "--validate-only")
            validate_only = true;
        else if (a == "--benchmark-shard")
            bench_shard = next();
        else if (a == "--prompt-ids")
            prompt_ids_str = next();
        else if (a == "--max-tokens")
            max_tokens = unsigned(std::stoul(next()));
        else if (a == "--ctx")
            ctx = unsigned(std::stoul(next()));
        else if (a == "--vocab-tile")
            vocab_tile = unsigned(std::stoul(next()));
        else if (a == "--no-graph")
            use_graph = false;
        else if (a == "--legacy-kernels")
            use_fast = false;
        else if (a == "--sync-load")
            sync_load = true;
        else if (a == "--prefill-chunk")
            prefill_chunk = unsigned(std::stoul(next()));
        else if (a == "--mtp")
            mtp_path = next();
        else if (a == "--mtp-draft")
            mtp_draft = unsigned(std::stoul(next()));
        else if (a == "--mtp-h-first")
            mtp_h_first = true;
        else if (a == "--mtp-pre-norm")
            mtp_pre_norm = true;
        else if (a == "--device")
            device = std::stoi(next());
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            throw std::invalid_argument("unknown argument: " + a);
        }
    }

    gpu::check(STRIX_NANO_API(SetDevice)(device));
    STRIX_NANO_API(DeviceProp) prop{};
    gpu::check(STRIX_NANO_API(GetDeviceProperties)(&prop, device));
    std::cout << "Device " << device << ": " << prop.name
#ifdef __HIPCC__
              << " (HIP)"
#else
              << " (CUDA sm_" << prop.major << prop.minor << ")"
#endif
              << "\n";

    if (!bench_shard.empty())
        return benchmark_shard(bench_shard);

    if (!model_dir.empty()) {
        auto found = discover_shards(model_dir);
        shard_paths.insert(shard_paths.end(), found.begin(), found.end());
    }
    if (shard_paths.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    GgufSet set;
    for (size_t i = 0; i < shard_paths.size(); ++i)
        set.parse_shard(shard_paths[i], i == 0 && !validate_only, true);

    std::cout << "Model: layers=" << set.cfg.n_layers << " H=" << set.cfg.hidden << " vocab=" << set.cfg.vocab
              << " GDP_heads=" << set.cfg.gdp_heads << " attn=" << set.cfg.attn_heads << "H/"
              << set.cfg.head_dim << "D experts=" << set.cfg.experts << " top_k=" << set.cfg.top_k
              << " latent=" << set.cfg.latent << " scale=" << set.cfg.expert_scale
              << " total_tensors=" << set.tensors.size() << "\n";

    for (size_t i = 0; i < set.shards.size(); ++i) {
        const auto &m = set.shards[i];
        std::cout << "  shard[" << i << "] " << std::filesystem::path(m.path).filename().string()
                  << " size=" << m.file_size << " expected=" << m.expected_end
                  << " diff=" << (std::int64_t(m.file_size) - std::int64_t(m.expected_end))
                  << " F32=" << m.count_f32 << " BF16=" << m.count_bf16 << " MXFP4=" << m.count_mxfp4
                  << " zero_head=" << m.count_zero_head << " past_eof=" << m.count_past_eof << "\n";
    }

    if (!set.all_intact()) {
        std::cerr << "ERROR: one or more GGUF shards are truncated/corrupt (expected_end > file_size or past_eof > 0)\n";
        return 2;
    }
    size_t total_zero = 0;
    for (const auto &s : set.shards)
        total_zero += s.count_zero_head;
    if (total_zero > 0) {
        std::cerr << "WARNING: " << total_zero << " tensors have all-zero first 64 bytes\n";
    }
    if (validate_only) {
        std::cout << "Validation OK (all shard bounds verified).\n";
        return 0;
    }

    // Load all shards resident onto GPU
    NanoRunner runner(set.cfg, ctx, vocab_tile, use_fast, use_graph);
    runner.prefill_chunk = prefill_chunk;
    auto t0 = Clock::now();
    for (size_t i = 0; i < set.shards.size(); ++i) {
        if (sync_load)
            runner.store.load_shard(set, i, false);
        else
            runner.store.load_shard_fast(set, i, false);
    }
    runner.init_layers(set);
    if (!mtp_path.empty()) {
        runner.mtp_drafter =
            std::make_unique<mtp::MtpDrafter<GgufSet, ResidentStore, ModelConfig>>(set.cfg, ctx, 40);
        runner.mtp_drafter->load(mtp_path);
    }
    if (use_fast && prefill_chunk > 1)
        runner.ensure_prefill_scratch(std::max(prefill_chunk, mtp_draft + 1));
    gpu::check(STRIX_NANO_API(DeviceSynchronize)());
    double load_s = std::chrono::duration<double>(Clock::now() - t0).count();

    size_t free_b = 0, total_b = 0;
    gpu::check(STRIX_NANO_API(MemGetInfo)(&free_b, &total_b));
    std::cout << std::fixed << std::setprecision(2) << "Loaded "
              << (double(runner.store.total_bytes) / double(1ULL << 30)) << " GiB in " << load_s << " s"
              << " (" << (sync_load ? "sync" : "pinned-async") << ")"
              << " | kernels=" << (use_fast ? "fast" : "legacy")
              << " graph=" << ((use_fast && use_graph) ? "on" : "off")
              << " prefill_chunk=" << prefill_chunk
              << " mtp=" << (runner.mtp_drafter ? "loaded" : "off")
              << " | VRAM used=" << (double(total_b - free_b) / double(1ULL << 30)) << " / "
              << (double(total_b) / double(1ULL << 30)) << " GiB\n";

    auto prompt = parse_ids(prompt_ids_str);
    if (prompt.empty())
        prompt.push_back(set.cfg.bos_id);

    if (mtp_draft > 4)
        throw std::invalid_argument("--mtp-draft must be in [0, 4]");
    const bool use_mtp = (mtp_draft > 0 && runner.mtp_drafter != nullptr);

    auto p0 = Clock::now();
    unsigned pos = 0;
    const unsigned chunk = std::max(1U, prefill_chunk);
    if (use_fast && chunk > 1 && prompt.size() > 1) {
        const size_t n_prompt = prompt.size();
        for (size_t off = 0; off < n_prompt; off += chunk) {
            const unsigned t = unsigned(std::min<size_t>(chunk, n_prompt - off));
            runner.forward_batch(prompt.data() + off, t, pos, false);
            if (use_mtp) {
                // Populate MTP drafter's attn_cache for prompt pairs (emb(P[pos+i+1]), h[pos+i])
                const auto &emb = runner.store.req("token_embd.weight");
                const float *h_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
                for (unsigned i = 0; i + 1 < t; ++i) {
                    const unsigned mpos = pos + i;
                    const unsigned next_tok = prompt[off + i + 1];
                    gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.d_token_id.p, &next_tok, sizeof(unsigned),
                                                           STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
                    gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.d_mtp_pos.p, &mpos, sizeof(unsigned),
                                                           STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
                    perf::embed_replicate_device_kernel<<<(set.cfg.hidden + 255) / 256, 256, 0, runner.stream>>>(
                        reinterpret_cast<const std::uint16_t *>(emb.dev->p), runner.d_token_id.p,
                        runner.mtp_emb_buf.p, nullptr, set.cfg.hidden, 0);
                    runner.mtp_drafter->draft_step(runner.mtp_emb_buf.p,
                                                   h_src + size_t(i) * set.cfg.hidden,
                                                   runner.d_mtp_pos.p, runner.mtp_h_out.p, runner.stream,
                                                   mtp_h_first);
                }
            }
            pos += t;
        }
    } else {
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (use_mtp && i > 0) {
                // Save previous token's hidden state in mtp_prev_h, then feed (emb(prompt[i]), prev_h) at pos-1
                const unsigned mpos = pos - 1;
                const unsigned cur_tok = prompt[i];
                gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.d_token_id.p, &cur_tok, sizeof(unsigned),
                                                       STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
                gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.d_mtp_pos.p, &mpos, sizeof(unsigned),
                                                       STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
                const auto &emb = runner.store.req("token_embd.weight");
                perf::embed_replicate_device_kernel<<<(set.cfg.hidden + 255) / 256, 256, 0, runner.stream>>>(
                    reinterpret_cast<const std::uint16_t *>(emb.dev->p), runner.d_token_id.p,
                    runner.mtp_emb_buf.p, nullptr, set.cfg.hidden, 0);
                runner.mtp_drafter->draft_step(runner.mtp_emb_buf.p, runner.mtp_prev_h.p, runner.d_mtp_pos.p,
                                               runner.mtp_h_out.p, runner.stream);
            }
            runner.forward_token(prompt[i], pos++, false);
            if (use_mtp) {
                gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.mtp_prev_h.p, runner.x_buf.p,
                                                       set.cfg.hidden * sizeof(float),
                                                       STRIX_NANO_API(MemcpyDeviceToDevice), runner.stream));
            }
        }
    }
    bool finite = true;
    unsigned next_id = runner.argmax_logits(finite);
    if (use_mtp) {
        const float *h_last =
            mtp_pre_norm ? (runner.pf.h_raw_all->p + size_t(std::min<size_t>(chunk, prompt.size()) - 1) *
                                                         set.cfg.hidden)
                         : runner.x_buf.p;
        if (use_fast && chunk > 1 && prompt.size() > 1) {
            const unsigned last_t = unsigned(((prompt.size() - 1) % chunk));
            h_last = (mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p) +
                     size_t(last_t) * set.cfg.hidden;
        }
        gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.mtp_prev_h.p, h_last, set.cfg.hidden * sizeof(float),
                                               STRIX_NANO_API(MemcpyDeviceToDevice), runner.stream));
    }
    gpu::check(STRIX_NANO_API(StreamSynchronize)(runner.stream));
    double prefill_s = std::chrono::duration<double>(Clock::now() - p0).count();
    if (!finite) {
        std::cerr << "ERROR: non-finite logits on prefill\n";
        return 3;
    }

    std::vector<unsigned> generated;
    generated.push_back(next_id);
    size_t mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
    auto d0 = Clock::now();
    if (use_mtp) {
        runner.ensure_prefill_scratch(mtp_draft + 1);
        runner.ensure_gdp_snaps(mtp_draft + 1);
        const auto &emb = runner.store.req("token_embd.weight");
        const auto *emb_p = reinterpret_cast<const std::uint16_t *>(emb.dev->p);
        unsigned h_draft[4]{};
        unsigned h_target[5]{};

        while (generated.size() < max_tokens && next_id != set.cfg.eos_id) {
            const unsigned remaining = unsigned(max_tokens - generated.size());
            const unsigned K = std::min(mtp_draft, remaining > 0 ? remaining - 1 : 0U);
            if (K == 0) {
                runner.forward_token(next_id, pos++, false);
                next_id = runner.argmax_logits(finite);
                if (!finite) {
                    std::cerr << "ERROR: non-finite logits on final MTP token\n";
                    return 3;
                }
                generated.push_back(next_id);
                break;
            }

            // 1. Draft K tokens on device (ZERO host syncs between draft steps!)
            gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.d_token_id.p, &next_id, sizeof(unsigned),
                                                   STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
            const float *prev_h_ptr = runner.mtp_prev_h.p;
            for (unsigned k = 0; k < K; ++k) {
                const unsigned mpos = pos - 1 + k;
                const unsigned *tok_ptr = (k == 0) ? runner.d_token_id.p : (runner.d_draft_ids.p + (k - 1));
                gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.d_mtp_pos.p, &mpos, sizeof(unsigned),
                                                       STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
                perf::embed_replicate_device_kernel<<<(set.cfg.hidden + 255) / 256, 256, 0, runner.stream>>>(
                    emb_p, tok_ptr, runner.mtp_emb_buf.p, nullptr, set.cfg.hidden, 0);
                runner.mtp_drafter->draft_step(runner.mtp_emb_buf.p, prev_h_ptr, runner.d_mtp_pos.p,
                                               runner.mtp_h_out.p, runner.stream, mtp_h_first);
                runner.argmax_to_device(runner.mtp_h_out.p, runner.d_draft_ids.p + k);
                prev_h_ptr = runner.mtp_h_out.p;
            }

            // 2. Build verify batch V = [next_id, draft[0..K-1]] directly on device
            gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.pf.d_tok_ids->p, &next_id, sizeof(unsigned),
                                                   STRIX_NANO_API(MemcpyHostToDevice), runner.stream));
            gpu::check(STRIX_NANO_API(MemcpyAsync)(runner.pf.d_tok_ids->p + 1, runner.d_draft_ids.p,
                                                   K * sizeof(unsigned), STRIX_NANO_API(MemcpyDeviceToDevice),
                                                   runner.stream));
            // 3. Verify all K+1 tokens in ONE batched target forward pass (with GDP snapshots!)
            runner.forward_batch(nullptr, K + 1, pos, true);
            // 4. Batched vocab argmax (reads output.weight ONCE for all K+1 tokens!)
            gpu::check(STRIX_NANO_API(MemcpyAsync)(h_draft, runner.d_draft_ids.p, K * sizeof(unsigned),
                                                   STRIX_NANO_API(MemcpyDeviceToHost), runner.stream));
            runner.argmax_batch(runner.pf.h_all->p, K + 1, h_target, finite);
            if (!finite) {
                std::cerr << "ERROR: non-finite logits during MTP verify\n";
                return 3;
            }

            // 5. Exact greedy prefix acceptance
            unsigned accepted = 0;
            while (accepted < K && h_target[accepted] == h_draft[accepted])
                ++accepted;

            ++mtp_rounds;
            mtp_drafted += K;
            mtp_accepted += accepted;

            for (unsigned i = 0; i < accepted && generated.size() < max_tokens; ++i) {
                generated.push_back(h_draft[i]);
                if (h_draft[i] == set.cfg.eos_id) {
                    next_id = set.cfg.eos_id;
                    break;
                }
            }
            if (next_id != set.cfg.eos_id && generated.size() < max_tokens) {
                next_id = h_target[accepted];
                generated.push_back(next_id);
            }

            // 6. Commit/rollback GDP state & advance position
            if (accepted < K)
                runner.restore_gdp_snap(accepted);
            const float *hv_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
            gpu::check(STRIX_NANO_API(MemcpyAsync)(
                runner.mtp_prev_h.p, hv_src + size_t(accepted) * set.cfg.hidden,
                set.cfg.hidden * sizeof(float), STRIX_NANO_API(MemcpyDeviceToDevice), runner.stream));
            pos += accepted + 1;
        }
    } else {
        for (unsigned step = 1; step < max_tokens && next_id != set.cfg.eos_id; ++step) {
            if (use_fast && use_graph) {
                runner.forward_token(next_id, pos++, true);
                next_id = runner.read_device_argmax(finite);
            } else {
                runner.forward_token(next_id, pos++, false);
                next_id = runner.argmax_logits(finite);
            }
            if (!finite) {
                std::cerr << "ERROR: non-finite logits at step " << step << "\n";
                return 3;
            }
            generated.push_back(next_id);
        }
    }
    gpu::check(STRIX_NANO_API(StreamSynchronize)(runner.stream));
    double decode_s = std::chrono::duration<double>(Clock::now() - d0).count();

    std::cout << "Prefill: " << prompt.size() << " tok in " << prefill_s << " s ("
              << (double(prompt.size()) / std::max(prefill_s, 1e-9)) << " tok/s)\n";
    if (generated.size() > 1)
        std::cout << "Decode: " << (generated.size() - 1) << " tok in " << decode_s << " s ("
                  << (double(generated.size() - 1) / std::max(decode_s, 1e-9)) << " tok/s)\n";
    if (use_mtp && mtp_rounds > 0) {
        std::cout << "MTP: K=" << mtp_draft << " rounds=" << mtp_rounds << " drafted=" << mtp_drafted
                  << " accepted=" << mtp_accepted << " ("
                  << (100.0 * double(mtp_accepted) / std::max<size_t>(1, mtp_drafted)) << "%) avg_tok/round="
                  << (double(mtp_accepted + mtp_rounds) / double(mtp_rounds)) << "\n";
    }
    std::cout << "Token IDs:";
    for (unsigned id : generated)
        std::cout << " " << id;
    std::cout << "\n";
    if (!set.vocab_tokens.empty()) {
        std::cout << "Text: ";
        for (unsigned id : generated) {
            if (id < set.vocab_tokens.size())
                std::cout << set.vocab_tokens[id];
        }
        std::cout << "\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
