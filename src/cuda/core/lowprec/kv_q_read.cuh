#pragma once

#include "warp_gemm.cuh"
#include "../../arch/native_nvfp4.hpp"
#include "strix/attn/head_shapes.hpp"
#include "strix/lowprec/kv_q.hpp"
#include "strix/lowprec/resolver.hpp"

#include <algorithm>
#include <cstdint>

namespace strix::cuda::core::lowprec::kv_q_read {
namespace kv = ::strix::lowprec::kv_q;
namespace lp = ::strix::lowprec;

namespace detail {

struct NvMma {
    template <lp::Format F>
    __host__ __device__ static constexpr unsigned key_step() {
        if constexpr (F == lp::Format::nvfp4) return 64U;
        if constexpr (F == lp::Format::fp8_e4m3) return 32U;
        return 16U; // Group-scaled INT8 is padded to the K32 instruction.
    }

    __device__ static void sync() { __syncthreads(); }

    template <lp::Format F>
    __device__ static void product([[maybe_unused]] unsigned lane, [[maybe_unused]] const auto& a,
                                   [[maybe_unused]] const auto& b, [[maybe_unused]] const auto& sa,
                                   [[maybe_unused]] const auto& sb, [[maybe_unused]] float* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr unsigned elements = 32U / kv::detail::code_word_bits<F>();
        for (unsigned col = 0; col < kv::tile_rows; col += 8U) {
            const lowprec::detail::WarpTile tile{0U, col, lane / 4U, lane % 4U};
            const auto a_word = [&](std::size_t row, unsigned k) {
                return k < key_step<F>() ? kv::detail::word<F>(a, static_cast<unsigned>(row), k) : 0U;
            };
            const auto b_word = [&](std::size_t row, unsigned k) {
                return k < key_step<F>() ? kv::detail::word<F>(b, static_cast<unsigned>(row), k) : 0U;
            };
            std::uint32_t af[4], bf[2];
            tile.fragments<elements>(af, bf, a_word, b_word);
            float acc[4]{};
            if constexpr (F == lp::Format::bf16) {
                ptx::mma_bf16(acc, af[0], af[1], af[2], af[3], bf[0], bf[1]);
            } else if constexpr (F == lp::Format::fp16) {
                ptx::mma_f16(acc, af[0], af[1], af[2], af[3], bf[0], bf[1]);
            } else if constexpr (F == lp::Format::int8) {
                int dots[4];
                ptx::mma_s8_seeded(dots, af[0], af[1], af[2], af[3], bf[0], bf[1], 0);
                for (unsigned i = 0; i < 4U; ++i) acc[i] = static_cast<float>(dots[i]);
            } else if constexpr (F == lp::Format::fp8_e4m3) {
                mma_fp8(acc, af, bf[0], bf[1]);
            } else if constexpr (F == lp::Format::nvfp4) {
                std::uint32_t a_scale = 0U, b_scale = 0U;
                for (unsigned j = 0; j < 4U; ++j) {
                    a_scale |= sa(lane / 4U + 8U * (lane & 1U), j) << (8U * j);
                    b_scale |= sb(col + lane / 4U, j) << (8U * j);
                }
                nvfp4::mma_detail::m16n8k64(acc, af[0], af[1], af[2], af[3], bf[0], bf[1], a_scale, b_scale);
            }

            for (unsigned i = 0; i < 4U; ++i)
                out[tile.m_offset(i) * kv::tile_rows + col + tile.n_offset(i)] = acc[i];
        }
#else
        if constexpr (F == lp::Format::bf16) kv::detail::scalar_bf16(lane, a, b, out);
        else __trap();
#endif
    }
};

template <lp::Format F>
__global__ void read_kernel(lp::KvQReadContract contract, lp::KvQReadArgs args) {
    __shared__ kv::detail::Scratch scratch;
    extern __shared__ float accum[];
    const auto head = kv::detail::bind_head(args, contract, blockIdx.y);
    kv::detail::run_tile<NvMma, F>(head, blockIdx.x * kv::tile_rows, threadIdx.x, scratch, accum);
}

struct ReadShape {
    unsigned lanes = 0, query_rows = 0, query_heads = 0, kv_heads = 0;
    unsigned head_dim = 0, value_dim = 0, key_rows = 0, splits = 1;
    bool group_decode_heads = false;

    [[nodiscard]] __host__ __device__ constexpr kv::SplitWorkspace workspace() const {
        return {lanes, query_rows, query_heads, value_dim, splits};
    }
};

__host__ __device__ inline bool fits(ReadShape shape, const lp::KvQReadArgs& a) {
    return a.query_rows <= shape.query_rows && a.query_heads == shape.query_heads && a.kv_heads == shape.kv_heads &&
           a.head_dim == shape.head_dim && a.value_dim == shape.value_dim && a.kv_rows <= shape.key_rows &&
           (shape.splits == 1U || a.selection.key_positions || a.kv_rows == 0U ||
            (a.kv_position < UINT32_MAX && a.kv_rows <= UINT32_MAX - a.kv_position));
}

__device__ inline bool live_lane(const kv::Lane& lane, std::uint64_t expected, ReadShape shape) {
    return lane.generation != 0U && lane.generation == expected && fits(shape, lane.read);
}

template <lp::Format F>
__global__ void tiled_lanes_kernel(lp::KvQReadContract contract, ReadShape shape, const kv::Lane* lanes,
                                   const std::uint64_t* generations, float* partials, const unsigned* failure) {
    const unsigned slot = blockIdx.z / shape.splits;
    const auto& lane = lanes[slot];
    const unsigned first = blockIdx.x * kv::tile_rows;
    if ((failure && *failure != 0U) || !live_lane(lane, generations[slot], shape) || first >= lane.read.query_rows)
        return;
    __shared__ kv::detail::Scratch scratch;
    extern __shared__ float accum[];
    const auto group = shape.group_decode_heads ? shape.query_heads / shape.kv_heads : 1U;
    const auto first_head = blockIdx.y * group;
    const auto head = kv::detail::bind_head(lane.read, contract, first_head, lane.options);
    kv::detail::Partial target;
    if (shape.splits != 1U) {
        const unsigned split = blockIdx.z % shape.splits;
        const unsigned rows = min(kv::tile_rows, head.query_rows - first);
        const auto keys = kv::split_tile(head, first, rows, head.key_rows);
        if (split >= keys.plan.splits || keys.plan.splits > shape.splits) return;
        const auto layout = shape.workspace();
        target = {partials + layout.record(slot, first_head, first, split),
                  std::size_t{shape.splits} * (std::size_t{shape.value_dim} + 2U), keys.interval(split)};
        if (shape.group_decode_heads) target.row_stride *= shape.query_rows;
    }
    if (shape.group_decode_heads)
        kv::detail::run_tile<NvMma, F, true>(head, first, threadIdx.x, scratch, accum, target, group);
    else
        kv::detail::run_tile<NvMma, F>(head, first, threadIdx.x, scratch, accum, target);
}

static __global__ void merge_lanes_kernel(lp::KvQReadContract contract, ReadShape shape, const kv::Lane* lanes,
                                          const std::uint64_t* generations, const float* partials,
                                          const unsigned* failure) {
    const auto& lane = lanes[blockIdx.z];
    const unsigned row = blockIdx.x;
    if ((failure && *failure != 0U) || !live_lane(lane, generations[blockIdx.z], shape) || row >= lane.read.query_rows)
        return;
    const auto head = kv::detail::bind_head(lane.read, contract, blockIdx.y, lane.options);
    const auto first = row / kv::tile_rows * kv::tile_rows;
    const auto rows = min(kv::tile_rows, head.query_rows - first);
    const unsigned splits = kv::split_tile(head, first, rows, head.key_rows).plan.splits;
    if (splits > shape.splits) return;
    const auto layout = shape.workspace();
    const auto* record = partials + layout.record(blockIdx.z, blockIdx.y, row, 0U);
    const auto stride = std::size_t{shape.value_dim} + 2U;
    const auto sink = kv::detail::sink_score(head, row);
    auto maximum = sink;
    for (unsigned i = 0; i < splits; ++i) maximum = fmaxf(maximum, record[i * stride]);
    __shared__ float weights[attn_split::kMaxSplits];
    __shared__ float denominator;
    for (unsigned i = threadIdx.x; i < splits; i += blockDim.x)
        weights[i] = record[i * stride + 1U] == 0.0F ? 0.0F : expf(record[i * stride] - maximum);
    __syncthreads();
    if (threadIdx.x == 0U) {
        float sum = lane.options.sinks.logits && sink != kv::detail::sf::u2f(0xff800000U)
                        ? expf(sink - maximum) : 0.0F;
        for (unsigned i = 0; i < splits; ++i) sum = fmaf(weights[i], record[i * stride + 1U], sum);
        denominator = sum;
    }
    __syncthreads();
    auto* output = reinterpret_cast<float*>(static_cast<std::uint8_t*>(head.output.data) +
                                             row * head.output.row_stride_bytes);
    for (unsigned col = threadIdx.x; col < head.value_width; col += blockDim.x) {
        float n = 0.0F;
        for (unsigned i = 0; i < splits; ++i) n = fmaf(weights[i], record[i * stride + 2U + col], n);
        output[col] = denominator == 0.0F ? 0.0F : n / denominator;
    }
}

} // namespace detail

inline constexpr bool supports_native(lp::DeviceCaps caps, lp::MatrixClass matrix) {
    if (caps.family != lp::InstructionFamily::nv_mma && caps.family != lp::InstructionFamily::nv_wgmma &&
        caps.family != lp::InstructionFamily::nv_blackwell) return false;
    if (!caps.supports(matrix)) return false;
#if defined(STRIX_CUDA_NATIVE_NVFP4)
    if (matrix == lp::MatrixClass::nvfp4) return lp::matches_device(lp::Device::sm_120, caps.device);
#endif
    return matrix == lp::MatrixClass::bf16 || matrix == lp::MatrixClass::fp16 || matrix == lp::MatrixClass::int8 || matrix == lp::MatrixClass::fp8_e4m3;
}

namespace detail {

inline cudaError_t admit(const lp::Resolution<lp::KvQReadContract>& resolution, lp::Format& format,
                         cudaDeviceProp& prop) {
    const auto& contract = resolution.candidate.contract;
    const auto matrix = resolution.candidate.matrix;
    const bool fallback = resolution.body == lp::Body::dequant_bf16;
    if (resolution.candidate.minimum_tier == lp::Tier::exact && (fallback || contract.k.format == lp::Format::fp16 || contract.v.format == lp::Format::fp16 ||
        !lp::exact_storage(contract)))
        return cudaErrorNotSupported;
    format = fallback ? lp::Format::bf16 : contract.k.format;
    if (!fallback && (resolution.body != lp::Body::native || !kv::native_contract(contract, format) ||
        !((format == lp::Format::bf16 && matrix == lp::MatrixClass::bf16) ||
          (format == lp::Format::fp16 && matrix == lp::MatrixClass::fp16) ||
          (format == lp::Format::int8 && matrix == lp::MatrixClass::int8) ||
          (format == lp::Format::fp8_e4m3 && matrix == lp::MatrixClass::fp8_e4m3) ||
          (format == lp::Format::nvfp4 && matrix == lp::MatrixClass::nvfp4)))) return cudaErrorNotSupported;
    int ordinal = 0;
    if (const auto err = cudaGetDevice(&ordinal); err != cudaSuccess) return err;
    if (const auto err = cudaGetDeviceProperties(&prop, ordinal); err != cudaSuccess) return err;
    const auto caps = lp::capabilities(lp::device_for_sm(static_cast<unsigned>(prop.major),
                                                       static_cast<unsigned>(prop.minor)));
    if (!fallback && !supports_native(caps, matrix)) return cudaErrorNotSupported;
    return format == lp::Format::nvfp4 ? ::strix::cuda::arch::native_nvfp4_status() : cudaSuccess;
}

inline cudaError_t admit_kernel(auto kernel, lp::Format format, const cudaDeviceProp& prop, std::size_t bytes) {
    cudaFuncAttributes attributes{};
    if (const auto err = cudaFuncGetAttributes(&attributes, kernel); err != cudaSuccess) return err;
    // JIT can raise binaryVersion without replacing the pre-sm89 FP8 trap.
    if ((format == lp::Format::fp8_e4m3 && (attributes.binaryVersion < 89 || attributes.ptxVersion < 89)) ||
        (format == lp::Format::nvfp4 && attributes.binaryVersion < 120) ||
        ((format == lp::Format::int8 || format == lp::Format::fp16) && attributes.binaryVersion < 80)) return cudaErrorNotSupported;
    if (attributes.sharedSizeBytes > prop.sharedMemPerBlock ||
        bytes > prop.sharedMemPerBlock - attributes.sharedSizeBytes) {
        if (attributes.sharedSizeBytes > prop.sharedMemPerBlockOptin ||
            bytes > prop.sharedMemPerBlockOptin - attributes.sharedSizeBytes) return cudaErrorInvalidValue;
        // Keep this idempotent for simultaneous requests with different value widths.
        const auto maximum = prop.sharedMemPerBlockOptin - attributes.sharedSizeBytes;
        if (const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(maximum)); err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

} // namespace detail

inline cudaError_t enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& resolution,
                           cudaStream_t stream) {
    const auto& contract = resolution.candidate.contract;
    auto bound = args;
    if (!kv::bind_read(contract, bound)) return cudaErrorInvalidValue;
    if (args.query_rows == 0U) return cudaSuccess;
    lp::Format format{};
    cudaDeviceProp prop{};
    if (const auto err = detail::admit(resolution, format, prop); err != cudaSuccess) return err;
    const auto bytes = kv::detail::shared_bytes(static_cast<unsigned>(args.value_dim)) - sizeof(kv::detail::Scratch);
    const auto kernel = format == lp::Format::nvfp4 ? detail::read_kernel<lp::Format::nvfp4> :
                        format == lp::Format::fp8_e4m3 ? detail::read_kernel<lp::Format::fp8_e4m3> :
                        format == lp::Format::int8 ? detail::read_kernel<lp::Format::int8> :
                        format == lp::Format::fp16 ? detail::read_kernel<lp::Format::fp16> :
                                                     detail::read_kernel<lp::Format::bf16>;
    if (const auto err = detail::admit_kernel(kernel, format, prop, bytes); err != cudaSuccess) return err;
    const dim3 blocks(kv::tiles(static_cast<unsigned>(args.query_rows)), static_cast<unsigned>(args.query_heads));
    kernel<<<blocks, 32U, bytes, stream>>>(contract, bound);
    return cudaGetLastError();
}

using ReadShape = detail::ReadShape;

class ReadProgram {
public:
    // Single-pass for compact prefill tiles; split+fold for long key bands.
    // The caller pins the selected execution identity to this shape.
    [[nodiscard]] static cudaError_t prepare(const lp::Resolution<lp::KvQReadContract>& resolution,
                                               ReadShape shape, bool split_keys, ReadProgram& result) {
        result = {};
        if (shape.lanes == 0U || shape.query_rows == 0U || shape.query_heads == 0U || shape.kv_heads == 0U ||
            shape.query_heads % shape.kv_heads != 0U || !::strix::attn::head_shapes::packed_reader_admits_head_dim(shape.head_dim) ||
            shape.value_dim != shape.head_dim || shape.query_rows > UINT32_MAX - 63U ||
            shape.key_rows > UINT32_MAX - 63U) return cudaErrorInvalidValue;
        const unsigned max_units = shape.key_rows <= 1U ? shape.key_rows :
                                   (shape.key_rows - 2U) / attn_split::kDecodeShape.unit + 2U;
        shape.splits = split_keys ? std::max(1U, std::min(attn_split::kMaxSplits, max_units)) : 1U;
        const auto group = shape.query_heads / shape.kv_heads;
        shape.group_decode_heads = shape.query_rows == 1U && group > 1U && group <= kv::tile_rows;
        lp::Format format{};
        cudaDeviceProp prop{};
        if (const auto err = detail::admit(resolution, format, prop); err != cudaSuccess) return err;
        if (shape.query_rows > static_cast<unsigned>(prop.maxGridSize[0]) ||
            shape.query_heads > static_cast<unsigned>(prop.maxGridSize[1]) ||
            shape.lanes > static_cast<unsigned>(prop.maxGridSize[2]) / shape.splits)
            return cudaErrorInvalidValue;
        const auto workspace = shape.splits > 1U ? shape.workspace().bytes() : 0U;
        if (shape.splits > 1U && workspace == 0U) return cudaErrorInvalidValue;
        const auto kernel = format == lp::Format::nvfp4 ? detail::tiled_lanes_kernel<lp::Format::nvfp4> :
                            format == lp::Format::fp8_e4m3 ? detail::tiled_lanes_kernel<lp::Format::fp8_e4m3> :
                            format == lp::Format::int8 ? detail::tiled_lanes_kernel<lp::Format::int8> :
                        format == lp::Format::fp16 ? detail::tiled_lanes_kernel<lp::Format::fp16> :
                                                         detail::tiled_lanes_kernel<lp::Format::bf16>;
        const auto shared = kv::detail::shared_bytes(shape.value_dim) - sizeof(kv::detail::Scratch);
        if (const auto err = detail::admit_kernel(kernel, format, prop, shared); err != cudaSuccess) return err;
        result.kernel_ = kernel;
        result.shape_ = shape;
        result.contract_ = resolution.candidate.contract;
        result.shared_ = shared;
        result.workspace_ = workspace;
        return cudaSuccess;
    }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return workspace_; }
    [[nodiscard]] std::string_view schedule_identity() const noexcept {
        return kernel_ ? kv::schedule_identity(shape_.group_decode_heads, shape_.splits > 1U) : std::string_view{};
    }

    // Normalize host descriptors before an ordered upload to the stable lane
    // array. Generations are published with the slot lease they represent.
    [[nodiscard]] bool bind_lane(kv::Lane& lane) const {
        if (!kernel_) return false;
        if (lane.generation == 0U) return true;
        const auto& bias = lane.options.bias;
        const auto& sink = lane.options.sinks;
        return detail::fits(shape_, lane.read) &&
               (bias.extent == 0U || (bias.logits && bias.heads == shape_.query_heads)) &&
               (!sink.logits || sink.heads == shape_.query_heads) && kv::bind_read(contract_, lane.read);
    }

    [[nodiscard]] cudaError_t enqueue(const kv::Lane* lanes, const std::uint64_t* generations, float* workspace,
                                      std::size_t bytes, cudaStream_t stream, const unsigned* failure = nullptr) const {
        if (!kernel_ || !lanes || !generations || bytes < workspace_ ||
            (workspace_ != 0U && (!workspace || reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0U)))
            return cudaErrorInvalidValue;
        const dim3 blocks(kv::tiles(shape_.query_rows),
                          shape_.group_decode_heads ? shape_.kv_heads : shape_.query_heads, shape_.lanes * shape_.splits);
        kernel_<<<blocks, 32U, shared_, stream>>>(contract_, shape_, lanes, generations, workspace, failure);
        if (const auto err = cudaGetLastError(); err != cudaSuccess || workspace_ == 0U) return err;
        const dim3 rows(shape_.query_rows, shape_.query_heads, shape_.lanes);
        detail::merge_lanes_kernel<<<rows, 32U, 0U, stream>>>(contract_, shape_, lanes, generations, workspace, failure);
        return cudaGetLastError();
    }

private:
    decltype(&detail::tiled_lanes_kernel<lp::Format::bf16>) kernel_ = nullptr;
    lp::KvQReadContract contract_{};
    ReadShape shape_{};
    std::size_t shared_ = 0, workspace_ = 0;
};

} // namespace strix::cuda::core::lowprec::kv_q_read
