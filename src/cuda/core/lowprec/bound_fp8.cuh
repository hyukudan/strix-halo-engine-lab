#pragma once

// Included by the dense scheduler after its tile, epilogue and launch policy definitions.
// The bound operands keep their established permutation and reduction order.
// ------------------------------------------------------------------------------------ FAST/TURBO e4m3 x e4m3 GEMM (sm_120)
// y[r][o] = gscale * 8 * rscale[r] * sum_k W8[o][k] * X8[r][k], W8 = nvfp4_expand_e4m3 (permuted inside every 128 inputs), X8 =
// quant_e4m3_kernel (same permutation). mma.sync m16n8k32 e4m3 (f32 accumulate); no segment order (bit-changing by design).
// A stage unit is BKB * 64 inputs = BKB * 64 bytes per row; the shared geometry is that of the 16-bit kernel with BKB blocks
// (rows of 32 * BKB 16-bit words): thread q reads 8-byte units 2q + s, s = 0, 1 (one k32 step each) = a0/a2 resp. b0/b1.
template <int NT, int BKB, int STG>
using Cfg8 = tall::Dense8<NT, BKB, STG>;

template <int NT, int BKB, int STG, bool RowScaled>
__device__ __forceinline__ void load_unit8(const BigArgs& a, std::uint16_t* sbase, std::uint32_t o0, std::uint32_t r0,
                                          std::uint32_t un, const RowE4m3Args* row_args) {
    using C = Cfg8<NT, BKB, STG>;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t sb = static_cast<std::uint32_t>(__cvta_generic_to_shared(sbase));
    const unsigned char* A8 = reinterpret_cast<const unsigned char*>(a.A);
    const unsigned char* P8 = reinterpret_cast<const unsigned char*>(a.P);
    const std::size_t weight_stride = RowScaled ? row_args->weight_row : a.in;
    const std::size_t activation_stride = RowScaled ? row_args->activation_row : a.in;
#pragma unroll
    for (int i = 0; i < BM * C::RU / 256; ++i) {
        const std::uint32_t idx = tid + 256 * i, r = idx / C::RU, u = idx % C::RU;
        const std::uint32_t orow = min(o0 + r, a.out - 1);
        cp8(sb + (r * C::UK + ((u ^ swz_mask<BKB>(r)) * 4)) * 2, A8 + static_cast<std::size_t>(orow) * weight_stride + un * (64 * BKB) + u * 8);
    }
#pragma unroll
    for (int i = 0; i < C::BN * C::RU / 256; ++i) {
        const std::uint32_t idx = tid + 256 * i, r = idx / C::RU, u = idx % C::RU;
        const std::uint32_t row = RowScaled ? min(r0 + r, a.rows - 1U) : r0 + r;
        cp8(sb + (C::A_ELEMS + r * C::UK + ((u ^ swz_mask<BKB>(r)) * 4)) * 2, P8 + static_cast<std::size_t>(row) * activation_stride + un * (64 * BKB) + u * 8);
    }
}

template <int NT, int BKB, int STG, bool RowScaled>
__device__ __forceinline__ void run_big_f8(const BigArgs& a, std::uint16_t* smem, const RowE4m3Args* row_args) {
    using C = Cfg8<NT, BKB, STG>;
    std::uint32_t tx, ty;
    {
        const std::uint32_t per = a.group * a.tiles_y, grp = blockIdx.x / per, rem = blockIdx.x % per;
        const std::uint32_t gsz = min(a.group, a.tiles_x - grp * a.group);
        ty = rem / gsz;
        tx = grp * a.group + rem % gsz;
    }
    const std::uint32_t o0 = tx * BM, r0 = ty * C::BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int swz = swz_mask<BKB>(g);
    const int wm = warp & 1, wn = warp >> 1;
    float acc[4][NT][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;
    const std::uint32_t nu = a.in / (64 * BKB);
    std::uint32_t nload = 0;
#pragma unroll
    for (int s = 0; s < STG - 1; ++s) {
        if (nload < nu) load_unit8<NT, BKB, STG, RowScaled>(a, smem + s * C::STAGE_ELEMS, o0, r0, nload, row_args);
        ++nload;
        cp_commit();
    }
    for (std::uint32_t n = 0; n < nu; ++n) {
        cp_wait<STG - 2>();
        __syncthreads();
        if (nload < nu) load_unit8<NT, BKB, STG, RowScaled>(a, smem + (nload % STG) * C::STAGE_ELEMS, o0, r0, nload, row_args);
        ++nload;
        cp_commit();
        const std::uint16_t* sA = smem + (n % STG) * C::STAGE_ELEMS;
        const std::uint16_t* sB = sA + C::A_ELEMS;
#pragma unroll
        for (int blk = 0; blk < BKB; ++blk)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int pu = (blk * 8 + 2 * q + s) ^ swz;
                uint2 af[4][2];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        af[mt][h] = *reinterpret_cast<const uint2*>(sA + (wm * 64 + mt * 16 + h * 8 + g) * C::UK + pu * 4);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint2 bf = *reinterpret_cast<const uint2*>(sB + (wn * NT * 8 + nt * 8 + g) * C::UK + pu * 4);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        const std::uint32_t av[4] = {af[mt][0].x, af[mt][1].x, af[mt][0].y, af[mt][1].y};
                        ::strix::cuda::core::lowprec::mma_fp8<false, false, true>(acc[mt][nt], av, bf.x, bf.y);
                    }
                }
            }
    }
    cp_wait<0>();
    float rsv[NT][2];  // this thread's row scales, loaded once before any store (rscale must not overlap y)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const std::uint32_t r = r0 + wn * NT * 8 + nt * 8 + 2 * q + j;
            if constexpr (RowScaled) {
                const auto* scales = reinterpret_cast<const unsigned char*>(a.rscale);
                rsv[nt][j] = r < a.rows
                    ? *reinterpret_cast<const float*>(scales + std::size_t{r} * row_args->activation_scale_row)
                    : 0.0f;
            } else {
                rsv[nt][j] = r < a.rows ? a.rscale[r] : 0.0f;
            }
        }
    if constexpr (RowScaled) {
        big_epilogue<NT, false, 4, true>(a, o0, r0, wm, wn, g, q, [&](int mt, int nt, int k, int j) {
            const std::uint32_t o = o0 + wm * 64 + mt * 16 + (k / 2) * 8 + g;
            const auto* scales = reinterpret_cast<const unsigned char*>(a.scales);
            const float ws = *reinterpret_cast<const float*>(scales + std::size_t{o} * row_args->weight_scale_row);
            return __fmul_rn(__fmul_rn(acc[mt][nt][k], rsv[nt][j]), ws);
        }, row_args);
    } else {
        const float gs = a.gscale * 8.0f;
        big_epilogue<NT>(a, o0, r0, wm, wn, g, q,
                         [&](int mt, int nt, int k, int j) { return __fmul_rn(acc[mt][nt][k], gs * rsv[nt][j]); });
    }
}

template <int NT, int BKB, int STG>
__global__ void __launch_bounds__(256, 1) big_kernel_f8(const BigArgs a) {
    extern __shared__ __align__(16) std::uint16_t smem[];
    run_big_f8<NT, BKB, STG, false>(a, smem, nullptr);
}

template <int NT, int BKB, int STG>
__global__ void __launch_bounds__(256, 1) big_kernel_f8_rows(const BigArgs a, const RowE4m3Args rows) {
    if (*rows.activation_failure != 0U || *rows.weight_failure != 0U) return;
    extern __shared__ __align__(16) std::uint16_t smem[];
    run_big_f8<NT, BKB, STG, true>(a, smem, &rows);
}

// one block per row: scale = amax / 448, e4m3 bytes in the nvfp4_expand_e4m3 permutation (position 32t + 4j + 2p + e of a 128 block =
// input 16j + 8p + 2t + e); rows >= `rows` (padding) are zero with scale 1. thread = 4 consecutive output bytes.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ std::uint32_t e4m3_pair(float x, float y) {
    std::uint32_t bits;
    asm("{\n .reg .b16 h;\n cvt.rn.satfinite.e4m3x2.f32 h, %2, %1;\n cvt.u32.u16 %0, h;\n}"
        : "=r"(bits) : "f"(x), "f"(y));
    return bits;
}
#endif

__global__ void __launch_bounds__(256) quant_e4m3_kernel(const float* x, unsigned char* plane, float* rscale, std::uint32_t rows, std::uint32_t in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const std::uint32_t r = blockIdx.x;
    unsigned char* dst = plane + static_cast<std::size_t>(r) * in;
    const std::uint32_t nw = in >> 2;
    if (r >= rows) {
        for (std::uint32_t i = threadIdx.x; i < nw; i += 256) reinterpret_cast<std::uint32_t*>(dst)[i] = 0u;
        if (threadIdx.x == 0) rscale[r] = 1.0f;
        return;
    }
    const float* xr = x + static_cast<std::size_t>(r) * in;
    float mx = 0.f;
    for (std::uint32_t i = threadIdx.x; i < nw; i += 256) {
        const float4 v = *reinterpret_cast<const float4*>(xr + 4 * i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    const float sc = mx > 0.f ? mx * (1.0f / 448.0f) : 1.0f, inv = 1.0f / sc;
    if (threadIdx.x == 0) rscale[r] = sc;
    for (std::uint32_t m = threadIdx.x; m < nw; m += 256) {
        const std::uint32_t pos = 4 * m, blk = pos >> 7, rem = pos & 127, t = rem >> 5, j = (rem & 31) >> 2;
        const float* src = xr + blk * 128 + 16 * j + 2 * t;
        const float2 lo = *reinterpret_cast<const float2*>(src), hi = *reinterpret_cast<const float2*>(src + 8);
        const std::uint32_t w0 = e4m3_pair(lo.x * inv, lo.y * inv);
        const std::uint32_t w1 = e4m3_pair(hi.x * inv, hi.y * inv);
        reinterpret_cast<std::uint32_t*>(dst)[m] = (w0 & 0xFFFFu) | (w1 << 16);
    }
#else
    // E4M3 conversion requires sm_89+; host FAST8 admission rejects this image.
    (void)x; (void)plane; (void)rscale; (void)rows; (void)in;
    __trap();
#endif
}

template <int NT, int BKB, int STG>
cudaError_t enqueue_bound_fp8(const BigArgs& a, std::uint32_t out, std::uint32_t rows, cudaStream_t s) {
    using C = Cfg8<NT, BKB, STG>;
    if (!epilogue_alias_ok(a, out, rows, true)) return cudaErrorInvalidValue;
    if (auto e = reserve_smem(big_kernel_f8<NT, BKB, STG>, C::SMEM); e != cudaSuccess) return e;
    BigArgs b = a;
    b.tiles_x = (out + C::Outputs - 1) / C::Outputs;
    b.tiles_y = (rows + C::BN - 1) / C::BN;
    b.group = std::min<std::uint32_t>(b.tiles_x, g_group);
    big_kernel_f8<NT, BKB, STG><<<b.tiles_x * b.tiles_y, C::Threads, C::SMEM, s>>>(b);
    return cudaGetLastError();
}

template <class T>
__global__ void __launch_bounds__(256) pack_row_e4m3(const T* src, std::size_t src_stride,
                                                   std::uint32_t k, std::uint32_t padded_k,
                                                   DenseE4m3Image dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const std::size_t row = blockIdx.x;
    const T* input = src + row * src_stride;
    const auto read = [&](unsigned col) {
        if constexpr (sizeof(T) == sizeof(float)) return input[col];
        else return __uint_as_float(static_cast<std::uint32_t>(input[col]) << 16U);
    };
    float mx = 0.0F;
    bool bad = false;
    for (unsigned col = threadIdx.x; col < k; col += 256U) {
        const float value = read(col);
        bad |= !isfinite(value);
        mx = fmaxf(mx, fabsf(value));
    }
    if (__syncthreads_or(bad)) {
        if (threadIdx.x == 0U) {
            atomicExch(dst.failure, 1U);
            if (dst.sticky_failure) atomicOr(dst.sticky_failure, 1U);
        }
        return;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, offset));
    __shared__ float maxima[8];
    if ((threadIdx.x & 31U) == 0U) maxima[threadIdx.x >> 5U] = mx;
    __syncthreads();
    mx = maxima[0];
#pragma unroll
    for (unsigned i = 1U; i < 8U; ++i) mx = fmaxf(mx, maxima[i]);
    const float scale = mx == 0.0F ? 1.0F : fmaxf(__fdiv_rn(mx, pf::kE4m3Maximum), pf::kE4m3MinimumScale);
    if (threadIdx.x == 0U) {
        auto* scales = static_cast<unsigned char*>(dst.scales);
        *reinterpret_cast<float*>(scales + row * dst.scale_row_stride_bytes) = scale;
    }
    auto* codes = static_cast<unsigned char*>(dst.codes) + row * dst.row_stride_bytes;
    const auto normalized = [&](unsigned pos) {
        const unsigned col = pf::row_e4m3_logical_column(pos);
        return col < k ? __fdiv_rn(read(col), scale) : 0.0F;
    };
    for (unsigned pos = 4U * threadIdx.x; pos < padded_k; pos += 1024U) {
        const auto lo = e4m3_pair(normalized(pos), normalized(pos + 1U));
        const auto hi = e4m3_pair(normalized(pos + 2U), normalized(pos + 3U));
        reinterpret_cast<std::uint32_t*>(codes)[pos / 4U] = lo | (hi << 16U);
    }
#else
    (void)src; (void)src_stride; (void)k; (void)padded_k; (void)dst;
    __trap();
#endif
}

__global__ void __launch_bounds__(256) repack_row_e4m3(lowprec::OperandView src, unsigned k, unsigned padded_k,
                                                     DenseE4m3Image dst) {
    const std::size_t row = blockIdx.x;
    const auto* src_scales = static_cast<const unsigned char*>(src.scales);
    const float scale = *reinterpret_cast<const float*>(src_scales + row * src.scale_row_stride_bytes);
    if (!isfinite(scale) || !(scale > 0.0F)) {
        if (threadIdx.x == 0U) atomicExch(dst.failure, 1U);
        return;
    }
    const auto* input = static_cast<const unsigned char*>(src.data) + row * src.row_stride_bytes;
    auto* output = static_cast<unsigned char*>(dst.codes) + row * dst.row_stride_bytes;
    bool bad = false;
    for (unsigned pos = threadIdx.x; pos < padded_k; pos += 256U) {
        const unsigned col = pf::row_e4m3_logical_column(pos);
        const unsigned char code = col < k ? input[col] : std::uint8_t{0};
        bad |= (code & 0x7fU) == 0x7fU;
        output[pos] = code;
    }
    if (__syncthreads_or(bad)) {
        if (threadIdx.x == 0U) atomicExch(dst.failure, 1U);
        return;
    }
    if (threadIdx.x == 0U) {
        auto* scales = static_cast<unsigned char*>(dst.scales);
        *reinterpret_cast<float*>(scales + row * dst.scale_row_stride_bytes) = scale;
    }
}
