#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "h3/vae/fast_decoder.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "core/hip_weight_uploader.hpp"
#include "core/weight_upload_batch.hpp"
#include "strix/env_flags.hpp"
#include "vision/patch_output.hpp"
#include "h3/vae/latent_stats.hpp"
#include "h3/vae/vae_kernels.hpp"

namespace strix::h3::vae::fast {

namespace {
void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("h3 vae fast decoder: ") + what + ": " + hipGetErrorString(e));
}
}  // namespace

void rope_from_ids(const std::vector<float>& ids, int rows, std::vector<float>& c, std::vector<float>& s) {
    float inv[8];
    for (unsigned f = 0; f < 8; ++f) inv[f] = rh(1.0F / std::pow(100.0F, float(f) * 0.125F));
    const float two_pi = float(2.0 * 3.14159265358979323846);
    c.assign(std::size_t(rows) * kRotPairs, 1.0F);
    s.assign(std::size_t(rows) * kRotPairs, 0.0F);
    for (int r = 0; r < rows; ++r)
        for (unsigned a = 0; a < 3; ++a)
            for (unsigned f = 0; f < 8; ++f) {
                const float ang = (two_pi * ids[std::size_t(r) * 3 + a]) * inv[f];
                c[std::size_t(r) * kRotPairs + a * 8 + f] = rh(std::cos(ang));
                s[std::size_t(r) * kRotPairs + a * 8 + f] = rh(std::sin(ang));
            }
}

namespace {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ _Float16 r16(float x) { return static_cast<_Float16>(x); }
__device__ __forceinline__ h16 ld16(const _Float16* p) {
    const u32x4 lo = *reinterpret_cast<const u32x4*>(p), hi = *reinterpret_cast<const u32x4*>(p + 8);
    return __builtin_bit_cast(h16, u32x8{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
}
__device__ __forceinline__ void st16(_Float16* p, h16 v) {
    const u32x8 u = __builtin_bit_cast(u32x8, v);
    *reinterpret_cast<u32x4*>(p) = u32x4{u[0], u[1], u[2], u[3]};
    *reinterpret_cast<u32x4*>(p + 8) = u32x4{u[4], u[5], u[6], u[7]};
}
__device__ __forceinline__ _Float16 nan_to_num16(_Float16 v) {
    const unsigned short b = __builtin_bit_cast(unsigned short, v);
    if ((b & 0x7c00U) != 0x7c00U) return v;
    if (b & 0x03ffU) return r16(0.0F);
    return __builtin_bit_cast(_Float16, static_cast<unsigned short>((b & 0x8000U) | 0x7bffU));
}

// Gathered non-causal attention, head dim 64: the D64 kernel of the 36-layer decoder (S^T = K Q^T, online softmax in
// FP32, P in FP16, ascending key order of the problem's key list) with query and key rows taken from index lists.
// Block job = (problem, 128-query slice); grid.y = head. Q/K/V [32][Rp][64]; O [R][2048].
struct Job { unsigned problem, q0; };
constexpr unsigned kAQ = 128U, kAK = 64U, kAPitch = 72U;
__global__ __launch_bounds__(256) void gather_attention_kernel(const _Float16* __restrict__ Q, const _Float16* __restrict__ Kh,
    const _Float16* __restrict__ V, _Float16* __restrict__ O, unsigned Rp, const Problem* __restrict__ probs,
    const Job* __restrict__ jobs, const unsigned* __restrict__ qidx, const unsigned* __restrict__ kidx) {
    __shared__ __align__(16) _Float16 ks[kAK * kAPitch];
    __shared__ __align__(16) _Float16 vt[64U * kAPitch];
    const unsigned t = threadIdx.x, lane = t % 32U, wave = t / 32U, hd = blockIdx.y;
    const Job job = jobs[blockIdx.x];
    const Problem pr = probs[job.problem];
    const unsigned q0 = job.q0 + wave * 16U;
    const _Float16* qh = Q + std::size_t(hd) * Rp * 64U;
    const _Float16* kh = Kh + std::size_t(hd) * Rp * 64U;
    const _Float16* vh = V + std::size_t(hd) * Rp * 64U;
    const unsigned myq = qidx[pr.qoff + min(q0 + lane % 16U, pr.nq - 1U)];
    h16 qf[4];
#pragma unroll
    for (unsigned dt = 0; dt < 4U; ++dt) qf[dt] = ld16(qh + std::size_t(myq) * 64U + 16U * dt);
    f8 o[4];
#pragma unroll
    for (unsigned dt = 0; dt < 4U; ++dt) o[dt] = f8{};
    float mrow = -INFINITY, lrow = 0.0F;
    const float sl2 = 0.125F * 1.4426950408889634F;
    const bool upper = lane >= 16U;
    for (unsigned k0 = 0; k0 < pr.nk; k0 += kAK) {
        __syncthreads();
        {
            const unsigned kr = t / 4U, kc = 16U * (t % 4U);
            h16 kv = {}, vv = {};
            if (k0 + kr < pr.nk) {
                const std::size_t g = std::size_t(kidx[pr.koff + k0 + kr]) * 64U + kc;
                kv = ld16(kh + g);
                vv = ld16(vh + g);
            }
            st16(ks + kr * kAPitch + kc, kv);
#pragma unroll
            for (unsigned d = 0; d < 16U; ++d) vt[(kc + d) * kAPitch + kr] = vv[d];
        }
        __syncthreads();
        f8 s[4];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            s[j] = f8{};
#pragma unroll
            for (unsigned dt = 0; dt < 4U; ++dt)
                s[j] = STRIX_HIP_WMMA_F16(ld16(ks + (16U * j + lane % 16U) * kAPitch + 16U * dt), qf[dt], s[j]);
        }
        float mx = mrow;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned key = k0 + 16U * j + 2U * e + (upper ? 1U : 0U);
                s[j][e] = key < pr.nk ? s[j][e] * sl2 : -INFINITY;
                mx = fmaxf(mx, s[j][e]);
            }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float alpha = exp2f(mrow - mx);
        float ps = 0.0F;
        h16 pf[4];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const float p = exp2f(s[j][e] - mx);
                s[j][e] = p;
                ps += p;
            }
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const float other = __shfl_xor(s[j][e], 16, 32);
                pf[j][2U * e] = r16(upper ? other : s[j][e]);
                pf[j][2U * e + 1U] = r16(upper ? s[j][e] : other);
            }
        }
        ps += __shfl_xor(ps, 16, 32);
        lrow = lrow * alpha + ps;
        mrow = mx;
#pragma unroll
        for (unsigned dt = 0; dt < 4U; ++dt) {
            o[dt] *= alpha;
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j)
                o[dt] = STRIX_HIP_WMMA_F16(ld16(vt + (16U * dt + lane % 16U) * kAPitch + 16U * j), pf[j], o[dt]);
        }
    }
    const unsigned qi = q0 + lane % 16U;
    if (qi >= pr.nq) return;
    const unsigned row = qidx[pr.qoff + qi];
    const float inv = 1.0F / lrow;
#pragma unroll
    for (unsigned dt = 0; dt < 4U; ++dt)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned d = 16U * dt + 2U * e + (upper ? 1U : 0U);
            O[std::size_t(row) * 2048U + hd * 64U + d] = nan_to_num16(r16(o[dt][e] * inv));
        }
}

// x_embedder on a contiguous row view (one rounding): x[row] = fp16(z W^T + b), z channel-major [24][P]
__global__ __launch_bounds__(256) void embed1_kernel(const _Float16* __restrict__ zin, const _Float16* __restrict__ w,
                                                     const _Float16* __restrict__ b, const unsigned* __restrict__ rows,
                                                     _Float16* __restrict__ x, unsigned P) {
    const std::size_t i = std::size_t(blockIdx.x) * 256U + threadIdx.x;
    if (i >= std::size_t(P) * 2048U) return;
    const unsigned p = unsigned(i / 2048U), n = unsigned(i % 2048U);
    float acc[8] = {};
#pragma unroll
    for (unsigned c = 0; c < 24U; ++c) acc[c % 8U] += static_cast<float>(zin[std::size_t(c) * P + p]) * static_cast<float>(w[n * 24U + c]);
    const float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    x[std::size_t(rows[p]) * 2048U + n] = r16(s + static_cast<float>(b[n]));
}

struct DevLinear { _Float16 *w = nullptr, *b = nullptr; };
// per-call device scratch, released on return or exception
struct Scratch {
    std::vector<void*> p;
    Scratch() { p.reserve(16); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() { for (void* q : p) (void)hipFree(q); }
    template <class Tp> Tp* get(std::size_t n) {
        void* q = nullptr;
        ck(hipMalloc(&q, std::max<std::size_t>(n * sizeof(Tp), 16)), "hipMalloc");
        p.push_back(q);
        return static_cast<Tp*>(q);
    }
};
}  // namespace

struct GpuDecoder::Dev {
    struct Layer { _Float16 *norm1, *norm2, *scale1, *scale2; DevLinear qkv, out, w1, w2; };
    std::vector<Layer> layers;
    DevLinear x_embed, proj;
    _Float16 *ln_w = nullptr, *ln_b = nullptr;
    hipStream_t st = nullptr;
    std::vector<void*> owned;
    ~Dev() {
        if (st) (void)hipStreamSynchronize(st);
        for (void* p : owned) (void)hipFree(p);
        if (st) (void)hipStreamDestroy(st);
    }
    void* alloc_bytes(std::size_t n) {
        void* p = nullptr;
        ck(hipMalloc(&p, std::max<std::size_t>(n, 16)), "hipMalloc");
        owned.push_back(p);
        return p;
    }
    _Float16* upload(const H16& v) {
        auto* p = static_cast<_Float16*>(alloc_bytes(v.size() * 2));
        // on the decoder's own stream, not the legacy default stream: a decoder loaded while another stream computes
        // (the clip DiT sampling) neither waits for nor stalls that stream
        ck(hipMemcpyAsync(p, v.data(), v.size() * 2, hipMemcpyHostToDevice, st), "upload");
        ck(hipStreamSynchronize(st), "upload");
        return p;
    }
    DevLinear upload(const LinearH& l) { return {upload(l.w), upload(l.b)}; }
};

GpuDecoder::GpuDecoder(const std::string& weights) {
    SafeTensors st(weights);
    device_finalize_ = strix::envcfg::flag("STRIX_H3_VAE_DEVICE_FINALIZE", false);
    reuse_ = strix::envcfg::flag("STRIX_H3_VAE_ALIAS", false);
    head_ = load_head(st, "");
    if (head_.post_quant.in != kLatentC || head_.post_quant.out != kLatentC ||
        head_.x_embed.in != kLatentC || head_.x_embed.out != kDim ||
        head_.proj.in != kDim || head_.proj.out != kProj || head_.registers.size() != kRegisters * kDim ||
        head_.norm_out_w.size() != kDim || head_.norm_out_b.size() != kDim)
        throw std::invalid_argument("h3 vae fast decoder: unsupported head geometry");
    head_.latents_mean.resize(24);
    head_.latents_std.resize(24);
    for (int c = 0; c < 24; ++c) { head_.latents_mean[std::size_t(c)] = f2h(kLatentsMean[c]); head_.latents_std[std::size_t(c)] = f2h(kLatentsStd[c]); }
    auto dev = std::make_unique<Dev>();
    Dev& d = *dev;
    d.layers.reserve(24);
    d.owned.reserve(24 * 12 + 6);
    ck(hipStreamCreate(&d.st), "stream");
    // On exceptions, drain the queue before destroying its destinations.
    std::unique_ptr<core::HipWeightUploader> uploader;
    std::unique_ptr<core::WeightLoadQueue> queue;
    if (strix::envcfg::flag("STRIX_H3_VAE_UPLOAD_BATCH", true)) {
        uploader = std::make_unique<core::HipWeightUploader>();
        queue = std::make_unique<core::WeightLoadQueue>(*uploader, core::WeightLoadOptions{});
    }
    core::WeightLoadQueue::Ticket pending[2]{};
    for (int l = 0; l < 24; ++l) {
        // Bound converted host data as well as the queue's pinned images.
        if (queue && l >= 2) queue->wait(pending[l % 2]);
        LayerH w = load_layer(st, l, "blocks.", true);
        if (w.norm1.size() != kDim || w.norm2.size() != kDim ||
            w.scale1.size() != kDim || w.scale2.size() != kDim ||
            w.qkv.in != kDim || w.qkv.out != kQkv || w.out.in != kDim || w.out.out != kDim ||
            w.w1.in != kDim || w.w1.out != kFf2 || w.w2.in != kFf || w.w2.out != kDim)
            throw std::invalid_argument("h3 vae fast decoder: unsupported block geometry");
        auto& dst = d.layers.emplace_back();
        core::WeightUploadBatch batch;
        const auto add = [&](_Float16*& view, H16& v) {
            if (!queue) {
                view = d.upload(v);
                return;
            }
            const auto count = v.size();
            batch.append(view, count, [data = std::move(v)](std::uint8_t* image) {
                std::memcpy(image, data.data(), data.size() * sizeof(half_bits));
            });
        };
        const auto linear = [&](DevLinear& view, LinearH& src) {
            add(view.w, src.w);
            add(view.b, src.b);
        };
        add(dst.norm1, w.norm1);
        add(dst.norm2, w.norm2);
        add(dst.scale1, w.scale1);
        add(dst.scale2, w.scale2);
        linear(dst.qkv, w.qkv);
        linear(dst.out, w.out);
        linear(dst.w1, w.w1);
        linear(dst.w2, w.w2);
        if (queue) {
            void* allocation = d.alloc_bytes(batch.bytes());
            pending[l % 2] = queue->submit(std::move(batch).bind(allocation));
        }
    }
    if (queue) queue->publish();
    d.x_embed = d.upload(head_.x_embed);
    d.proj = d.upload(head_.proj);
    d.ln_w = d.upload(head_.norm_out_w);
    d.ln_b = d.upload(head_.norm_out_b);
    d_ = dev.release();
}

GpuDecoder::~GpuDecoder() { delete d_; }

std::vector<float> GpuDecoder::decode(const H16& z_norm, int T, int H, int W, double* seconds, const TemporalShard* shard) {
    return decode_impl(z_norm, T, H, W, seconds, shard, nullptr);
}

std::vector<std::uint8_t> GpuDecoder::decode_rgb(const H16& z_norm, int T, int H, int W, double* seconds) {
    std::vector<std::uint8_t> rgb;
    decode_impl(z_norm, T, H, W, seconds, nullptr, &rgb);
    return rgb;
}

std::vector<float> GpuDecoder::decode_impl(const H16& z_norm, int T, int H, int W, double* seconds,
                                           const TemporalShard* shard, std::vector<std::uint8_t>* rgb) {
    if (!admitted_shape(T, H, W)) throw std::invalid_argument("h3 vae fast decoder: unsupported geometry");
    if (z_norm.size() != std::size_t(24) * std::size_t(T) * std::size_t(H) * std::size_t(W))
        throw std::invalid_argument("h3 vae fast decoder: latent length != 24 x T x H x W");
    const auto t0 = std::chrono::steady_clock::now();
    Dev& d = *d_;
    hipStream_t st = d.st;
    if (shard && (!shard->transfer || shard->plan.count != T || shard->plan.h != H || shard->plan.w != W))
        throw std::invalid_argument("h3 vae fast decoder: inconsistent temporal shard");
    const Geometry g = shard ? local_geometry(shard->plan) : build_geometry(T, H, W);
    const unsigned R = unsigned(g.rows()), HW = unsigned(H * W);
    // Rank 1 appends two frames and five suffix rows as odd-layer
    // attention input. Post-attention work always visits only owned rows.
    const unsigned expanded = unsigned(g.shift[1].ids.size() / 3U);
    const unsigned Rp = (expanded + 63U) / 64U * 64U;
    // denormalize (FP16, two roundings) and post_quant_conv on the host, channel-major per block
    H16 zd(z_norm.size());
    for (int c = 0; c < 24; ++c) {
        const float sd = h2f(head_.latents_std[std::size_t(c)]), mu = h2f(head_.latents_mean[std::size_t(c)]);
        for (std::size_t q = 0; q < std::size_t(T) * HW; ++q) {
            const std::size_t i = std::size_t(c) * unsigned(T) * HW + q;
            zd[i] = f2h(rh(h2f(z_norm[i]) * sd) + mu);
        }
    }
    const H16 zin = post_quant(head_, zd, int(unsigned(T) * HW));  // [24][T * HW], tokens in (t, y, x) order
    std::vector<unsigned> trow(g.token_row.begin(), g.token_row.end());
    // per-call device scratch (released on return or exception)
    Scratch sc;
    // One node: the plane arena (optionally aliased). A temporal shard keeps
    // separate buffers: its odd layers read `expanded` rows and its boundary
    // transfer uses qkv as idle scratch next to o.
    _Float16 *x, *a, *qkv, *o, *gb, *q, *k, *v;
    if (!shard) {
        const auto layout = ScratchLayout::make(reuse_);
        const auto pitch = ScratchLayout::pitch(R);
        auto* arena = sc.get<_Float16>(pitch * layout.planes);
        const auto at = [&](unsigned plane) { return arena + plane * pitch; };
        x = at(layout.x); a = at(layout.a); qkv = at(layout.qkv); o = at(layout.o);
        gb = at(layout.gb); q = at(layout.q); k = at(layout.k); v = at(layout.v);
    } else {
        x = sc.get<_Float16>(std::size_t(expanded) * kDim); a = sc.get<_Float16>(std::size_t(expanded) * kDim);
        qkv = sc.get<_Float16>(std::size_t(expanded) * kQkv); o = sc.get<_Float16>(std::size_t(expanded) * kDim);
        gb = sc.get<_Float16>(std::size_t(R) * kFf);
        q = sc.get<_Float16>(std::size_t(32) * Rp * 64); k = sc.get<_Float16>(std::size_t(32) * Rp * 64); v = sc.get<_Float16>(std::size_t(32) * Rp * 64);
    }
    _Float16* dz = sc.get<_Float16>(zin.size());
    unsigned* drow = sc.get<unsigned>(trow.size());
    ck(hipMemcpyAsync(dz, zin.data(), zin.size() * 2, hipMemcpyHostToDevice, st), "z");
    ck(hipMemcpyAsync(drow, trow.data(), trow.size() * 4, hipMemcpyHostToDevice, st), "rows");
    // global rows: 4 registers + a zero row per block
    H16 glob(std::size_t(kSuffix) * kDim, 0);
    std::memcpy(glob.data(), head_.registers.data(), std::size_t(kRegisters) * kDim * 2);
    for (int b = 0; b < g.nb; ++b)
        ck(hipMemcpyAsync(x + std::size_t(g.block_row0[std::size_t(b) + 1] - kSuffix) * kDim, glob.data(), glob.size() * 2, hipMemcpyHostToDevice, st), "glob");
    STRIX_HIP_LAUNCH(Rdna3Layout, embed1_kernel<<<unsigned((std::size_t(T) * HW * 2048U + 255U) / 256U), 256, 0, st>>>(dz, d.x_embed.w, d.x_embed.b, drow, x, unsigned(T) * HW));
    ck(hipGetLastError(), "embed");
    // per-shift device tables: rope (FP16 c, s) and the attention problems / jobs / index lists
    struct ShiftDev { _Float16 *rc, *rs; Problem* probs; Job* jobs; unsigned *qidx, *kidx; unsigned njobs; } sd[2];
    for (int si = 0; si < 2; ++si) {
        const auto& sh = g.shift[si];
        std::vector<float> c, s;
        rope_from_ids(sh.ids, int(sh.ids.size() / 3U), c, s);
        H16 c16(c.size()), s16(s.size());
        for (std::size_t i = 0; i < c.size(); ++i) { c16[i] = f2h(c[i]); s16[i] = f2h(s[i]); }
        std::vector<Job> jobs;
        for (unsigned p = 0; p < sh.problems.size(); ++p)
            for (unsigned q0 = 0; q0 < sh.problems[p].nq; q0 += kAQ) jobs.push_back({p, q0});
        sd[si].rc = sc.get<_Float16>(c16.size()); sd[si].rs = sc.get<_Float16>(s16.size());
        sd[si].probs = sc.get<Problem>(sh.problems.size()); sd[si].jobs = sc.get<Job>(jobs.size());
        sd[si].qidx = sc.get<unsigned>(sh.qidx.size()); sd[si].kidx = sc.get<unsigned>(sh.kidx.size());
        sd[si].njobs = unsigned(jobs.size());
        ck(hipMemcpyAsync(sd[si].rc, c16.data(), c16.size() * 2, hipMemcpyHostToDevice, st), "rope");
        ck(hipMemcpyAsync(sd[si].rs, s16.data(), s16.size() * 2, hipMemcpyHostToDevice, st), "rope");
        ck(hipMemcpyAsync(sd[si].probs, sh.problems.data(), sh.problems.size() * sizeof(Problem), hipMemcpyHostToDevice, st), "problems");
        ck(hipMemcpyAsync(sd[si].jobs, jobs.data(), jobs.size() * sizeof(Job), hipMemcpyHostToDevice, st), "jobs");
        ck(hipMemcpyAsync(sd[si].qidx, sh.qidx.data(), sh.qidx.size() * 4, hipMemcpyHostToDevice, st), "qidx");
        ck(hipMemcpyAsync(sd[si].kidx, sh.kidx.data(), sh.kidx.size() * 4, hipMemcpyHostToDevice, st), "kidx");
        ck(hipStreamSynchronize(st), "sync");  // host vectors go out of scope
    }
    for (int li = 0; li < 24; ++li) {
        const auto& w = d.layers[std::size_t(li)];
        const ShiftDev& s = sd[li % 2];
        const bool boundary = shard && li % 2;
        const unsigned inputs = boundary ? expanded : R;
        if (boundary)
            shard->transfer(unsigned(li), Boundary::state, x + std::size_t{shard->plan.boundary} * kDim, qkv,
                            shard->plan.state_bytes(), st);
        gpu::rms_norm(x, w.norm1, a, inputs, st);
        gpu::gemm(a, kDim, w.qkv.w, w.qkv.b, qkv, kQkv, inputs, kQkv, kDim, st);
        gpu::rms_rope(qkv, s.rc, s.rs, q, k, v, inputs, Rp, st);
        STRIX_HIP_LAUNCH(Rdna3Layout, gather_attention_kernel<<<dim3(s.njobs, 32U), 256, 0, st>>>(q, k, v, o, Rp, s.probs, s.jobs, s.qidx, s.kidx));
        ck(hipGetLastError(), "gather attention");
        if (boundary)
            shard->transfer(unsigned(li), Boundary::attention, o + std::size_t{shard->plan.boundary} * kDim, qkv,
                            shard->plan.attention_bytes(), st);
        gpu::gemm_residual(o, kDim, w.out.w, w.out.b, w.scale1, x, kDim, R, kDim, kDim, st);
        gpu::rms_norm(x, w.norm2, a, R, st);
        gpu::gemm_swiglu(a, kDim, w.w1.w, w.w1.b, gb, kFf, R, kFf2, kDim, st);
        gpu::gemm_residual(gb, kFf, w.w2.w, w.w2.b, w.scale2, x, kDim, R, kDim, kFf, st);
    }
    gpu::layer_norm(x, d.ln_w, d.ln_b, a, R, st);
    _Float16* pr = qkv;  // reuse: R x 3072 <= R x 6144
    gpu::gemm(a, kDim, d.proj.w, d.proj.b, pr, kProj, R, kProj, kDim, st);
    const int F = frames(T);
    const ::strix::vision::PatchOutput<16, 4, 5, 3> shape{
        unsigned(H), unsigned(W), kSuffix, unsigned(F),
        {rh(0.229F), rh(0.224F), rh(0.225F)}, {rh(0.485F), rh(0.456F), rh(0.406F)}};
    std::vector<float> out;
    if (device_finalize_ || (!shard && rgb)) {
        // Unsharded: the entire Q,K,V region is dead and holds planar FP32 or RGB24.
        // Sharded: Q,K,V are separate allocations so Q alone cannot hold planar FP32
        // for T >= 2; allocate a temporary device output buffer when opted in.
        const auto finish = [&]<class Pixel>(std::vector<Pixel>& result) {
            const auto n = 3 * shape.plane() * shape.frames;
            auto* dst = (!shard || sizeof(Pixel) == 1) ? reinterpret_cast<Pixel*>(q) : sc.get<Pixel>(n);
            STRIX_HIP_LAUNCH(Rdna3Layout, ::strix::vision::patch_output_kernel<<<
                dim3(unsigned((shape.plane() + 1023) / 1024), shape.frames), 256, 0, st>>>(pr, shape, dst));
            ck(hipGetLastError(), "finalize");
            result.resize(n);
            ck(hipMemcpyAsync(result.data(), dst, n * sizeof(Pixel), hipMemcpyDeviceToHost, st), "pixels");
            ck(hipStreamSynchronize(st), "pixels");
        };
        if (rgb) finish(*rgb);
        else finish(out);
        if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }
    H16 rows(std::size_t(R) * kProj);
    ck(hipMemcpyAsync(rows.data(), pr, rows.size() * 2, hipMemcpyDeviceToHost, st), "proj");
    ck(hipStreamSynchronize(st), "sync");
    out = finish_frames(g, rows);
    if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace strix::h3::vae::fast
