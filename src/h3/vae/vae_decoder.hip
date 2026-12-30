#include "strix/env_flags.hpp"
#include "h3/vae/vae_decoder.hpp"
#include "h3/vae/image.hpp"
#include "h3/vae/latent_stats.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <map>
#include <thread>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include "h3/vae/vae_kernels.hpp"
#include "h3/vae/vae_threads.hpp"

namespace strix::h3::vae {

namespace {
constexpr unsigned kMaxPipelineSlots = 16U;
void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("h3 vae decoder: ") + what + ": " + hipGetErrorString(e));
}
struct DevLinear { _Float16 *w = nullptr, *b = nullptr; int in = 0, out = 0; };

// One image decoder owns its 98 matrices and both reusable tile buffers.
// The host still applies the bias and every non-linear operator, in order.
struct ImageProducts {
    hipStream_t stream = nullptr;
    float *storage = nullptr, *x = nullptr, *y = nullptr;
    std::size_t used = 0;
    ImageDecoderPlan plan;
    std::mutex mutex;

    explicit ImageProducts(ImageDecoderPlan p) : plan(p) {}
    ~ImageProducts() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (storage) (void)hipFree(storage);
        if (stream) (void)hipStreamDestroy(stream);
    }
    void allocate() {
        ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "image FP32 stream");
        const auto size = plan.matrix_elements() + plan.input_elements() + plan.output_elements();
        ck(hipMalloc(&storage, sizeof(float) * size), "image FP32 weights and tiles");
        x = storage + plan.matrix_elements();
        y = x + plan.input_elements();
    }
    const float* upload(const std::vector<float>& w) {
        if (w.size() > plan.matrix_elements() - used) throw std::invalid_argument("image FP32 matrix capacity");
        auto* dst = storage + used;
        ck(hipMemcpyAsync(dst, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice, stream), "image FP32 weight");
        ck(hipStreamSynchronize(stream), "image FP32 weight");
        used += w.size();
        return dst;
    }
    void apply(const float* weight, unsigned in, unsigned out, const float* src, float* dst, unsigned rows) {
        if (!rows || rows > plan.rows || std::size_t(rows) * in > plan.input_elements() ||
            std::size_t(rows) * out > plan.output_elements()) throw std::invalid_argument("image FP32 tile capacity");
        const std::lock_guard lock(mutex);
        ck(hipMemcpyAsync(x, src, std::size_t(rows) * in * sizeof(float), hipMemcpyHostToDevice, stream), "image FP32 input");
        core::fma_rows::launch_interleaved8(x, weight, y, in, out, rows, stream);
        ck(hipGetLastError(), "image FP32 product");
        ck(hipMemcpyAsync(dst, y, std::size_t(rows) * out * sizeof(float), hipMemcpyDeviceToHost, stream), "image FP32 output");
        ck(hipStreamSynchronize(stream), "image FP32 product");
    }
};
}  // namespace

void prepare_gpu_image(ImageVae& vae) {
    auto owner = std::make_shared<ImageProducts>(vae.plan());
    owner->allocate();
    vae.prepare_decoder([owner](LinearT<float>& l) {
        const auto* w = owner->upload(l.w);
        l.product = [owner, w, in = unsigned(l.in), out = unsigned(l.out)](const float* x, float* y, unsigned rows) {
            owner->apply(w, in, out, x, y, rows);
        };
        std::vector<float>().swap(l.w);
    });
}

// Owns every device allocation, the stream and the events; the destructor releases all of them, so a failed
// construction (exception after some allocations) and a destroyed decoder leave nothing behind.
struct GpuDecoder::Dev {
    struct Layer { _Float16 *norm1, *norm2, *scale1, *scale2; DevLinear qkv, out, w1, w2; };
    std::vector<Layer> layers;
    DevLinear x_embed, proj;
    _Float16 *registers = nullptr, *ln_w = nullptr, *ln_b = nullptr;
    // activations, sized for the largest call (7 x 16 x 16 latents)
    static constexpr unsigned kMaxP = 7U * 16U * 16U, kMaxL = kMaxP + kSuffix, kMaxLp = (kMaxL + 63U) / 64U * 64U;
    static constexpr unsigned kImageMaxP = 16U * 16U;
    static constexpr unsigned kImageMaxL = kImageMaxP + kSuffix;
    static constexpr unsigned kImageMaxLp = (kImageMaxL + 63U) / 64U * 64U;
    static constexpr std::size_t kMaxTrueBatchBytes = 512ULL * 1024ULL * 1024ULL;
    static constexpr std::size_t kImageInputCap = std::size_t(kLatentC) * kImageMaxP;
    static constexpr std::size_t kImageRowsCap = std::size_t(kImageMaxP) * 768U;
    static_assert(kMaxPipelineSlots * kImageRowsCap <= std::size_t(kMaxP) * kProj,
                  "image pipeline slots must fit inside existing proj_out buffer");
    _Float16 *x = nullptr, *a = nullptr, *qkv = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *hb = nullptr,
             *g = nullptr, *proj_out = nullptr, *zin = nullptr, *rc = nullptr, *rs = nullptr;
    // Optional true N=B image batch arena (allocated only when STRIX_H3_VAE_TRUE_BATCH=1).
    // Shares rc/rs (homogeneous tile shape) and reuses proj_out for outputs.
    _Float16 *bx = nullptr, *ba = nullptr, *bqkv = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr,
             *bo = nullptr, *bhb = nullptr, *bg = nullptr, *bzin = nullptr;
    unsigned true_batch_cap = 0;
    hipEvent_t batch_ready = nullptr, batch_dl_done = nullptr;
    bool batch_dl_done_recorded = false;
    std::map<std::tuple<int, int, int>, std::pair<H16, H16>> rope_cache;
    std::tuple<int, int, int> rope_uploaded{0, 0, 0};  // skip H2D re-upload across identical-shape tiles
    hipStream_t st = nullptr;
    hipEvent_t ev[4] = {};
    hipStream_t download = nullptr;
    struct Slot {
        hipEvent_t ready = nullptr, done = nullptr;
        _Float16* output = nullptr;
        std::uint16_t* pinned = nullptr;  // input followed by projection rows
        std::size_t pinned_cap = 0;
        int ny = 0, nx = 0;
        bool busy = false;
        bool launched = false;

        void allocate_staging(std::size_t elements) {
            if (pinned && pinned_cap >= elements) return;
            if (pinned) (void)hipHostFree(pinned);
            pinned = nullptr;
            pinned_cap = 0;
            void* p = nullptr;
            ck(hipHostMalloc(&p, elements * sizeof(std::uint16_t), hipHostMallocDefault), "VAE staging");
            pinned = static_cast<std::uint16_t*>(p);
            pinned_cap = elements;
        }
    } slots[kMaxPipelineSlots];
    unsigned active_slots = 0;
    static constexpr std::size_t input_cap = std::size_t(kLatentC) * kMaxP;
    bool any_slot_busy() const noexcept {
        for (const auto& s : slots) if (s.busy) return true;
        return false;
    }
    bool failed = false;
    std::vector<void*> owned;

    ~Dev() {
        (void)hipDeviceSynchronize();
        for (void* p : owned) (void)hipFree(p);
        for (auto& e : ev) if (e) (void)hipEventDestroy(e);
        if (batch_ready) (void)hipEventDestroy(batch_ready);
        if (batch_dl_done) (void)hipEventDestroy(batch_dl_done);
        for (auto& slot : slots) {
            if (slot.ready) (void)hipEventDestroy(slot.ready);
            if (slot.done) (void)hipEventDestroy(slot.done);
            if (slot.pinned) (void)hipHostFree(slot.pinned);
        }
        if (download) (void)hipStreamDestroy(download);
        if (st) (void)hipStreamDestroy(st);
    }
    _Float16* alloc(std::size_t halves) {
        void* p = nullptr;
        ck(hipMalloc(&p, halves * 2), "hipMalloc");
        owned.push_back(p);
        return static_cast<_Float16*>(p);
    }
    _Float16* upload(const H16& v) {
        _Float16* p = alloc(v.size());
        // on the decoder's own stream, not the legacy default stream: a decoder loaded while another stream computes
        // (the image DiT sampling) neither waits for nor stalls that stream
        ck(hipMemcpyAsync(p, v.data(), v.size() * 2, hipMemcpyHostToDevice, st), "upload");
        ck(hipStreamSynchronize(st), "upload");
        return p;
    }
    DevLinear upload(const LinearH& l) { return {upload(l.w), upload(l.b), l.in, l.out}; }
};

GpuDecoder::GpuDecoder(const std::string& weights, int layers, bool fused_swiglu, bool image) : layers_(layers), fused_(fused_swiglu), image_(image) {
    SafeTensors stf(weights);
    head_ = load_head(stf);
    const int kDim = head_.x_embed.out, kQkv = 3 * kDim, kFf = 4 * kDim, kFf2 = 2 * kFf;
    if ((!image_ && kDim != vae::kDim) || (image_ && kDim != 1024 && kDim != vae::kDim))
        throw std::invalid_argument("h3 vae decoder: unsupported width");
    if (image_ && (layers != 24 || head_.proj.out != 768 || head_.proj.in != kDim))
        throw std::invalid_argument("image VAE FAST: expected 24 layers and single-frame projection");
    if (head_.x_embed.in != kLatentC || head_.registers.size() != std::size_t(kRegisters * kDim) ||
        head_.norm_out_w.size() != std::size_t(kDim) || head_.norm_out_b.size() != std::size_t(kDim))
        throw std::invalid_argument("h3 vae decoder: unsupported head geometry");
    if (image_ && head_.latents_mean.empty() && head_.latents_std.empty()) {
        for (int c = 0; c < kLatentC; ++c) {
            head_.latents_mean.push_back(f2h(kLatentsMean[c]));
            head_.latents_std.push_back(f2h(kLatentsStd[c]));
        }
    }
    auto dev = std::make_unique<Dev>();  // released on any exception below
    Dev& d = *dev;
    d.layers.reserve(std::size_t(layers));
    d.owned.reserve(std::size_t(layers) * 12 + 24);
    // The image loader can run alongside sampling. Keep the 36-layer
    // decoder's stream ordering contract for existing callers.
    ck(image_ ? hipStreamCreateWithFlags(&d.st, hipStreamNonBlocking) : hipStreamCreate(&d.st), "stream");
    for (auto& e : d.ev) ck(hipEventCreate(&e), "event");
    for (int l = 0; l < layers; ++l) {
        const LayerH w = load_layer(stf, l, "decoder.transformer_blocks.", fused_);
        if (w.norm1.size() != std::size_t(kDim) || w.norm2.size() != std::size_t(kDim) ||
            w.scale1.size() != std::size_t(kDim) || w.scale2.size() != std::size_t(kDim) ||
            w.qkv.in != kDim || w.qkv.out != kQkv || w.out.in != kDim || w.out.out != kDim ||
            w.w1.in != kDim || w.w1.out != kFf2 || w.w2.in != kFf || w.w2.out != kDim)
            throw std::invalid_argument("h3 vae decoder: unsupported block geometry");
        Dev::Layer dl{d.upload(w.norm1), d.upload(w.norm2), d.upload(w.scale1), d.upload(w.scale2),
                      d.upload(w.qkv), d.upload(w.out), d.upload(w.w1), d.upload(w.w2)};
        d.layers.push_back(dl);
    }
    d.x_embed = d.upload(head_.x_embed);
    d.proj = d.upload(head_.proj);
    d.registers = d.upload(head_.registers);
    d.ln_w = d.upload(head_.norm_out_w);
    d.ln_b = d.upload(head_.norm_out_b);
    const std::size_t L = Dev::kMaxL, Lp = Dev::kMaxLp;
    d.x = d.alloc(L * kDim); d.a = d.alloc(L * kDim); d.qkv = d.alloc(L * kQkv);
    d.q = d.alloc(std::size_t(kDim) * Lp); d.k = d.alloc(std::size_t(kDim) * Lp); d.v = d.alloc(std::size_t(kDim) * Lp);
    d.o = d.alloc(L * kDim);
    if (!fused_) d.hb = d.alloc(L * kFf2);
    d.g = d.alloc(L * kFf);
    d.proj_out = d.alloc(std::size_t(Dev::kMaxP) * kProj); d.zin = d.alloc(std::size_t(kLatentC) * Dev::kMaxP);
    d.rc = d.alloc(L * kRotPairs); d.rs = d.alloc(L * kRotPairs);
    // Q/K/V padding rows [L, Lp) are rewritten with zeros by every call (rms_rope)
    d_ = dev.release();
}

GpuDecoder::~GpuDecoder() { delete d_; }

H16 GpuDecoder::decode_call(const H16& dec_in, int nt, int ny, int nx, CallTiming* timing, H16* h_out, int stop_after,
                            const H16* h_in_override, H16* rows_out) {
    if (d_->failed || d_->any_slot_busy())
        throw std::logic_error("h3 vae decoder: unavailable during pending or failed transfer");
    return run_call(dec_in, nt, ny, nx, timing, h_out, stop_after, h_in_override, rows_out, -1);
}

static bool pipeline_enabled() {
    static const bool enabled = [] {
        const char* raw = strix::envcfg::lookup_unrecorded("STRIX_H3_VAE_PIPELINED");
        return raw && raw[0] == '1' && raw[1] == '\0';
    }();
    return enabled;
}

// Opt-in async ring depth for H3 Image VAE tile decoding (STRIX_H3_VAE_BATCH_TILES=<B>, 1..16).
// Unset defers to STRIX_H3_VAE_PIPELINED=1 (depth 2); explicit 1 disables the async ring.
// Note: keeps the same per-tile kernels and launch order (strictly bitwise identical, zero extra device GTT
// because all 16 image projection slices fit inside proj_out). True N=B fused kernels are a separate follow-up.
static unsigned image_pipeline_depth() {
    static const unsigned depth = [] {
        const char* raw_batch = strix::envcfg::lookup_unrecorded("STRIX_H3_VAE_BATCH_TILES");
        if (raw_batch && raw_batch[0] != '\0') {
            const unsigned batch = strix::envcfg::number<unsigned>(
                "STRIX_H3_VAE_BATCH_TILES", 8U, 1U, kMaxPipelineSlots);
            return batch > 1U ? batch : 0U;
        }
        const char* raw_pipe = strix::envcfg::lookup_unrecorded("STRIX_H3_VAE_PIPELINED");
        if (raw_pipe && raw_pipe[0] != '\0') return pipeline_enabled() ? 2U : 0U;
        return 8U;
    }();
    return depth;
}

unsigned GpuDecoder::depth() const noexcept {
    return d_ && d_->active_slots ? d_->active_slots : 2U;
}

// Opt-in true N=B batched tile execution for H3 Image VAE (STRIX_H3_VAE_TRUE_BATCH=1).
// Default OFF until live GPU benchmark confirms speedup, byte-identical PNG, and GTT headroom.
static bool true_batch_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_H3_VAE_TRUE_BATCH", false);
    return enabled;
}

static std::size_t batch_arena_halves(unsigned batch, unsigned kDim, bool fused) {
    const std::size_t L = 16U * 16U + kSuffix;
    const std::size_t Lp = (L + 63U) / 64U * 64U;
    const std::size_t P = 16U * 16U;
    const std::size_t qkv = std::size_t(3) * kDim, ff = std::size_t(4) * kDim, ff2 = std::size_t(2) * ff;
    std::size_t per_tile = L * (std::size_t(3) * kDim + qkv + ff) + std::size_t(3) * Lp * kDim + std::size_t(kLatentC) * P;
    if (!fused) per_tile += L * ff2;
    return std::size_t(batch) * per_tile;
}

ImageTilePipeline* GpuDecoder::image_pipeline() {
    const unsigned slots_n = image_pipeline_depth();
    if (!image_ || slots_n == 0) return nullptr;
    if (d_->failed) throw std::runtime_error("image VAE: failed transfer stream");
    if (!d_->download)
        ck(hipStreamCreateWithFlags(&d_->download, hipStreamNonBlocking), "image download stream");
    // Up to 16 disjoint single-frame image projections (16*16*768 halves each = 384 KiB) fit in
    // the existing video-sized proj_out buffer (1792*3072 halves = 10.5 MiB) with zero extra GTT.
    // Pinned host staging is ~396 KiB per slot (~3.1 MiB for B=8, ~6.2 MiB for B=16).
    for (unsigned i = 0; i < slots_n; ++i) {
        auto& slot = d_->slots[i];
        slot.output = d_->proj_out + i * Dev::kImageRowsCap;
        if (!slot.ready) ck(hipEventCreateWithFlags(&slot.ready, hipEventDisableTiming), "projection ready");
        if (!slot.done) ck(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming), "download done");
        slot.allocate_staging(Dev::kImageInputCap + Dev::kImageRowsCap);
    }
    if (true_batch_enabled() && slots_n > 1U && d_->true_batch_cap == 0U) {
        const unsigned kDim = unsigned(head_.x_embed.out);
        const std::size_t arena_bytes = batch_arena_halves(slots_n, kDim, fused_) * sizeof(_Float16);
        if (arena_bytes <= Dev::kMaxTrueBatchBytes) {
            const std::size_t B = slots_n, L = Dev::kImageMaxL, Lp = Dev::kImageMaxLp, P = Dev::kImageMaxP;
            const std::size_t kQkv = std::size_t(3) * kDim, kFf = std::size_t(4) * kDim, kFf2 = std::size_t(2) * kFf;
            d_->bx = d_->alloc(B * L * kDim);
            d_->ba = d_->alloc(B * L * kDim);
            d_->bqkv = d_->alloc(B * L * kQkv);
            d_->bq = d_->alloc(B * Lp * kDim);
            d_->bk = d_->alloc(B * Lp * kDim);
            d_->bv = d_->alloc(B * Lp * kDim);
            d_->bo = d_->alloc(B * L * kDim);
            if (!fused_) d_->bhb = d_->alloc(B * L * kFf2);
            d_->bg = d_->alloc(B * L * kFf);
            d_->bzin = d_->alloc(B * std::size_t(kLatentC) * P);
            if (!d_->batch_ready) ck(hipEventCreateWithFlags(&d_->batch_ready, hipEventDisableTiming), "batch ready");
            if (!d_->batch_dl_done) ck(hipEventCreateWithFlags(&d_->batch_dl_done, hipEventDisableTiming), "batch dl done");
            d_->true_batch_cap = slots_n;
        }
    }
    d_->active_slots = slots_n;
    return this;
}

void GpuDecoder::enqueue(unsigned index, const std::vector<float>& input, int ny, int nx) {
    if (index >= d_->active_slots || d_->failed || d_->slots[index].busy)
        throw std::logic_error("image VAE: unavailable slot");
    if (ny < 1 || nx < 1 || std::size_t(ny) * nx > Dev::kImageMaxP ||
        input.size() != std::size_t(kLatentC) * ny * nx)
        throw std::invalid_argument("image VAE: invalid tile dimensions");
    auto& slot = d_->slots[index];
    slot.busy = true;
    slot.ny = ny;
    slot.nx = nx;
    for (std::size_t i = 0; i < input.size(); ++i) slot.pinned[i] = f2h(input[i]);
    if (d_->true_batch_cap > 1U) {
        slot.launched = false;
        return;
    }
    slot.launched = true;
    run_call({}, 1, ny, nx, nullptr, nullptr, -1, nullptr, nullptr, int(index));
}

std::vector<float> GpuDecoder::collect(unsigned index) {
    if (index >= d_->active_slots || !d_->slots[index].busy) throw std::logic_error("image VAE: empty slot");
    auto& slot = d_->slots[index];
    if (!slot.launched) {
        unsigned batch_idx[kMaxPipelineSlots];
        unsigned batch_n = 0;
        if (d_->true_batch_cap > 1U) {
            const int ny = slot.ny, nx = slot.nx;
            const unsigned max_n = std::min(d_->active_slots, d_->true_batch_cap);
            for (unsigned off = 0; off < d_->active_slots && batch_n < max_n; ++off) {
                const unsigned s = (index + off) % d_->active_slots;
                const auto& cand = d_->slots[s];
                if (!cand.busy || cand.launched) break;
                if (off > 0 && (cand.ny != ny || cand.nx != nx)) break;
                batch_idx[batch_n++] = s;
            }
        }
        if (batch_n > 1U) {
            run_batch(batch_idx, batch_n, slot.ny, slot.nx);
        } else {
            slot.launched = true;
            run_call({}, 1, slot.ny, slot.nx, nullptr, nullptr, -1, nullptr, nullptr, int(index));
        }
    }
    ck(hipEventSynchronize(slot.done), "image download");
    const auto* rows = slot.pinned + Dev::kImageInputCap;
    const auto pixels = precision::unpatchify<half_bits>(
        H16(rows, rows + std::size_t(slot.ny) * slot.nx * 768), 1, slot.ny, slot.nx, 1);
    std::vector<float> result(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) result[i] = h2f(pixels[i]);
    slot.busy = false;
    slot.launched = false;
    return result;
}

void GpuDecoder::cancel() noexcept {
    // A submission may have failed before either event was recorded.
    const auto compute = hipStreamSynchronize(d_->st);
    const auto copy = hipStreamSynchronize(d_->download);
    if (compute != hipSuccess || copy != hipSuccess) d_->failed = true;
    d_->rope_uploaded = {0, 0, 0};
    d_->batch_dl_done_recorded = false;
    for (auto& slot : d_->slots) {
        slot.busy = false;
        slot.launched = false;
    }
}

void GpuDecoder::run_batch(const unsigned* slot_indices, unsigned batch_n, int ny, int nx) {
    if (!image_ || batch_n < 2U || batch_n > d_->true_batch_cap)
        throw std::invalid_argument("image VAE batch: invalid batch size");
    const unsigned P = unsigned(ny * nx);
    if (ny < 1 || nx < 1 || P > Dev::kImageMaxP)
        throw std::invalid_argument("image VAE batch: tile box exceeds 16x16");
    const unsigned kDim = unsigned(head_.x_embed.out), kQkv = 3U * kDim, kFf = 4U * kDim, kFf2 = 2U * kFf;
    const unsigned heads = kDim / kHeadDim, pairs = kDim == 1024U ? 16U : 24U;
    const unsigned L = P + kSuffix, Lp = (L + 63U) / 64U * 64U;
    const unsigned ML = batch_n * L, MP = batch_n * P;
    const std::size_t row_elems = std::size_t(P) * 768U;
    if (std::size_t(batch_n) * row_elems > std::size_t(Dev::kMaxP) * kProj)
        throw std::logic_error("image VAE batch: proj_out capacity exceeded");
    const std::tuple<int, int, int> rope_key{1, ny, nx};
    auto& rope = d_->rope_cache[rope_key];
    if (rope.first.empty()) {
        const RopeTable r = image_rope_table(ny, nx, false, int(pairs / 8U));
        rope.first.resize(r.c.size()); rope.second.resize(r.s.size());
        for (std::size_t i = 0; i < r.c.size(); ++i) { rope.first[i] = f2h(r.c[i]); rope.second[i] = f2h(r.s[i]); }
    }
    hipStream_t st = d_->st;
    if (d_->batch_dl_done_recorded)
        ck(hipStreamWaitEvent(st, d_->batch_dl_done, 0), "wait for previous batch download");
    if (d_->rope_uploaded != rope_key) {
        ck(hipMemcpyAsync(d_->rc, rope.first.data(), rope.first.size() * 2, hipMemcpyHostToDevice, st), "rope c");
        ck(hipMemcpyAsync(d_->rs, rope.second.data(), rope.second.size() * 2, hipMemcpyHostToDevice, st), "rope s");
        d_->rope_uploaded = rope_key;
    }
    const std::size_t in_elems = std::size_t(kLatentC) * P;
    for (unsigned i = 0; i < batch_n; ++i) {
        const auto& s = d_->slots[slot_indices[i]];
        ck(hipMemcpyAsync(d_->bzin + std::size_t(i) * in_elems, s.pinned, in_elems * 2, hipMemcpyHostToDevice, st), "batch zin");
    }
    gpu::embed_batch(d_->bzin, d_->x_embed.w, d_->x_embed.b, d_->registers, d_->bx, P, batch_n, st, kDim);
    for (int li = 0; li < layers_; ++li) {
        const auto& w = d_->layers[std::size_t(li)];
        gpu::rms_norm(d_->bx, w.norm1, d_->ba, ML, st, kDim);
        gpu::gemm(d_->ba, kDim, w.qkv.w, w.qkv.b, d_->bqkv, kQkv, ML, kQkv, kDim, st);
        gpu::rms_rope_batch(d_->bqkv, d_->rc, d_->rs, d_->bq, d_->bk, d_->bv, L, Lp, batch_n, st, heads, pairs);
        gpu::attention_batch(d_->bq, d_->bk, d_->bv, d_->bo, L, Lp, batch_n, st, kDim);
        gpu::gemm_residual(d_->bo, kDim, w.out.w, w.out.b, w.scale1, d_->bx, kDim, ML, kDim, kDim, st);
        gpu::rms_norm(d_->bx, w.norm2, d_->ba, ML, st, kDim);
        if (fused_) {
            gpu::gemm_swiglu(d_->ba, kDim, w.w1.w, w.w1.b, d_->bg, kFf, ML, kFf2, kDim, st);
        } else {
            gpu::gemm(d_->ba, kDim, w.w1.w, w.w1.b, d_->bhb, kFf2, ML, kFf2, kDim, st);
            gpu::swiglu(d_->bhb, d_->bg, ML, st, kFf);
        }
        gpu::gemm_residual(d_->bg, kFf, w.w2.w, w.w2.b, w.scale2, d_->bx, kDim, ML, kDim, kFf, st);
    }
    gpu::layer_norm_batch(d_->bx, d_->ln_w, d_->ln_b, d_->ba, P, L, P, batch_n, st, kDim);
    gpu::gemm(d_->ba, kDim, d_->proj.w, d_->proj.b, d_->proj_out, 768U, MP, 768U, kDim, st);
    ck(hipEventRecord(d_->batch_ready, st), "batch projection ready");
    ck(hipStreamWaitEvent(d_->download, d_->batch_ready, 0), "wait for batch projection");
    for (unsigned i = 0; i < batch_n; ++i) {
        auto& s = d_->slots[slot_indices[i]];
        ck(hipMemcpyAsync(s.pinned + Dev::kImageInputCap, d_->proj_out + std::size_t(i) * row_elems,
                          row_elems * 2, hipMemcpyDeviceToHost, d_->download), "image batch projection rows");
        ck(hipEventRecord(s.done, d_->download), "image batch download done");
        s.launched = true;
    }
    ck(hipEventRecord(d_->batch_dl_done, d_->download), "batch download done");
    d_->batch_dl_done_recorded = true;
}

H16 GpuDecoder::run_call(const H16& dec_in, int nt, int ny, int nx, CallTiming* timing, H16* h_out,
                         int stop_after, const H16* h_in_override, H16* rows_out, int deferred_slot) {
    auto* slot = deferred_slot < 0 ? nullptr : &d_->slots[deferred_slot];
    const int kDim = head_.x_embed.out, kQkv = 3 * kDim, kFf = 4 * kDim, kFf2 = 2 * kFf;
    const unsigned heads = unsigned(kDim / kHeadDim), pairs = kDim == 1024 ? 16U : 24U;
    const unsigned P = unsigned(nt * ny * nx), L = P + kSuffix, Lp = (L + 63U) / 64U * 64U;
    if (image_ && nt != 1) throw std::invalid_argument("image VAE FAST: one latent frame required");
    if (nt < 1 || ny < 1 || nx < 1 || P > Dev::kMaxP) throw std::invalid_argument("h3 vae decoder: call box must be 1..7 x 1..16 x 1..16 (P <= 1792)");
    if (h_in_override) {
        if (h_in_override->size() != std::size_t(L) * kDim) throw std::invalid_argument("h3 vae decoder: residual input length != L x width");
    } else if (!slot && dec_in.size() != std::size_t(kLatentC) * P) {
        throw std::invalid_argument("h3 vae decoder: call input length != 24 x nt x ny x nx");
    }
    if (stop_after > layers_) throw std::invalid_argument("h3 vae decoder: stop_after beyond the loaded layers");
    const std::tuple<int, int, int> rope_key{nt, ny, nx};
    auto& rope = d_->rope_cache[rope_key];
    if (rope.first.empty()) {
        const RopeTable r = image_ ? image_rope_table(ny, nx, false, int(pairs / 8U)) : rope_table(nt, ny, nx);
        rope.first.resize(r.c.size()); rope.second.resize(r.s.size());
        for (std::size_t i = 0; i < r.c.size(); ++i) { rope.first[i] = f2h(r.c[i]); rope.second[i] = f2h(r.s[i]); }
    }
    hipStream_t st = d_->st;
    if (slot && d_->batch_dl_done_recorded)
        ck(hipStreamWaitEvent(st, d_->batch_dl_done, 0), "wait for previous batch download");
    const auto t0 = std::chrono::steady_clock::now();
    if (d_->rope_uploaded != rope_key) {
        ck(hipMemcpyAsync(d_->rc, rope.first.data(), rope.first.size() * 2, hipMemcpyHostToDevice, st), "rope c");
        ck(hipMemcpyAsync(d_->rs, rope.second.data(), rope.second.size() * 2, hipMemcpyHostToDevice, st), "rope s");
        d_->rope_uploaded = rope_key;
    }
    if (timing) ck(hipEventRecord(d_->ev[0], st), "ev");
    if (h_in_override) {
        ck(hipMemcpyAsync(d_->x, h_in_override->data(), std::size_t(L) * kDim * 2, hipMemcpyHostToDevice, st), "h_in");
    } else {
        ck(hipMemcpyAsync(d_->zin, slot ? slot->pinned : dec_in.data(), std::size_t(kLatentC) * P * 2, hipMemcpyHostToDevice, st), "zin");
        gpu::embed(d_->zin, d_->x_embed.w, d_->x_embed.b, d_->registers, d_->x, P, st, unsigned(kDim));
    }
    if (timing) ck(hipEventRecord(d_->ev[1], st), "ev");
    const int nl = stop_after < 0 ? layers_ : stop_after;
    // STRIX_H3_VAE_PROFILE=1: events around every op of every layer (timing only; same launches)
    static const bool profile = strix::envcfg::flag("STRIX_H3_VAE_PROFILE", false);
    std::vector<hipEvent_t> pev;
    const auto mark = [&] {
        if (!profile) return;
        hipEvent_t e;
        ck(hipEventCreate(&e), "event");
        ck(hipEventRecord(e, st), "event");
        pev.push_back(e);
    };
    mark();
    for (int li = 0; li < nl; ++li) {
        const auto& w = d_->layers[std::size_t(li)];
        gpu::rms_norm(d_->x, w.norm1, d_->a, L, st, unsigned(kDim)); mark();
        gpu::gemm(d_->a, kDim, w.qkv.w, w.qkv.b, d_->qkv, kQkv, L, kQkv, kDim, st); mark();
        gpu::rms_rope(d_->qkv, d_->rc, d_->rs, d_->q, d_->k, d_->v, L, Lp, st, heads, pairs); mark();
        gpu::attention(d_->q, d_->k, d_->v, d_->o, L, Lp, st, unsigned(kDim)); mark();
        gpu::gemm_residual(d_->o, kDim, w.out.w, w.out.b, w.scale1, d_->x, kDim, L, kDim, kDim, st); mark();
        gpu::rms_norm(d_->x, w.norm2, d_->a, L, st, unsigned(kDim)); mark();
        if (fused_) {
            gpu::gemm_swiglu(d_->a, kDim, w.w1.w, w.w1.b, d_->g, kFf, L, kFf2, kDim, st); mark(); mark();
        } else {
            gpu::gemm(d_->a, kDim, w.w1.w, w.w1.b, d_->hb, kFf2, L, kFf2, kDim, st); mark();
            gpu::swiglu(d_->hb, d_->g, L, st, unsigned(kFf)); mark();
        }
        gpu::gemm_residual(d_->g, kFf, w.w2.w, w.w2.b, w.scale2, d_->x, kDim, L, kDim, kFf, st); mark();
    }
    if (profile && !pev.empty()) {
        ck(hipStreamSynchronize(st), "sync");
        static const char* names[9] = {"rms1", "qkv", "rmsrope", "attn", "out", "rms2", "w1", "swiglu", "w2"};
        double t[9] = {};
        for (std::size_t i = 1; i < pev.size(); ++i) {
            float ms = 0;
            ck(hipEventElapsedTime(&ms, pev[i - 1], pev[i]), "elapsed");
            t[(i - 1) % 9] += ms;
        }
        std::printf("  profile L=%u:", L);
        for (int i = 0; i < 9; ++i) std::printf(" %s %.1f", names[i], t[i]);
        std::printf(" ms\n");
        for (auto e : pev) (void)hipEventDestroy(e);
    }
    if (timing) ck(hipEventRecord(d_->ev[2], st), "ev");
    if (h_out) {
        h_out->resize(std::size_t(L) * kDim);
        ck(hipMemcpyAsync(h_out->data(), d_->x, h_out->size() * 2, hipMemcpyDeviceToHost, st), "h_out");
    }
    gpu::layer_norm(d_->x, d_->ln_w, d_->ln_b, d_->a, P, st, unsigned(kDim));
    const unsigned projection = image_ ? 768U : kProj;
    gpu::gemm(d_->a, kDim, d_->proj.w, d_->proj.b, slot ? slot->output : d_->proj_out, projection, P, projection, kDim, st);
    if (timing) ck(hipEventRecord(d_->ev[3], st), "ev");
    const std::size_t row_elems = std::size_t(P) * projection;
    if (slot) {
        ck(hipEventRecord(slot->ready, st), "projection ready");
        ck(hipStreamWaitEvent(d_->download, slot->ready, 0), "wait for projection");
        ck(hipMemcpyAsync(slot->pinned + Dev::kImageInputCap, slot->output, row_elems * 2,
                          hipMemcpyDeviceToHost, d_->download), "image projection rows");
        ck(hipEventRecord(slot->done, d_->download), "image download done");
        return {};
    }
    H16 rows;
    if (pipeline_enabled() && !h_out) {
        // Direct callers still collect synchronously, including video.
        auto& staging = d_->slots[0];
        staging.allocate_staging(Dev::input_cap + std::size_t(Dev::kMaxP) * projection);
        ck(hipMemcpyAsync(staging.pinned, d_->proj_out, row_elems * 2, hipMemcpyDeviceToHost, st), "proj rows pinned");
        ck(hipStreamSynchronize(st), "sync");
        rows.assign(staging.pinned, staging.pinned + row_elems);
    } else {
        rows.resize(row_elems);
        ck(hipMemcpyAsync(rows.data(), d_->proj_out, rows.size() * 2, hipMemcpyDeviceToHost, st), "proj rows");
        ck(hipStreamSynchronize(st), "sync");
    }
    H16 out;
    if (rows_out) *rows_out = std::move(rows);  // caller unpatchifies (off the GPU's critical path)
    else out = image_ ? precision::unpatchify<half_bits>(rows, nt, ny, nx, 1) : unpatchify(rows, nt, ny, nx);
    if (timing) {
        float a = 0, b = 0;
        ck(hipEventElapsedTime(&a, d_->ev[0], d_->ev[1]), "elapsed");
        ck(hipEventElapsedTime(&b, d_->ev[1], d_->ev[2]), "elapsed");
        timing->embed_ms = a;
        timing->layers_ms = b;
        ck(hipEventElapsedTime(&a, d_->ev[2], d_->ev[3]), "elapsed");
        timing->head_ms = a;
        timing->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return out;
}

// Host work overlaps the GPU: the call inputs (latent box + post_quant_conv) are built by worker threads ahead of the
// GPU loop, and each call's unpatchify runs on a worker while the GPU decodes the next calls. Same functions on the
// same data: the outputs are the bits of the serial loop.
std::vector<Pix16> GpuDecoder::decode_calls(const DecodePlan& p, const H16& zp, CallRange r) {
    const auto calls = decoder_calls(p);
    if (zp.size() != std::size_t(24) * std::size_t(p.T + p.pad_tokens) * std::size_t(p.H) * std::size_t(p.W))
        throw std::invalid_argument("h3 vae decoder: padded latent length != 24 x (T + pad) x H x W");
    if (r.first < 0 || r.last > int(calls.size()) || r.first > r.last) throw std::invalid_argument("h3 vae decoder: call range");
    const int n = r.last - r.first;
    std::vector<Pix16> out(static_cast<std::size_t>(std::max(0, n)));
    if (n <= 0) return out;
    const unsigned workers = std::max(2U, std::min(8U, std::thread::hardware_concurrency() / 2U));
    std::vector<H16> inputs(static_cast<std::size_t>(n)), rows(static_cast<std::size_t>(n));
    {
        std::atomic<int> next{0};
        Workers pool;  // declared after the buffers it writes: joined before they are destroyed
        for (unsigned w = 0; w < workers; ++w)
            pool.run([&] {
                for (int i = next++; i < n; i = next++) {
                    maybe_fail(FaultStage::call_input, i);
                    inputs[std::size_t(i)] = call_input(head_, p, zp, calls[std::size_t(r.first + i)]);
                }
            });
        pool.join();  // rethrows a worker's exception
    }
    Workers post;  // unpatchify workers, at most `workers` in flight; joined on every path (also if the GPU loop throws)
    for (int i = 0; i < n; ++i) {
        const DecoderCall& c = calls[std::size_t(r.first + i)];
        maybe_fail(FaultStage::gpu_loop, i);
        (void)decode_call(inputs[std::size_t(i)], c.nt, c.ny, c.nx, nullptr, nullptr, -1, nullptr, &rows[std::size_t(i)]);
        H16().swap(inputs[std::size_t(i)]);
        if (post.failed()) break;  // stop early; join() below rethrows
        if (post.size() >= workers) post.join_oldest();
        post.run([&, i, c] {
            maybe_fail(FaultStage::unpatchify, i);
            Pix16& t = out[std::size_t(i)];
            t.C = 3; t.F = 4 * c.nt; t.Hh = 16 * c.ny; t.Ww = 16 * c.nx;
            t.v = unpatchify(rows[std::size_t(i)], c.nt, c.ny, c.nx);
            H16().swap(rows[std::size_t(i)]);
        });
    }
    post.join();
    return out;
}

std::vector<float> GpuDecoder::decode(const H16& z_norm, int T, int H, int W, double* seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    const DecodePlan p = make_plan(T, H, W);
    const H16 zp = denormalize_and_pad(p, z_norm, head_.latents_mean.data(), head_.latents_std.data());
    // one node = the two-node gather path with one rank: chunks are finalized while the GPU decodes the next ones
    FrameAssembler frames(p);
    decode_pieces(p, zp, {0, p.calls()}, [&](DecodePiece&& x) { frames.push(std::move(x)); });
    auto out = frames.take();
    if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

// Whole chunks [r.first, r.last) as canvases (decode_pieces over the chunks' calls; every piece is whole).
std::vector<Pix16> GpuDecoder::decode_chunks(const DecodePlan& p, const H16& zp, ChunkRange r) {
    if (r.first < 0 || r.last > p.num_chunks || r.first > r.last) throw std::invalid_argument("h3 vae decoder: chunk range");
    const int per = int(p.ty.start.size() * p.tx.start.size());
    std::vector<Pix16> canvases(static_cast<std::size_t>(r.last - r.first));
    decode_pieces(p, zp, {r.first * per, r.last * per}, [&](DecodePiece&& x) { canvases[std::size_t(x.chunk - r.first)] = std::move(x.canvas); });
    return canvases;
}

// Segment-pipelined decode of a call range (a segment = the range's calls inside one chunk): the GPU runs the calls in
// canonical order; when a segment's last call is done, a worker unpatchifies its calls and, for a whole chunk,
// assembles the canvas while the GPU decodes the next segment. The next segment's call inputs are built ahead by a
// worker. Same functions on the same data in the same per-chunk order as decode_calls + blend_calls: the same bits.
void GpuDecoder::decode_pieces(const DecodePlan& p, const H16& zp, CallRange r, const std::function<void(DecodePiece&&)>& sink) {
    const auto calls = decoder_calls(p);
    if (zp.size() != std::size_t(24) * std::size_t(p.T + p.pad_tokens) * std::size_t(p.H) * std::size_t(p.W))
        throw std::invalid_argument("h3 vae decoder: padded latent length != 24 x (T + pad) x H x W");
    const auto spans = piece_spans(p, r);  // validates the range
    const int nseg = int(spans.size());
    if (nseg == 0) return;
    std::vector<std::vector<H16>> rows(static_cast<std::size_t>(nseg)), inputs(static_cast<std::size_t>(nseg));
    for (int k = 0; k < nseg; ++k) rows[std::size_t(k)].resize(std::size_t(spans[std::size_t(k)].call_last - spans[std::size_t(k)].call_first));
    std::mutex sink_mu;
    const auto build_inputs = [&](int k) {  // segment k: its calls' inputs
        const PieceSpan& sp = spans[std::size_t(k)];
        auto& in = inputs[std::size_t(k)];
        in.resize(std::size_t(sp.call_last - sp.call_first));
        for (int ci = sp.call_first; ci < sp.call_last; ++ci) {
            maybe_fail(FaultStage::call_input, ci);
            in[std::size_t(ci - sp.call_first)] = call_input(head_, p, zp, calls[std::size_t(ci)]);
        }
    };
    build_inputs(0);
    Workers ahead, post;  // declared after the buffers they use: joined before those are destroyed
    for (int k = 0; k < nseg; ++k) {
        const PieceSpan sp = spans[std::size_t(k)];
        if (k + 1 < nseg) ahead.run([&, k] { build_inputs(k + 1); });
        for (int ci = sp.call_first; ci < sp.call_last; ++ci) {
            const DecoderCall& c = calls[std::size_t(ci)];
            maybe_fail(FaultStage::gpu_loop, ci);
            (void)decode_call(inputs[std::size_t(k)][std::size_t(ci - sp.call_first)], c.nt, c.ny, c.nx, nullptr, nullptr, -1, nullptr,
                              &rows[std::size_t(k)][std::size_t(ci - sp.call_first)]);
        }
        std::vector<H16>().swap(inputs[std::size_t(k)]);
        post.run([&, k, sp] {
            DecodePiece x;
            x.chunk = sp.chunk; x.call_first = sp.call_first; x.call_last = sp.call_last; x.whole = sp.whole;
            std::vector<Pix16> tiles(static_cast<std::size_t>(sp.call_last - sp.call_first));
            for (int ci = sp.call_first; ci < sp.call_last; ++ci) {
                const DecoderCall& c = calls[std::size_t(ci)];
                maybe_fail(FaultStage::unpatchify, ci);
                Pix16& t = tiles[std::size_t(ci - sp.call_first)];
                t.C = 3; t.F = 4 * c.nt; t.Hh = 16 * c.ny; t.Ww = 16 * c.nx;
                t.v = unpatchify(rows[std::size_t(k)][std::size_t(ci - sp.call_first)], c.nt, c.ny, c.nx);
                H16().swap(rows[std::size_t(k)][std::size_t(ci - sp.call_first)]);
            }
            maybe_fail(FaultStage::chunk_assembly, sp.chunk);
            if (sp.whole) {
                const int nx = int(p.tx.start.size());
                x.canvas = assemble_chunk(p, [&](int i, int jj) { return tiles[std::size_t(i * nx + jj)]; });
            } else {
                x.tiles = std::move(tiles);
            }
            const std::lock_guard<std::mutex> lock(sink_mu);
            sink(std::move(x));
        });
        ahead.join();  // next segment's inputs (rethrows a worker failure)
        if (post.failed()) break;
    }
    post.join();
}

}  // namespace strix::h3::vae
