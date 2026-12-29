// CudaEncoder: the shared vision plan (encoder_plan.hpp) bound to the FP32 CUDA kernels of src/cuda/core/vision.
// Launch glue and memory only; no kernel lives here.
#include "strix/vision/encoder_cuda.hpp"

#include "../cuda/core/vision/vision_tower.hpp"
#include "encoder_plan.hpp"
#include "encoder_layout.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace strix::vision {
namespace {

namespace cv = strix::cuda_core::vision;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision cuda: ") + what + ": " + cudaGetErrorString(e));
}

// Owning device allocation.
struct Dev {
    void* p = nullptr;
    std::size_t n = 0;
    Dev() = default;
    explicit Dev(std::size_t bytes) : n(bytes) {
        if (bytes) ck(cudaMalloc(&p, bytes), "alloc");
    }
    Dev(Dev&& o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            reset();
            p = std::exchange(o.p, nullptr);
            n = std::exchange(o.n, 0);
        }
        return *this;
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { reset(); }
    void reset() {
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
    }
    void reserve(std::size_t bytes) {
        if (n < bytes) *this = Dev(bytes);
    }
    float* f() const { return static_cast<float*>(p); }
};

Dev upload(const Tensor& t) {
    if (!t) return {};
    std::vector<float> h(t.size());
    for (std::size_t i = 0; i < h.size(); ++i) h[i] = t.at(i);
    Dev d(h.size() * 4U);
    ck(cudaMemcpy(d.p, h.data(), d.n, cudaMemcpyHostToDevice), "weight upload");
    return d;
}
struct Panel {
    Dev w, b;
    cudaDataType type;
    unsigned n = 0, k = 0;
};
Panel make_panel(const Tensor& w, const Tensor& bias, bool sync = true) {
    if (!w) throw std::invalid_argument("vision cuda: missing weight");
    if (bias && bias.size() != w.rows) throw std::invalid_argument("vision cuda: bias shape");
    const auto type = w.type == Tensor::Type::bf16 ? CUDA_R_16BF : w.type == Tensor::Type::f16 ? CUDA_R_16F : CUDA_R_32F;
    Dev matrix(w.size() * (type == CUDA_R_32F ? 4U : 2U));
    ck(cudaMemcpy(matrix.p, w.data, matrix.n, cudaMemcpyHostToDevice), "matrix upload");
    Panel panel{std::move(matrix), upload(bias), type, static_cast<unsigned>(w.rows), static_cast<unsigned>(w.cols)};
    // Pageable H2D copies may return after staging. Publish only after the load stream has finished.
    if (sync) ck(cudaStreamSynchronize(nullptr), "panel upload");
    return panel;
}

struct Block {
    Panel qkv, out, mlp1, mlp2;
    Dev n1w, n1b, n2w, n2b;
};

std::size_t tensor_scratch_bytes(const EncoderConfig& c, unsigned rows, unsigned chunk) {
    const auto width = std::size_t{c.width};
    const auto longest = std::size_t{rows};
    const auto linear = std::max({longest * (width + c.patch_dim()), longest * 4 * width,
                                  std::size_t{chunk} * (width + c.mlp_out())});
    const auto attention = longest * (12 * width + 8 * c.heads * std::min(rows, 256U));
    return std::max(linear * sizeof(float), attention);
}

}  // namespace

bool cuda_supported(const EncoderConfig& c, std::string* why) {
    const auto no = [&](const char* m) {
        if (why) *why = m;
        return false;
    };
    if (!c.heads || c.width % c.heads) return no("width not divisible by heads");
    const unsigned d = c.head_dim();
    if (d == 0 || d > 128U) return no("head dimension above 128");
    if (c.has_rope() && d % 2U) return no("odd head dimension with rotary positions");
    if (c.qk_norm) return no("per-head q/k norm runs on the host reference only");
    return true;
}

struct CudaEncoder::Impl {
    EncoderConfig cfg;
    CudaEncoderOptions opt;
    bool loaded = false;
    Panel patch;
    std::vector<Block> blocks;
    Dev enw, enb, fnw, fnb;
    tower::PanelCache<Panel> projector;
    Dev ws, project, scratch;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float* pinned = nullptr;
    std::size_t capacity = 0;
    std::uint64_t epoch = 0;
    const std::shared_ptr<const void> owner = std::make_shared<const char>(0);
    bool stream_pending = false;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        if (pinned) cudaFreeHost(pinned);
        if (stream) cudaStreamDestroy(stream);
    }
    void drain_stream(const char* what) {
        if (!stream_pending) return;
        ck(cudaStreamSynchronize(stream), what);
        stream_pending = false;
    }
    void reserve_host(std::size_t count) {
        if (capacity >= count) return;
        if (pinned) drain_stream("staging resize");
        float* next = nullptr;
        ck(cudaMallocHost(&next, count * sizeof(float)), "staging");
        if (pinned) cudaFreeHost(pinned);
        pinned = next;
        capacity = count;
    }
    void copy_out(float* dst, const float* src, std::size_t count) {
        reserve_host(count);
        ck(cudaMemcpyAsync(pinned, src, count * 4U, cudaMemcpyDeviceToHost, stream), "download");
        ck(cudaStreamSynchronize(stream), "vision completion");
        stream_pending = false;
        std::memcpy(dst, pinned, count * 4U);
    }

    // Per-encode state the plan's steps read (valid inside encode only).
    unsigned N = 0;
    float *x = nullptr, *nrm = nullptr, *qkv = nullptr, *ao = nullptr, *mid = nullptr, *act = nullptr, *patches = nullptr, *pos = nullptr,
          *cs = nullptr, *sn = nullptr;
    const float* hidden = nullptr;
    // Cached RoPE trig signature so repeated encodes with identical layout skip CPU trig + H2D upload.
    float *rope_cs = nullptr, *rope_sn = nullptr;
    std::vector<float> rope_angles;

    cv::Norm norm_kind() const { return cfg.norm == EncoderConfig::Norm::layernorm ? cv::Norm::layernorm : cv::Norm::rmsnorm; }
    void norm(const float* in, float* out, const Dev& w, const Dev& b) const {
        ck(cv::norm_rows(in, out, N, cfg.width, w.f(), b.f(), cfg.eps, norm_kind(), stream), "norm");
    }
    void gemm(const Panel& p, const float* in, unsigned rows, float* out, unsigned ldy, bool add) {
        if (blas && p.type != CUDA_R_32F && ldy == p.n && rows) {
            scratch.reserve(std::size_t{rows} * (p.k + p.n) * 4);
            cv::tensor_linear(blas, stream, in, p.w.p, p.type, p.b.f(), out, rows, p.n, p.k, add, scratch.p);
            ck(cudaGetLastError(), "tensor linear");
            return;
        }
        ck(cv::gemm_nt(in, p.w.p, p.type, p.b.f(), out, rows, p.n, p.k, ldy, add, stream), "gemm");
    }
    const Panel& panel_for(const Tensor& w, const Tensor& bias) {
        return projector.get(w, bias, [&] { return make_panel(w, bias); });
    }

    // Steps of the shared plan (encoder_plan.hpp).
    void embed() { gemm(patch, patches, N, x, cfg.width, false); }
    void add_positions() { ck(cv::add_rows(x, pos, std::size_t{N} * cfg.width, stream), "add positions"); }
    void norm_embed() { norm(x, x, enw, enb); }
    void attn_norm(unsigned l) { norm(x, nrm, blocks[l].n1w, blocks[l].n1b); }
    void qkv_step(unsigned l) { gemm(blocks[l].qkv, nrm, N, qkv, 3U * cfg.width, false); }
    void rope(unsigned) {
        ck(cv::rope_qkv(qkv, cs, sn, N, cfg.heads, cfg.head_dim(), cfg.rope_pairing == EncoderConfig::RopePairing::adjacent, stream), "rope");
    }
    void attend(unsigned, unsigned row0, unsigned n) {
        if (!blas) {
            ck(cv::attention_tile(qkv, ao, row0, n, cfg.heads, cfg.head_dim(), stream), "attention");
            return;
        }
        scratch.reserve(std::size_t{n} * (12 * cfg.width + 8 * cfg.heads * std::min(n, 256U)));
        const auto offset = std::size_t{row0} * cfg.width;
        cv::tensor_attention(blas, stream, qkv + 3 * offset, ao + offset, n, cfg.heads, cfg.head_dim(), scratch.p);
        ck(cudaGetLastError(), "tensor attention");
    }
    void out_proj(unsigned l) { gemm(blocks[l].out, ao, N, x, cfg.width, true); }
    void mlp_norm(unsigned l) { norm(x, nrm, blocks[l].n2w, blocks[l].n2b); }
    void mlp(unsigned l, unsigned r0, unsigned nr) {
        const Block& b = blocks[l];
        gemm(b.mlp1, nrm + std::size_t{r0} * cfg.width, nr, mid, cfg.mlp_out(), false);
        const cv::Act kind = cfg.mlp == EncoderConfig::Mlp::gelu ? cv::Act::gelu : cfg.mlp == EncoderConfig::Mlp::gelu_tanh ? cv::Act::gelu_tanh : cv::Act::swiglu;
        ck(cv::activate_rows(mid, act, nr, cfg.mlp_width, kind, cfg.swiglu_limit, cfg.swiglu_gate_first, stream), "activation");
        gemm(b.mlp2, act, nr, x + std::size_t{r0} * cfg.width, cfg.width, true);
    }
    void tap(unsigned, std::vector<std::vector<float>>& taps) {
        taps.emplace_back(std::size_t{N} * cfg.width);
        ck(cudaMemcpyAsync(taps.back().data(), x, taps.back().size() * 4U, cudaMemcpyDeviceToHost, stream), "tap download");
    }
    void final_norm() {
        norm(x, nrm, fnw, fnb);
        hidden = nrm;
    }
    std::vector<float> download(const float* dev) {
        std::vector<float> h(std::size_t{N} * cfg.width);
        copy_out(h.data(), dev, h.size());
        return h;
    }
};

CudaEncoder::CudaEncoder(EncoderConfig cfg, CudaEncoderOptions opt) : impl_(std::make_unique<Impl>()) {
    validate(cfg);
    std::string why;
    if (!cuda_supported(cfg, &why)) throw std::invalid_argument("vision cuda: " + why);
    impl_->cfg = std::move(cfg);
    impl_->opt = opt;
    ck(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking), "stream");
    if (opt.tensor_cores && (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS ||
                             cublasSetStream(impl_->blas, impl_->stream) != CUBLAS_STATUS_SUCCESS))
        throw std::runtime_error("vision cuda: cuBLAS setup failed");
}
CudaEncoder::~CudaEncoder() = default;

void CudaEncoder::load(const EncoderWeights& w) {
    auto& im = *impl_;
    validate(im.cfg, w);
    // Build the whole replacement before touching live state: a failed upload throws here and leaves the previous
    // load (or the unloaded state) exactly as it was, never a half-filled block vector marked loaded.
    Panel patch = make_panel(w.patch_w, im.cfg.patch_bias ? w.patch_b : Tensor{}, false);
    Dev enw = upload(w.embed_norm_w), enb = upload(w.embed_norm_b), fnw = upload(w.final_norm_w), fnb = upload(w.final_norm_b);
    std::vector<Block> blocks;
    blocks.reserve(w.blocks.size());
    for (const auto& b : w.blocks) {
        Block d;
        d.qkv = make_panel(b.qkv_w, b.qkv_b, false);
        d.out = make_panel(b.out_w, b.out_b, false);
        d.mlp1 = make_panel(b.mlp1_w, b.mlp1_b, false);
        d.mlp2 = make_panel(b.mlp2_w, b.mlp2_b, false);
        d.n1w = upload(b.norm1_w);
        d.n1b = upload(b.norm1_b);
        d.n2w = upload(b.norm2_w);
        d.n2b = upload(b.norm2_b);
        blocks.push_back(std::move(d));
    }
    ck(cudaStreamSynchronize(nullptr), "tower upload");
    im.drain_stream("tower reload");
    // Publish (move-only, no allocation, cannot fail).
    im.projector.clear();
    im.ws.reset();
    im.project.reset();
    im.scratch.reset();
    im.hidden = nullptr;
    im.rope_cs = nullptr;
    im.rope_sn = nullptr;
    im.rope_angles.clear();
    im.patch = std::move(patch);
    im.enw = std::move(enw);
    im.enb = std::move(enb);
    im.fnw = std::move(fnw);
    im.fnb = std::move(fnb);
    im.blocks = std::move(blocks);
    im.loaded = true;
}
void CudaEncoder::unload() {
    auto& im = *impl_;
    im.drain_stream("unload");
    im.blocks.clear();
    im.projector.clear();
    im.ws.reset();
    im.project.reset();
    im.scratch.reset();
    im.hidden = nullptr;
    im.rope_cs = nullptr;
    im.rope_sn = nullptr;
    im.rope_angles.clear();
    im.patch = Panel{};
    im.enw.reset();
    im.enb.reset();
    im.fnw.reset();
    im.fnb.reset();
    im.loaded = false;
}
bool CudaEncoder::loaded() const { return impl_->loaded; }

std::size_t CudaEncoder::device_bytes() const {
    const auto& im = *impl_;
    std::size_t n = im.ws.n + im.project.n + im.scratch.n + im.patch.w.n + im.patch.b.n + im.enw.n + im.enb.n + im.fnw.n + im.fnb.n;
    for (const auto& b : im.blocks)
        n += b.qkv.w.n + b.qkv.b.n + b.out.w.n + b.out.b.n + b.mlp1.w.n + b.mlp1.b.n + b.mlp2.w.n + b.mlp2.b.n + b.n1w.n + b.n1b.n + b.n2w.n + b.n2b.n;
    for (const auto& kv : im.projector.entries()) n += kv.second.w.n + kv.second.b.n;
    return n;
}

const char* CudaEncoder::arithmetic() const {
    return impl_->blas ? "vision-cuda-tc-split-bf16attn3-f64proj-v1" : kArithmetic;
}

EncoderOutput CudaEncoder::encode(const PatchGrid& grid, const PositionInputs& pos) { return run(grid, pos, false); }

EncoderOutput CudaEncoder::encode_for_projection(const PatchGrid& grid, const PositionInputs& pos) {
    return run(grid, pos, impl_->blas && Encoder::project_device());
}

EncoderOutput CudaEncoder::run(const PatchGrid& grid, const PositionInputs& pos, bool resident) {
    auto& im = *impl_;
    const auto& c = im.cfg;
    if (!im.loaded) throw std::logic_error("vision cuda: encode before load");
    validate(c, grid, pos);
    const std::vector<unsigned> tiles = tower::tile_ends(grid);
    const unsigned N = grid.rows;
    const bool addend = !pos.addend.empty();
    const unsigned chunk = tower::mlp_chunk_rows(c, N, im.opt.mlp_workspace_bytes);
    const tower::Buffers b = tower::buffers(c, N, chunk, addend);
    const std::size_t floats = b.total();
    ++im.epoch;
    im.drain_stream("pending resident encode");
    im.hidden = nullptr;
    if (im.ws.n < floats * 4U) {
        im.ws.reset();
        im.ws = Dev(floats * 4U);
    }
    // Reserve all tower temporaries before the first transfer. No allocation
    // inside a layer, including the first image or a larger grid.
    if (im.blas) im.scratch.reserve(tensor_scratch_bytes(c, N, chunk));
    im.N = N;
    float* cur = im.ws.f();
    const auto take = [&](std::size_t count) {
        float* r = count ? cur : nullptr;
        cur += count;
        return r;
    };
    im.x = take(b.x);
    im.nrm = take(b.nrm);
    im.qkv = take(b.qkv);
    im.ao = take(b.ao);
    im.mid = take(b.mid);
    im.act = take(b.act);
    im.patches = take(b.patches);
    im.pos = take(b.pos);
    im.cs = take(b.trig);
    im.sn = take(b.trig);
    im.reserve_host(std::max(b.x, b.patches + b.pos + 2 * b.trig));
    float* staging = im.pinned;
    const auto send = [&](float* dst, const std::vector<float>& src) {
        std::memcpy(staging, src.data(), src.size() * 4);
        ck(cudaMemcpyAsync(dst, staging, src.size() * 4, cudaMemcpyHostToDevice, im.stream), "encode input");
        staging += src.size();
    };
    send(im.patches, grid.data);
    if (addend) send(im.pos, pos.addend);
    if (c.has_rope()) {
        const std::size_t count = pos.angles.size();
        if (im.rope_cs != im.cs || im.rope_sn != im.sn || im.rope_angles != pos.angles) {
            float* const cs = staging;
            float* const sn = staging + count;
            staging += 2U * count;
            layout::compute_rope_trig(pos.angles.data(), count, cs, sn);
            ck(cudaMemcpyAsync(im.cs, cs, count * 4U, cudaMemcpyHostToDevice, im.stream), "encode input");
            ck(cudaMemcpyAsync(im.sn, sn, count * 4U, cudaMemcpyHostToDevice, im.stream), "encode input");
            im.rope_cs = im.cs;
            im.rope_sn = im.sn;
            im.rope_angles = pos.angles;
        }
    }
    EncoderOutput out;
    out.rows = N;
    out.width = c.width;
    struct Steps {  // the names the plan calls onto the implementation's step bodies
        CudaEncoder::Impl& i;
        void embed() { i.embed(); }
        void add_positions() { i.add_positions(); }
        void norm_embed() { i.norm_embed(); }
        void layer_begin(unsigned) {}
        void layer_end(unsigned) {}
        void attn_norm(unsigned l) { i.attn_norm(l); }
        void qkv(unsigned l) { i.qkv_step(l); }
        void rope(unsigned l) { i.rope(l); }
        void attend(unsigned l, unsigned r0, unsigned n) { i.attend(l, r0, n); }
        void out_proj(unsigned l) { i.out_proj(l); }
        void mlp_norm(unsigned l) { i.mlp_norm(l); }
        void mlp(unsigned l, unsigned r0, unsigned nr) { i.mlp(l, r0, nr); }
        void tap(unsigned l, std::vector<std::vector<float>>& t) { i.tap(l, t); }
        void final_norm() { i.final_norm(); }
    } steps{im};
    im.hidden = im.x;
    tower::drive(c, tiles, N, chunk, addend, steps, out);
    if (resident) {
        if (!out.taps.empty()) {
            ck(cudaStreamSynchronize(im.stream), "resident encode");
            im.stream_pending = false;
        } else {
            // Leave im.stream async so an immediately following merge_project() queues on the same stream without a stall.
            im.stream_pending = true;
        }
        out.device_epoch = im.epoch;
        out.device_owner = im.owner;
    } else out.hidden = im.download(im.hidden);
    return out;
}

bool CudaEncoder::release_linear(const Tensor& w, const Tensor& bias) { return impl_->projector.release(w, bias); }

void CudaEncoder::prepare_linear(const Tensor& w, const Tensor& bias) { (void)impl_->panel_for(w, bias); }

void CudaEncoder::reserve(unsigned rows, unsigned tiles) {
    auto& im = *impl_;
    if (!rows || !tiles || tiles > rows) throw std::invalid_argument("vision cuda: reserve rows / tiles");
    const auto& c = im.cfg;
    const unsigned chunk = tower::mlp_chunk_rows(c, rows, im.opt.mlp_workspace_bytes);
    const tower::Buffers b = tower::buffers(c, rows, chunk, c.has_learned());
    const std::size_t bytes = b.total() * 4U;
    if (im.ws.n < bytes) {
        im.drain_stream("reserve");
        im.hidden = nullptr;
        ++im.epoch;
        im.ws.reset();
        im.ws = Dev(bytes);
    }
    if (im.blas) im.scratch.reserve(tensor_scratch_bytes(c, rows, chunk));
    im.reserve_host(std::max(b.x, b.patches + b.pos + 2 * b.trig));
}

void CudaEncoder::linear(const Tensor& w, const Tensor& bias, const float* x, std::size_t rows, float* y) {
    auto& im = *impl_;
    if (!x || !y) throw std::invalid_argument("vision cuda: linear operands");
    const Panel& p = im.panel_for(w, bias);
    if (!rows) return;
    im.drain_stream("linear");
    im.project.reserve(rows * (p.k + p.n) * 4U);
    im.reserve_host(rows * std::max(p.k, p.n));
    float* input = im.project.f();
    float* output = input + rows * p.k;
    std::memcpy(im.pinned, x, rows * p.k * 4);
    ck(cudaMemcpyAsync(input, im.pinned, rows * p.k * 4, cudaMemcpyHostToDevice, im.stream), "linear upload");
    im.gemm(p, input, static_cast<unsigned>(rows), output, p.n, false);
    im.copy_out(y, output, rows * p.n);
}

void CudaEncoder::merge_project(const EncoderOutput& h, unsigned height, unsigned width, const MergeProjector& m, float* rows) {
    auto& im = *impl_;
    if (!h.device_epoch) {
        // Preserve the host transcendental rounding of the original EXACT projector.
        DenseOps::merge_project(h, height, width, m, rows);
        return;
    }
    if (!h.resident_for(im.owner, im.epoch) || !im.hidden || h.rows != im.N || h.width != im.cfg.width)
        throw std::invalid_argument("vision cuda: stale or foreign hidden rows");
    const auto g = layout::projector_geometry(h, height, width, m, rows, true);
    const Panel& first = im.panel_for(m.w1, m.b1);
    const Panel& second = im.panel_for(m.w2, m.b2);
    const std::size_t count = g.tokens;
    const bool raster = m.layout == MergeProjector::Layout::raster;
    const auto merged = raster ? count * g.in : 0;
    im.project.reserve((merged + count * (first.n + second.n)) * 4);
    im.scratch.reserve(count * (first.n + std::max(first.k, second.n)) * sizeof(float));
    im.reserve_host(count * second.n);
    const float* input = im.hidden + std::size_t{m.row_offset} * h.width;
    if (raster) {
        cv::unshuffle(input, im.project.f(), height, width, h.width, m.ratio, m.row_major, g.mw, merged, im.stream);
        ck(cudaGetLastError(), "unshuffle");
        input = im.project.f();
    }
    float* mid = im.project.f() + merged;
    float* output = mid + count * first.n;
    im.gemm(first, input, g.tokens, mid, first.n, false);
    cv::project_activation(mid, count * first.n, static_cast<unsigned>(m.act), im.stream);
    ck(cudaGetLastError(), "project activation");
    im.gemm(second, mid, g.tokens, output, second.n, false);
    im.copy_out(rows, output, count * second.n);
}

}  // namespace strix::vision
