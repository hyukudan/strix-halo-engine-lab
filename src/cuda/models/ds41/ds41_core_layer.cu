// deepseek41 CUDA layer core: device weights of a layer range and the core part of every plan op (cuda_ds41_layer_core.hpp).

#include "strix/cuda/ds41_layer_core.hpp"
#include "strix/head_argmax.hpp"
#include "strix/cuda/core/dense.hpp"
#include "strix/cuda/core/screened_q8.hpp"

#include "ds41_cuda_common.cuh"

#include <chrono>
#include <cmath>
#include <cstring>

namespace strix::ds41::cuda {
namespace {

using detail::require;

// With an onfly mode: the nvfp4-a8-v1 image of the staged Q8_0 rows (one tensor scale per source tensor).
struct OnflyTarget {
    DenseOnfly mode = DenseOnfly::off;
    Nvfp4DenseBuffer* image = nullptr;
    float* scratch = nullptr;
    LayerCore::OnflyStats* stats = nullptr;
};

// Concatenated Q8_0 tensors (row-wise) streamed into a reused scratch buffer and repacked into the tiled form
// (not with DenseOnfly::free) and / or converted into the onfly image.
void tile_tensors(TensorFile& f, const std::vector<std::string>& names, std::uint32_t width, Q8TiledBuffer& out,
                  DeviceBuffer<std::uint8_t>& scratch, cudaEvent_t repack_done, bool& scratch_busy, cudaStream_t s,
                  const OnflyTarget& onfly = {}) {
    std::size_t total = 0;
    for (const auto& n : names) total += f.tensor(n).byte_size;
    if (total > scratch.size()) {
        if (scratch_busy) {
            STRIX_CUDA_CHECK(cudaStreamSynchronize(s));
            scratch_busy = false;
        }
        scratch.resize(total);
    } else if (scratch_busy) {
        f.wait_for_consumer(repack_done);
    }
    f.upload_concat(names, scratch.get(), s);
    const bool convert = onfly.mode != DenseOnfly::off && onfly.image != nullptr;
    if (!convert || onfly.mode != DenseOnfly::free)
        out.repack(scratch.get(), static_cast<std::uint32_t>(total / q8_0_row_bytes(width)), width, s);
    if (convert) {
        std::vector<std::uint32_t> rows;
        for (const auto& n : names) {
            const auto& t = f.tensor(n);
            require(t.byte_size % q8_0_row_bytes(width) == 0U, "onfly source rows");
            rows.push_back(static_cast<std::uint32_t>(t.byte_size / q8_0_row_bytes(width)));
        }
        onfly.image->convert(scratch.get(), rows, width, onfly.scratch, s);  // synchronises s (reads each tensor's amax)
        if (onfly.stats) {
            onfly.stats->tensors += static_cast<std::uint32_t>(names.size());
            onfly.stats->source_bytes += total;
            onfly.stats->image_bytes += onfly.image->bytes();
        }
    }
    STRIX_CUDA_CHECK(cudaEventRecord(repack_done, s));
    scratch_busy = true;
}

}  // namespace

LayerCoreGeometry LayerCoreGeometry::from(const deepseek41::Config& c) {
    LayerCoreGeometry g;
    g.hidden = c.hidden_size;
    g.q_lora = c.q_lora_rank;
    g.q_out = c.num_attention_heads * c.head_dim;
    g.head_dim = c.head_dim;
    g.o_groups = c.o_groups;
    g.o_lora = c.o_lora_rank;
    g.experts = c.n_routed_experts;
    g.top_k = c.num_experts_per_tok;
    g.inter = c.moe_intermediate_size;
    g.vocab = c.vocab_size;
    g.hc_iters = c.hc_sinkhorn_iters;
    g.engram_cols = (c.engram_max_ngram_size - 1U) * c.engram_n_heads;
    g.hc_eps = static_cast<float>(c.hc_eps);
    g.route_scale = static_cast<float>(c.routed_scaling_factor);
    g.swiglu_limit = static_cast<float>(c.swiglu_limit);
    return g;
}

void LayerCoreBuffers::reserve_step_storage(const LayerCoreGeometry& g, bool head, bool share, std::uint32_t logit_rows) {
    std::size_t split = 0;
    for (const auto count : {g.q_lora + g.head_dim, g.q_out, g.o_groups * g.o_lora, g.hidden, 2U * g.inter}) {
        const auto parts = ::strix::cuda::core::dense::q8_auto_split(count);
        if (parts > 1U) split = std::max(split, q8_0_a8_split_scratch_floats(count, rows, parts));
    }
    const auto output = head ? std::size_t{logit_rows ? logit_rows : rows} * g.vocab : 0U;
    shared_storage = share && head;
    const auto raw = std::size_t{rows} * g.top_k * g.hidden;
    split_scratch.resize(shared_storage ? 0U : split);
    logits.resize(shared_storage ? std::max({split, output, raw}) : output);
}

LayerCore::LayerCore(TensorFile& f, std::uint32_t first, std::uint32_t end, bool embed, bool head, std::uint32_t max_rows,
                     cudaStream_t s, bool share_step_storage, DenseOnfly onfly, std::uint32_t compact_rows, bool external_prompt_stream)
    : g_(LayerCoreGeometry::from(f.config())), first_(first), end_(end), rows_(max_rows), max_rows_(max_rows), onfly_(onfly) {
    require(first < end && max_rows > 0, "layer core range");
    const auto cfg = f.config();
    DeviceBuffer<std::uint8_t> tile_scratch;
    cudaEvent_t repack_done = nullptr;
    STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&repack_done, cudaEventDisableTiming));
    struct EventGuard {
        cudaEvent_t ev;
        ~EventGuard() {
            if (ev != nullptr) (void)cudaEventDestroy(ev);
        }
    } repack_guard{repack_done};
    struct StagingGuard {
        TensorFile& file;
        cudaStream_t stream;
        ~StagingGuard() {
            (void)cudaStreamSynchronize(stream);
            file.release_staging();
        }
    } staging_guard{f, s};
    bool scratch_busy = false;
    DeviceBuffer<float> onfly_scratch(onfly != DenseOnfly::off ? 1U : 0U);
    const auto onfly_t0 = std::chrono::steady_clock::now();
    const auto target = [&](Nvfp4DenseBuffer& image) {
        return OnflyTarget{onfly, &image, onfly_scratch.get(), &onfly_stats_};
    };
    for (std::uint32_t l = first; l < end; ++l) {
        auto w = std::make_unique<LayerCoreWeights>();
        const std::string p = "blk." + std::to_string(l) + ".";
        w->layer = l;
        w->attn_norm = f.device_f32_async(p + "attn_norm.weight");
        w->q_a_norm = f.device_f32_async(p + "attn_q_a_norm.weight");
        w->ffn_norm = f.device_f32_async(p + "ffn_norm.weight");
        w->hc_attn_fn = f.device_f16_async(p + "hc_attn_fn.weight");
        w->hc_attn_base = f.device_f32_async(p + "hc_attn_base.weight");
        w->hc_attn_scale = f.device_f32_async(p + "hc_attn_scale.weight");
        w->hc_ffn_fn = f.device_f16_async(p + "hc_ffn_fn.weight");
        w->hc_ffn_base = f.device_f32_async(p + "hc_ffn_base.weight");
        w->hc_ffn_scale = f.device_f32_async(p + "hc_ffn_scale.weight");
        const auto router = p + "ffn_gate_inp.weight";
        if (!f.try_band(router, g_.experts, g_.hidden, w->router_band, w->router_pitch))
            w->router = f.device_f32_async(router);
        w->bias = f.device_f32_async(p + "exp_probs_b.bias");
        w->bias_image = f.device_f32_async(p + "exp_probs_b_vl.bias");
        for (const auto e : cfg.engram_layer_ids)
            if (e == l) w->engram = true;
        if (w->engram) {
            w->engram_kv = f.device_f16_async(p + "engram_kv.weight");
            w->engram_q_norm = f.device_f32_async(p + "engram_q_norm.weight");
            w->engram_k_norm = f.device_f32_async(p + "engram_k_norm.weight");
        }
        tile_tensors(f, {p + "attn_q_a.weight", p + "attn_kv.weight"}, g_.hidden, w->qa_kv, tile_scratch, repack_done, scratch_busy, s,
                     target(w->qa_kv4));
        tile_tensors(f, {p + "attn_q_b.weight"}, g_.q_lora, w->q_b, tile_scratch, repack_done, scratch_busy, s, target(w->q_b4));
        tile_tensors(f, {p + "attn_output_a.weight"}, g_.q_out / g_.o_groups, w->o_a, tile_scratch, repack_done, scratch_busy, s,
                     target(w->o_a4));
        tile_tensors(f, {p + "attn_output_b.weight"}, g_.o_groups * g_.o_lora, w->o_b, tile_scratch, repack_done, scratch_busy, s,
                     target(w->o_b4));
        tile_tensors(f, {p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"}, g_.hidden, w->gate_up, tile_scratch, repack_done,
                     scratch_busy, s, target(w->gate_up4));
        tile_tensors(f, {p + "ffn_down_shexp.weight"}, g_.inter, w->down, tile_scratch, repack_done, scratch_busy, s, target(w->down4));
        layers_.push_back(std::move(w));
    }
    if (embed) embed_table_ = f.device_f16_async("token_embd.weight");
    if (head) {
        output_norm_ = f.device_f32_async("output_norm.weight");
        tile_tensors(f, {"output.weight"}, g_.hidden, output_, tile_scratch, repack_done, scratch_busy, s);
        has_head_ = true;
    }
    f.order_uploads(s);
    STRIX_CUDA_CHECK(cudaStreamSynchronize(s));
    if (onfly != DenseOnfly::off)
        onfly_stats_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - onfly_t0).count();
    tile_scratch = {};
    f.release_staging();
    // buffers
    const auto before = device_buffer_bytes().load();
    const std::size_t R = max_rows, H = g_.hidden;
    b_.rows = max_rows;
    attention_rows_ = compact_rows ? std::min(max_rows, std::max(1024U, compact_rows)) : max_rows;
    const auto tile = attention_rows_;
    b_.stream.resize((external_prompt_stream ? compact_rows : R) * 4U * H);
    b_.pre_carry.resize(R * 4U);
    b_.mix_attn.resize(R * 24U);
    b_.mix_ffn.resize(R * 24U);
    b_.x.resize(R * H);
    if (!compact_rows) b_.xcol.resize(R * H);  // only used by LayerCore taps
    b_.qkv_stride = g_.q_lora + g_.head_dim;
    b_.kv_offset = g_.q_lora;
    b_.qkv.resize(std::size_t{tile} * b_.qkv_stride);
    b_.qr.resize(std::size_t{tile} * g_.q_lora);
    // NVFP4 has no split-K scratch. Q and O can occupy the later
    // contribution buffer until attention joins, before the routed site.
    if (!compact_rows || !share_step_storage || !head || onfly != DenseOnfly::free ||
        2ULL * tile * g_.q_out > R * g_.top_k * H) {
        b_.q.resize(std::size_t{tile} * g_.q_out);
        b_.o.resize(std::size_t{tile} * g_.q_out);
    }
    b_.o_low.resize(std::size_t{tile} * g_.o_groups * g_.o_lora);
    if (!compact_rows) b_.y.resize(R * H);
    b_.shared.resize(R * H);
    b_.route_w.resize(R * g_.top_k);
    b_.route_ids.resize(R * g_.top_k);
    b_.scores.resize(R * g_.experts);
    b_.tokens.resize(R);
    b_.engram_rows.resize(std::size_t{tile} * g_.engram_cols * 264U);
    b_.xa.resize(max_rows, g_.hidden);
    b_.qa.resize(tile, g_.q_lora);
    b_.oa.resize(tile, g_.q_out);
    b_.la.resize(tile, g_.o_groups * g_.o_lora);
    b_.reserve_step_storage(g_, head, share_step_storage, compact_rows ? compact_rows : max_rows);
    b_.workspace.resize(std::max({hc_mix_workspace_bytes(max_rows, g_.hidden), shared_expert_workspace_bytes(onfly == DenseOnfly::free ? tile : max_rows, g_.inter),
                                  engram_workspace_bytes(tile, g_.engram_cols, g_.hidden)}));
    if (head) {
        // [R] candidates, then the shared head pick's chunk workspace (12-byte words, the same size as a candidate)
        b_.candidates.resize(R + strix::head_argmax::workspace_bytes(static_cast<std::uint32_t>(R)) / sizeof(ArgmaxCandidate));
    }
    b_.working_bytes = device_buffer_bytes() - before;
}

void LayerCore::set_rows(std::uint32_t rows) {
    require(rows > 0 && rows <= max_rows_, "layer core rows");
    rows_ = rows;
}

std::string LayerCore::label(const char* op, std::uint32_t layer, const char* site, const char* buffer) const {
    std::string s = op;
    if (layer != 0xffffffffU) s += "@" + std::to_string(layer);
    if (site && *site) s += std::string("/") + site;
    return s + ":" + buffer;
}

void LayerCore::tap(const std::string& lbl, const float* p, std::uint32_t count, std::uint32_t stride) const {
    if (tap_) tap_(lbl, p, rows_, count, stride ? stride : count);
}

void LayerCore::embed(const std::uint32_t* host_tokens, cudaStream_t s) {
    require(embed_table_ != nullptr, "layer core without the embedding");
    STRIX_CUDA_CHECK(cudaMemcpyAsync(b_.tokens.get(), host_tokens, rows_ * 4U, cudaMemcpyHostToDevice, s));
    enqueue_embed({{embed_table_, g_.vocab, g_.hidden}, b_.tokens.get(), rows_, b_.stream.get(), b_.pre_carry.get()}, s);
    tap(label("embed", 0xffffffffU, "", "stream"), b_.stream.get(), 4U * g_.hidden);
    tap(label("embed", 0xffffffffU, "", "pre_carry"), b_.pre_carry.get(), 4U);
}

void LayerCore::attn_input(std::uint32_t layer, const std::uint8_t* host_rows, cudaStream_t s) {
    const auto& w = weights(layer);
    if (w.engram) {
        require(host_rows != nullptr, "Engram layer without rows");
        STRIX_CUDA_CHECK(
            cudaMemcpyAsync(b_.engram_rows.get(), host_rows, std::size_t{rows_} * g_.engram_cols * 264U, cudaMemcpyHostToDevice, s));
        EngramView e;
        e.row_bytes = b_.engram_rows.get();
        e.rows = rows_;
        e.cols = g_.engram_cols;
        e.hidden = g_.hidden;
        e.kv = {w.engram_kv, 5U * g_.hidden, g_.engram_cols * 256U};
        e.q_norm = w.engram_q_norm;
        e.k_norm = w.engram_k_norm;
        e.stream = b_.stream.get();
        e.workspace = b_.workspace.get();
        enqueue_engram(e, s);
        tap(label("engram", layer, "", "stream"), b_.stream.get(), 4U * g_.hidden);
    }
    HcMixView m;
    m.stream = b_.stream.get();
    m.rows = rows_;
    m.hidden = g_.hidden;
    m.fn = w.hc_attn_fn;
    m.base = w.hc_attn_base;
    m.scale = w.hc_attn_scale;
    m.iters = g_.hc_iters;
    m.hc_eps = g_.hc_eps;
    m.mixes = b_.mix_attn.get();
    m.partial = reinterpret_cast<float*>(b_.workspace.get());
    if (!fuse_hc_) enqueue_hc_mixes(m, s);
    NormView n;
    n.hc_stream = b_.stream.get();
    n.pre = b_.pre_carry.get();
    n.pre_stride = 4;
    n.weight = w.attn_norm;
    n.rows = rows_;
    n.n = g_.hidden;
    n.out = b_.x.get();
    n.collapsed = tap_ ? b_.xcol.get() : nullptr;
    n.a8 = b_.xa.view();
    n.a8.rows = rows_;
    if (fuse_hc_) enqueue_hc_mixes_norm(m, n, s);
    else enqueue_norm(n, s);
    tap(label("hc_mix", layer, "attn", "mix_attn"), b_.mix_attn.get(), 24U);
    tap(label("hc_pre", layer, "attn", "x"), b_.xcol.get(), g_.hidden);
    tap(label("rms_norm", layer, "attn", "x"), b_.x.get(), g_.hidden);
}

void LayerCore::attn_q(std::uint32_t layer, cudaStream_t s) {
    const auto& w = weights(layer);
    Q8A8View v;
    v.tiled = w.qa_kv.view();
    v.count = b_.qkv_stride;
    v.x = b_.xa.view();
    v.x.rows = rows_;
    v.out = b_.qkv.get();
    v.split_scratch = b_.split_storage().get();
    v.split_scratch_floats = b_.split_storage().size();
    enqueue_q8_0_a8(v, s);
    tap(label("q_a", layer, "", "qr"), b_.qkv.get(), g_.q_lora, b_.qkv_stride);
    NormView n;
    n.x = b_.qkv.get();
    n.x_stride = b_.qkv_stride;
    n.weight = w.q_a_norm;
    n.rows = rows_;
    n.n = g_.q_lora;
    n.out = b_.qr.get();
    n.a8 = b_.qa.view();
    n.a8.rows = rows_;
    enqueue_norm(n, s);
    tap(label("rms_norm", layer, "q", "qr"), b_.qr.get(), g_.q_lora);
    Q8A8View qb;
    qb.tiled = w.q_b.view();
    qb.count = g_.q_out;
    qb.x = b_.qa.view();
    qb.x.rows = rows_;
    qb.out = b_.q.get();
    qb.split_scratch = b_.split_storage().get();
    qb.split_scratch_floats = b_.split_storage().size();
    enqueue_q8_0_a8(qb, s);
    tap(label("q_b", layer, "", "q"), b_.q.get(), g_.q_out);
    tap(label("kv", layer, "", "kvrow"), b_.qkv.get() + b_.kv_offset, g_.head_dim, b_.qkv_stride);
}

void LayerCore::attn_output(std::uint32_t layer, cudaStream_t s) {
    const auto& w = weights(layer);
    const std::uint32_t ol = g_.o_groups * g_.o_lora, half = ol / 2U;
    auto oa = b_.oa.view();
    oa.rows = rows_;
    enqueue_quantize_a8({b_.o.get(), rows_, g_.q_out, 0, oa}, s);
    Q8A8View a;
    a.tiled = w.o_a.view();
    a.count = ol;
    a.per_group = g_.o_lora;
    a.width = g_.q_out / g_.o_groups;
    a.x = oa;
    a.out = b_.o_low.get();
    a.split_scratch = b_.split_storage().get();
    a.split_scratch_floats = b_.split_storage().size();
    enqueue_q8_0_a8(a, s);
    tap(label("o_a", layer, "", "o_low"), b_.o_low.get(), ol);
    auto la = b_.la.view();
    la.rows = rows_;
    enqueue_quantize_a8({b_.o_low.get(), rows_, ol, 0, la}, s);
    for (std::uint32_t h = 0; h < 2U; ++h) {
        Q8A8View v;
        v.tiled = w.o_b.view();
        v.count = g_.hidden;
        v.k_offset = h * half;
        v.width = half;
        v.x = {la.codes + h * half, la.deltas + h * half / 32U, la.sums + h * half / 32U, rows_, half, ol};
        v.out = b_.y.get();
        v.accumulate = h > 0;
        v.split_scratch = b_.split_storage().get();
        v.split_scratch_floats = b_.split_storage().size();
        enqueue_q8_0_a8(v, s);
    }
    tap(label("o_b", layer, "", "y"), b_.y.get(), g_.hidden);
    enqueue_hc_expand({b_.y.get(), 0, b_.stream.get(), b_.mix_attn.get(), rows_, g_.hidden, b_.stream.get()}, s);
    tap(label("hc_post", layer, "attn", "stream"), b_.stream.get(), 4U * g_.hidden);
}

void LayerCore::ffn_input(std::uint32_t layer, cudaStream_t s) {
    const auto& w = weights(layer);
    HcMixView m;
    m.stream = b_.stream.get();
    m.rows = rows_;
    m.hidden = g_.hidden;
    m.fn = w.hc_ffn_fn;
    m.base = w.hc_ffn_base;
    m.scale = w.hc_ffn_scale;
    m.iters = g_.hc_iters;
    m.hc_eps = g_.hc_eps;
    m.mixes = b_.mix_ffn.get();
    m.partial = reinterpret_cast<float*>(b_.workspace.get());
    if (!fuse_hc_) enqueue_hc_mixes(m, s);
    NormView n;
    n.hc_stream = b_.stream.get();
    n.pre = b_.mix_attn.get();
    n.pre_stride = 24;
    n.weight = w.ffn_norm;
    n.rows = rows_;
    n.n = g_.hidden;
    n.out = b_.x.get();
    n.collapsed = tap_ ? b_.xcol.get() : nullptr;
    n.a8 = b_.xa.view();
    n.a8.rows = rows_;
    if (fuse_hc_) enqueue_hc_mixes_norm(m, n, s);
    else enqueue_norm(n, s);
    tap(label("hc_mix", layer, "ffn", "mix_ffn"), b_.mix_ffn.get(), 24U);
    tap(label("hc_pre", layer, "ffn", "x"), b_.xcol.get(), g_.hidden);
    tap(label("rms_norm", layer, "ffn", "x"), b_.x.get(), g_.hidden);
}

void LayerCore::ffn_core(std::uint32_t layer, cudaStream_t s) {
    const auto& w = weights(layer);
    RouterView r;
    r.x = b_.x.get();
    r.rows = rows_;
    r.weight = {w.router, g_.experts, g_.hidden};
    r.band = w.router_band.get();
    r.pitch = w.router_pitch;
    r.bias = w.bias;
    r.bias_image = w.bias_image;
    r.top_k = g_.top_k;
    r.route_scale = g_.route_scale;
    r.scores = b_.scores.get();
    r.ids = b_.route_ids.get();
    r.weights = b_.route_w.get();
    enqueue_router(r, s);
    tap(label("router", layer, "", "route_ids"), reinterpret_cast<const float*>(b_.route_ids.get()), g_.top_k);
    tap(label("router", layer, "", "route_w"), b_.route_w.get(), g_.top_k);
    SharedExpertView e;
    e.gate_up_tiled = w.gate_up.view();
    e.down_tiled = w.down.view();
    e.limit = g_.swiglu_limit;
    e.x = b_.xa.view();
    e.x.rows = rows_;
    e.out = b_.shared.get();
    e.workspace = b_.workspace.get();
    if (fuse_shared_ && rows_ <= 8U) enqueue_shared_expert_fused(e, s);
    else enqueue_shared_expert(e, s);
    tap(label("shared_expert", layer, "", "shared"), b_.shared.get(), g_.hidden);
}

void LayerCore::ffn_output(std::uint32_t layer, cudaStream_t s) {
    enqueue_hc_expand({b_.y.get(), 0, b_.stream.get(), b_.mix_ffn.get(), rows_, g_.hidden, b_.stream.get(),
                       fuse_hc_ ? b_.pre_carry.get() : nullptr}, s);
    // the next attention input collapses with this site's pre (pre_carry = mix_ffn[0..4))
    if (!fuse_hc_) STRIX_CUDA_CHECK(cudaMemcpy2DAsync(b_.pre_carry.get(), 4U * sizeof(float), b_.mix_ffn.get(), 24U * sizeof(float), 4U * sizeof(float),
                                       rows_, cudaMemcpyDeviceToDevice, s));
    tap(label("hc_post", layer, "ffn", "stream"), b_.stream.get(), 4U * g_.hidden);
    tap(label("hc_post", layer, "ffn", "pre_carry"), b_.pre_carry.get(), 4U);
}

void LayerCore::prepare_screen(cudaStream_t s) {
    const auto bytes = ::strix::cuda::core::screened_q8::bytes(head_tiled());
    if (!bytes) return;
    screen_.resize(bytes);
    ::strix::cuda::core::screened_q8::prepare(head_tiled(), screen_.get(), s);
    STRIX_CUDA_CHECK(cudaGetLastError());
}

void LayerCore::head(cudaStream_t s, bool last_only, const float* stream, bool screen) {
    require(has_head_, "layer core without the head");
    // Compact the head outputs at row zero. The layer state still spans the full tile.
    const std::uint32_t count = last_only ? 1U : rows_;
    require(std::size_t{count} * g_.vocab <= b_.logits.size(), "head exceeds compact logit storage");
    const std::size_t first = rows_ - count;
    NormView n;
    n.hc_stream = (stream ? stream : b_.stream.get()) + first * 4U * g_.hidden;
    n.pre = b_.pre_carry.get() + first * 4U;
    n.pre_stride = 4;
    n.weight = output_norm_;
    n.rows = count;
    n.n = g_.hidden;
    n.a8 = b_.xa.view();
    n.a8.rows = count;
    enqueue_norm(n, s);
    Q8A8View v;
    v.tiled = output_.view();
    v.count = g_.vocab;
    v.x = b_.xa.view();
    v.x.rows = count;
    v.out = b_.logits.get();
    if (screen && screen_.get() && !tap_) {
        ::strix::cuda::core::screened_q8::enqueue(v.tiled, v.x, screen_.get(), v.out, s);
        STRIX_CUDA_CHECK(cudaGetLastError());
    } else {
        enqueue_q8_0_a8(v, s);
    }
    if (tap_) tap_(label("head", 0xffffffffU, "", "logits"), b_.logits.get(), count, g_.vocab, g_.vocab);
    enqueue_argmax({b_.logits.get(), count, g_.vocab, 0, 0, b_.candidates.get(), b_.candidates.get() + max_rows_}, s);
    if (tap_) tap_(label("argmax", 0xffffffffU, "", "token"), reinterpret_cast<const float*>(b_.candidates.get()), count, 3U, 3U);
}

}  // namespace strix::ds41::cuda
