#include "strix/tinyasr/transducer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strix::tinyasr {

// ---------------------------------------------------------------------------
// Scalar activations & norms
// ---------------------------------------------------------------------------

float silu(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return x / (1.0f + e);
    }
    const float e = std::exp(x);
    return x * e / (1.0f + e);
}

float swor(float x) noexcept {
    // Zipformer2 SwooshR: softplus(x - 1) - 0.08 * x - 0.313261687
    const float z = x - 1.0f;
    const float sp = (z > 20.0f) ? z : ((z < -20.0f) ? std::exp(z) : std::log1p(std::exp(z)));
    return sp - 0.08f * x - 0.313261687f;
}

namespace {

inline float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

void softmax_inplace(float* x, int64_t n) noexcept {
    if (n <= 0) return;
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) {
        mx = std::max(mx, x[i]);
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

void conv2d_nchw_forward(
    const float* x, // [in_ch, H, W]
    int32_t H,
    int32_t W,
    const Conv2dWeights& w,
    std::vector<float>& out,
    int32_t& out_H,
    int32_t& out_W) {
    out_H = (H + 2 * w.pad_h - w.kh) / w.stride_h + 1;
    out_W = (W + 2 * w.pad_w - w.kw) / w.stride_w + 1;
    if (out_H < 0) out_H = 0;
    if (out_W < 0) out_W = 0;
    out.assign(static_cast<size_t>(w.out_ch * out_H * out_W), 0.0f);

    for (int32_t oc = 0; oc < w.out_ch; ++oc) {
        const float b = w.bias.empty() ? 0.0f : w.bias[static_cast<size_t>(oc)];
        for (int32_t oh = 0; oh < out_H; ++oh) {
            const int32_t ih0 = oh * w.stride_h - w.pad_h;
            for (int32_t ow = 0; ow < out_W; ++ow) {
                const int32_t iw0 = ow * w.stride_w - w.pad_w;
                float acc = b;
                for (int32_t ic = 0; ic < w.in_ch; ++ic) {
                    const float* x_c = x + static_cast<size_t>(ic * H * W);
                    const float* w_oc_ic = w.weight.data() + static_cast<size_t>((oc * w.in_ch + ic) * w.kh * w.kw);
                    for (int32_t kh = 0; kh < w.kh; ++kh) {
                        const int32_t ih = ih0 + kh;
                        if (ih < 0 || ih >= H) continue;
                        const float* x_row = x_c + static_cast<size_t>(ih * W);
                        const float* w_row = w_oc_ic + static_cast<size_t>(kh * w.kw);
                        for (int32_t kw = 0; kw < w.kw; ++kw) {
                            const int32_t iw = iw0 + kw;
                            if (iw < 0 || iw >= W) continue;
                            acc += x_row[iw] * w_row[kw];
                        }
                    }
                }
                out[static_cast<size_t>((oc * out_H + oh) * out_W + ow)] = swor(acc);
            }
        }
    }
}

void subsampling_forward(
    const SubsamplingWeights& sub,
    const float* mel_frames, // [T, F]
    int64_t T,
    int32_t F,
    float eps,
    std::vector<float>& out,
    int64_t& out_T) {
    // Convert [T, F] -> [1, T, F]
    std::vector<float> cur(mel_frames, mel_frames + static_cast<size_t>(T * F));
    int32_t cur_H = static_cast<int32_t>(T);
    int32_t cur_W = F;

    std::vector<float> tmp;
    int32_t h1 = 0, w1 = 0;
    conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.conv0, tmp, h1, w1);
    cur.swap(tmp);
    cur_H = h1;
    cur_W = w1;

    int32_t h2 = 0, w2 = 0;
    conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.conv1, tmp, h2, w2);
    cur.swap(tmp);
    cur_H = h2;
    cur_W = w2;

    int32_t h3 = 0, w3 = 0;
    conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.conv2, tmp, h3, w3);
    cur.swap(tmp);
    cur_H = h3;
    cur_W = w3;

    // Transpose [C, T_sub, F_sub] -> [T_sub, C * F_sub]
    const int32_t C = sub.conv2.out_ch;
    out_T = cur_H;
    const int32_t flat = C * cur_W;
    std::vector<float> flat_buf(static_cast<size_t>(out_T * flat), 0.0f);
    for (int32_t t = 0; t < cur_H; ++t) {
        float* dst = flat_buf.data() + static_cast<size_t>(t * flat);
        for (int32_t c = 0; c < C; ++c) {
            const float* src = cur.data() + static_cast<size_t>((c * cur_H + t) * cur_W);
            std::memcpy(dst + static_cast<size_t>(c * cur_W), src, static_cast<size_t>(cur_W) * sizeof(float));
        }
    }

    out.resize(static_cast<size_t>(out_T * sub.out_proj.out_dim));
    linear_forward(flat_buf.data(), out_T, sub.out_proj, out.data());
    bias_norm_forward(out.data(), out_T, sub.out_proj.out_dim, sub.out_norm, eps, out.data());
}

void downsample_time(
    const float* x,
    int64_t T,
    int32_t D,
    int32_t factor,
    std::vector<float>& out,
    int64_t& out_T) {
    if (factor <= 1 || T == 0) {
        out_T = T;
        out.assign(x, x + static_cast<size_t>(T * D));
        return;
    }
    out_T = (T + factor - 1) / factor;
    out.assign(static_cast<size_t>(out_T * D), 0.0f);
    for (int64_t ot = 0; ot < out_T; ++ot) {
        const int64_t t0 = ot * factor;
        const int64_t t1 = std::min(T, t0 + factor);
        const float inv = 1.0f / static_cast<float>(t1 - t0);
        float* dst = out.data() + static_cast<size_t>(ot * D);
        for (int64_t t = t0; t < t1; ++t) {
            const float* src = x + static_cast<size_t>(t * D);
            for (int32_t d = 0; d < D; ++d) {
                dst[d] += src[d];
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            dst[d] *= inv;
        }
    }
}

void upsample_time(
    const float* x,
    int64_t in_T,
    int32_t D,
    int32_t factor,
    int64_t target_T,
    std::vector<float>& out) {
    out.assign(static_cast<size_t>(target_T * D), 0.0f);
    if (in_T <= 0 || target_T <= 0) return;
    for (int64_t t = 0; t < target_T; ++t) {
        const int64_t src_t = std::min(in_T - 1, t / std::max(1, factor));
        std::memcpy(
            out.data() + static_cast<size_t>(t * D),
            x + static_cast<size_t>(src_t * D),
            static_cast<size_t>(D) * sizeof(float));
    }
}

void ff_module_forward(
    const float* x_norm,
    int64_t T,
    const LinearWeights& w_in,
    const LinearWeights& w_out,
    std::vector<float>& tmp_hidden,
    std::vector<float>& out) {
    tmp_hidden.resize(static_cast<size_t>(T * w_in.out_dim));
    linear_forward(x_norm, T, w_in, tmp_hidden.data());
    for (float& v : tmp_hidden) {
        v = swor(v);
    }
    out.resize(static_cast<size_t>(T * w_out.out_dim));
    linear_forward(tmp_hidden.data(), T, w_out, out.data());
}

void mhsa_relpos_forward(
    const float* x_norm,
    int64_t T,
    const ZipformerStageConfig& sc,
    const ZipformerLayerWeights& lw,
    LayerCache* cache,
    int64_t max_left_context,
    std::vector<float>& out) {
    const int32_t num_heads = sc.num_heads;
    const int32_t qk_head_dim = sc.attn_dim / num_heads;
    const int32_t v_head_dim = sc.value_dim / num_heads;
    const int32_t pos_head_dim = sc.pos_head_dim;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, qk_head_dim)));

    std::vector<float> q(static_cast<size_t>(T * sc.attn_dim));
    std::vector<float> k_cur(static_cast<size_t>(T * sc.attn_dim));
    std::vector<float> v_cur(static_cast<size_t>(T * sc.value_dim));
    std::vector<float> pos_bias_proj(static_cast<size_t>(T * num_heads * pos_head_dim));

    linear_forward(x_norm, T, lw.attn_q_proj, q.data());
    linear_forward(x_norm, T, lw.attn_k_proj, k_cur.data());
    linear_forward(x_norm, T, lw.attn_v_proj, v_cur.data());
    linear_forward(x_norm, T, lw.attn_pos_proj, pos_bias_proj.data());

    const int64_t cached_T = (cache != nullptr) ? static_cast<int64_t>(cache->attn_k.size()) / sc.attn_dim : 0;
    const int64_t kv_T = cached_T + T;

    std::vector<float> k_all(static_cast<size_t>(kv_T * sc.attn_dim));
    std::vector<float> v_all(static_cast<size_t>(kv_T * sc.value_dim));
    if (cached_T > 0) {
        std::memcpy(k_all.data(), cache->attn_k.data(), cache->attn_k.size() * sizeof(float));
        std::memcpy(v_all.data(), cache->attn_v.data(), cache->attn_v.size() * sizeof(float));
    }
    std::memcpy(k_all.data() + static_cast<size_t>(cached_T * sc.attn_dim), k_cur.data(), k_cur.size() * sizeof(float));
    std::memcpy(v_all.data() + static_cast<size_t>(cached_T * sc.value_dim), v_cur.data(), v_cur.size() * sizeof(float));

    std::vector<float> ctx(static_cast<size_t>(T * sc.value_dim), 0.0f);
    std::vector<float> scores(static_cast<size_t>(kv_T), 0.0f);

    for (int32_t h = 0; h < num_heads; ++h) {
        const int32_t qk_off = h * qk_head_dim;
        const int32_t v_off = h * v_head_dim;
        const int32_t p_off = h * pos_head_dim;

        for (int64_t t = 0; t < T; ++t) {
            const float* qt = q.data() + static_cast<size_t>(t * sc.attn_dim + qk_off);
            const float* pt = pos_bias_proj.data() + static_cast<size_t>(t * num_heads * pos_head_dim + p_off);
            const int64_t q_abs = cached_T + t;

            for (int64_t s = 0; s < kv_T; ++s) {
                const float* ks = k_all.data() + static_cast<size_t>(s * sc.attn_dim + qk_off);
                float dot = 0.0f;
                for (int32_t d = 0; d < qk_head_dim; ++d) {
                    dot += qt[d] * ks[d];
                }
                // Relative positional bias term using learned pos projection + bounded sinusoidal offset
                const float rel = static_cast<float>(q_abs - s);
                float pos_score = 0.0f;
                for (int32_t pd = 0; pd < pos_head_dim; ++pd) {
                    const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(pd) / std::max(1, pos_head_dim));
                    const float pe = (pd % 2 == 0) ? std::sin(rel * freq) : std::cos(rel * freq);
                    pos_score += pt[pd] * pe;
                }
                scores[static_cast<size_t>(s)] = dot * attn_scale + pos_score * (1.0f / std::sqrt(static_cast<float>(std::max(1, pos_head_dim))));
            }

            softmax_inplace(scores.data(), kv_T);

            float* ct = ctx.data() + static_cast<size_t>(t * sc.value_dim + v_off);
            for (int64_t s = 0; s < kv_T; ++s) {
                const float w_s = scores[static_cast<size_t>(s)];
                const float* vs = v_all.data() + static_cast<size_t>(s * sc.value_dim + v_off);
                for (int32_t d = 0; d < v_head_dim; ++d) {
                    ct[d] += w_s * vs[d];
                }
            }
        }
    }

    out.resize(static_cast<size_t>(T * lw.attn_out_proj.out_dim));
    linear_forward(ctx.data(), T, lw.attn_out_proj, out.data());

    if (cache != nullptr) {
        const int64_t keep_T = (max_left_context > 0) ? std::min(kv_T, max_left_context) : kv_T;
        const int64_t drop_T = kv_T - keep_T;
        cache->attn_k.assign(
            k_all.begin() + static_cast<ptrdiff_t>(drop_T * sc.attn_dim),
            k_all.end());
        cache->attn_v.assign(
            v_all.begin() + static_cast<ptrdiff_t>(drop_T * sc.value_dim),
            v_all.end());
        cache->processed_frames += T;
    }
}

void conv_module_forward(
    const float* x_norm,
    int64_t T,
    int32_t D,
    const ZipformerLayerWeights& lw,
    LayerCache* cache,
    std::vector<float>& out) {
    // 1) Pointwise in_proj -> GLU
    std::vector<float> glu_in(static_cast<size_t>(T * 2 * D));
    linear_forward(x_norm, T, lw.conv_in_proj, glu_in.data());

    std::vector<float> gated(static_cast<size_t>(T * D));
    for (int64_t t = 0; t < T; ++t) {
        const float* src = glu_in.data() + static_cast<size_t>(t * 2 * D);
        float* dst = gated.data() + static_cast<size_t>(t * D);
        for (int32_t d = 0; d < D; ++d) {
            dst[d] = src[d] * sigmoid(src[D + d]);
        }
    }

    // 2) Depthwise 1D causal conv (left-context carried in cache->conv_state)
    const int32_t K = lw.conv_depthwise.kernel;
    const int64_t pad = std::max(0, K - 1);
    std::vector<float> padded(static_cast<size_t>((pad + T) * D), 0.0f);
    if (cache != nullptr && cache->conv_state.size() == static_cast<size_t>(pad * D)) {
        std::memcpy(padded.data(), cache->conv_state.data(), cache->conv_state.size() * sizeof(float));
    }
    std::memcpy(padded.data() + static_cast<size_t>(pad * D), gated.data(), gated.size() * sizeof(float));

    std::vector<float> conv_out(static_cast<size_t>(T * D), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        float* dst = conv_out.data() + static_cast<size_t>(t * D);
        for (int32_t d = 0; d < D; ++d) {
            float acc = lw.conv_depthwise.bias.empty() ? 0.0f : lw.conv_depthwise.bias[static_cast<size_t>(d)];
            const float* w_d = lw.conv_depthwise.weight.data() + static_cast<size_t>(d * K);
            for (int32_t k = 0; k < K; ++k) {
                acc += padded[static_cast<size_t>((t + k) * D + d)] * w_d[k];
            }
            dst[d] = swor(acc);
        }
    }

    if (cache != nullptr && pad > 0) {
        cache->conv_state.assign(
            padded.end() - static_cast<ptrdiff_t>(pad * D),
            padded.end());
    }

    // 3) Pointwise out_proj
    out.resize(static_cast<size_t>(T * D));
    linear_forward(conv_out.data(), T, lw.conv_out_proj, out.data());
}

} // namespace

// ---------------------------------------------------------------------------
// Public encoder primitives
// ---------------------------------------------------------------------------

void bias_norm_forward(
    const float* x,
    int64_t rows,
    int32_t dim,
    const BiasNormWeights& w,
    float eps,
    float* out) noexcept {
    const float gain = std::exp(w.log_scale);
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r * dim);
        float* orow = out + static_cast<size_t>(r * dim);
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < dim; ++d) {
            const float diff = xr[d] - (w.bias.empty() ? 0.0f : w.bias[static_cast<size_t>(d)]);
            sum_sq += diff * diff;
        }
        const float rms = std::sqrt(sum_sq / static_cast<float>(std::max(1, dim)) + eps);
        const float scale = gain / rms;
        for (int32_t d = 0; d < dim; ++d) {
            orow[d] = xr[d] * scale;
        }
    }
}

void linear_forward(
    const float* x,
    int64_t rows,
    const LinearWeights& w,
    float* out) noexcept {
    const int32_t in_d = w.in_dim;
    const int32_t out_d = w.out_dim;
    const bool has_bias = !w.bias.empty();
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r * in_d);
        float* orow = out + static_cast<size_t>(r * out_d);
        for (int32_t o = 0; o < out_d; ++o) {
            const float* wr = w.weight.data() + static_cast<size_t>(o * in_d);
            float acc = has_bias ? w.bias[static_cast<size_t>(o)] : 0.0f;
            for (int32_t i = 0; i < in_d; ++i) {
                acc += xr[i] * wr[i];
            }
            orow[o] = acc;
        }
    }
}

void EncoderCache::init(const TinyAsrModelConfig& cfg, int64_t left_context) {
    max_left_context = left_context;
    total_input_frames = 0;
    total_encoder_frames = 0;
    stages.resize(cfg.stages.size());
    for (size_t s = 0; s < cfg.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        stages[s].ds_residual.clear();
        stages[s].layers.resize(static_cast<size_t>(sc.num_layers));
        for (auto& lc : stages[s].layers) {
            lc.attn_k.clear();
            lc.attn_v.clear();
            lc.conv_state.assign(static_cast<size_t>(std::max(0, sc.conv_kernel - 1) * sc.d_model), 0.0f);
            lc.processed_frames = 0;
        }
    }
}

void EncoderCache::reset() {
    total_input_frames = 0;
    total_encoder_frames = 0;
    for (auto& sc : stages) {
        sc.ds_residual.clear();
        for (auto& lc : sc.layers) {
            lc.attn_k.clear();
            lc.attn_v.clear();
            std::fill(lc.conv_state.begin(), lc.conv_state.end(), 0.0f);
            lc.processed_frames = 0;
        }
    }
}

void encoder_forward(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    EncoderCache* cache,
    std::vector<float>& enc_out,
    int64_t& out_frames) {
    enc_out.clear();
    out_frames = 0;
    if (!mel_frames || num_frames <= 0) {
        return;
    }

    const auto& cfg = weights.config;
    std::vector<float> cur;
    int64_t cur_T = 0;
    subsampling_forward(weights.subsampling, mel_frames, num_frames, cfg.num_mel_bins, cfg.norm_eps, cur, cur_T);
    if (cur_T <= 0) {
        return;
    }

    int32_t cur_D = weights.subsampling.out_proj.out_dim;

    for (size_t s = 0; s < weights.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        const auto& sw = weights.stages[s];
        StageCache* st_cache = (cache != nullptr && s < cache->stages.size()) ? &cache->stages[s] : nullptr;

        if (!sw.in_proj.weight.empty()) {
            std::vector<float> proj(static_cast<size_t>(cur_T * sw.in_proj.out_dim));
            linear_forward(cur.data(), cur_T, sw.in_proj, proj.data());
            cur.swap(proj);
            cur_D = sw.in_proj.out_dim;
        }

        const std::vector<float> stage_skip = cur;
        std::vector<float> ds;
        int64_t ds_T = 0;
        downsample_time(cur.data(), cur_T, cur_D, sw.downsample_factor, ds, ds_T);

        std::vector<float> x_norm(static_cast<size_t>(ds_T * cur_D));
        std::vector<float> tmp_ff;
        std::vector<float> mod_out;

        for (size_t l = 0; l < sw.layers.size(); ++l) {
            const auto& lw = sw.layers[l];
            LayerCache* lc = (st_cache != nullptr && l < st_cache->layers.size()) ? &st_cache->layers[l] : nullptr;
            const std::vector<float> x_orig = ds;

            // 1) Macaron FF1
            bias_norm_forward(ds.data(), ds_T, cur_D, lw.norm, cfg.norm_eps, x_norm.data());
            ff_module_forward(x_norm.data(), ds_T, lw.ff1_in, lw.ff1_out, tmp_ff, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += 0.5f * mod_out[i];

            // 2) Multi-head self-attention with relative positional bias
            bias_norm_forward(ds.data(), ds_T, cur_D, lw.norm, cfg.norm_eps, x_norm.data());
            mhsa_relpos_forward(
                x_norm.data(),
                ds_T,
                sc,
                lw,
                lc,
                cache ? cache->max_left_context : 0,
                mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 3) Depthwise ConvModule (streaming left-context aware)
            bias_norm_forward(ds.data(), ds_T, cur_D, lw.norm, cfg.norm_eps, x_norm.data());
            conv_module_forward(x_norm.data(), ds_T, cur_D, lw, lc, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 4) Macaron FF2
            bias_norm_forward(ds.data(), ds_T, cur_D, lw.norm, cfg.norm_eps, x_norm.data());
            ff_module_forward(x_norm.data(), ds_T, lw.ff2_in, lw.ff2_out, tmp_ff, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += 0.5f * mod_out[i];

            // 5) Final BiasNorm + residual bypass scale
            bias_norm_forward(ds.data(), ds_T, cur_D, lw.final_norm, cfg.norm_eps, ds.data());
            const float bs = lw.bypass_scale;
            for (size_t i = 0; i < ds.size(); ++i) {
                ds[i] = x_orig[i] + bs * (ds[i] - x_orig[i]);
            }
        }

        upsample_time(ds.data(), ds_T, cur_D, sw.downsample_factor, cur_T, cur);
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] += stage_skip[i];
        }

        if (!sw.out_proj.weight.empty()) {
            std::vector<float> proj(static_cast<size_t>(cur_T * sw.out_proj.out_dim));
            linear_forward(cur.data(), cur_T, sw.out_proj, proj.data());
            cur.swap(proj);
            cur_D = sw.out_proj.out_dim;
        }
    }

    if (!weights.encoder_out_proj.weight.empty()) {
        std::vector<float> proj(static_cast<size_t>(cur_T * weights.encoder_out_proj.out_dim));
        linear_forward(cur.data(), cur_T, weights.encoder_out_proj, proj.data());
        cur.swap(proj);
    }

    enc_out = std::move(cur);
    out_frames = cur_T;
    if (cache != nullptr) {
        cache->total_input_frames += num_frames;
        cache->total_encoder_frames += out_frames;
    }
}

} // namespace strix::tinyasr
