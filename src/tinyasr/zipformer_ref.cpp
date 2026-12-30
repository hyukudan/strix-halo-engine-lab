#include "strix/tinyasr/transducer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strix::tinyasr {

// ---------------------------------------------------------------------------
// Scalar activations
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
    // Zipformer2 SwooshR: log(1 + exp(x - 1)) - 0.08 * x - 0.313261687
    const float z = x - 1.0f;
    const float sp = (z > 20.0f) ? z : ((z < -20.0f) ? std::exp(z) : std::log1p(std::exp(z)));
    return sp - 0.08f * x - 0.313261687f;
}

float swol(float x) noexcept {
    // Zipformer2 SwooshL: log(1 + exp(x - 4)) - 0.08 * x - 0.035
    const float z = x - 4.0f;
    const float sp = (z > 20.0f) ? z : ((z < -20.0f) ? std::exp(z) : std::log1p(std::exp(z)));
    return sp - 0.08f * x - 0.035f;
}

namespace {

constexpr float kPi = 3.14159265358979323846f;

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
    bool apply_swor,
    bool apply_swol,
    std::vector<float>& out,
    int32_t& out_H,
    int32_t& out_W) {
    out_H = (H + 2 * w.pad_h - w.kh) / w.stride_h + 1;
    out_W = (W + 2 * w.pad_w - w.kw) / w.stride_w + 1;
    if (out_H < 0) out_H = 0;
    if (out_W < 0) out_W = 0;
    out.assign(static_cast<size_t>(w.out_ch * out_H * out_W), 0.0f);

    const int32_t groups = std::max(1, w.groups);
    const int32_t ic_per_g = w.in_ch / groups;
    const int32_t oc_per_g = w.out_ch / groups;

    for (int32_t oc = 0; oc < w.out_ch; ++oc) {
        const int32_t g = oc / oc_per_g;
        const int32_t ic_begin = g * ic_per_g;
        const float b = w.bias.empty() ? 0.0f : w.bias[static_cast<size_t>(oc)];
        for (int32_t oh = 0; oh < out_H; ++oh) {
            const int32_t ih0 = oh * w.stride_h - w.pad_h;
            for (int32_t ow = 0; ow < out_W; ++ow) {
                const int32_t iw0 = ow * w.stride_w - w.pad_w;
                float acc = b;
                for (int32_t icg = 0; icg < ic_per_g; ++icg) {
                    const int32_t ic = ic_begin + icg;
                    const float* x_c = x + static_cast<size_t>(ic * H * W);
                    const float* w_oc_ic = w.weight.data() + static_cast<size_t>((oc * ic_per_g + icg) * w.kh * w.kw);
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
                if (apply_swor) acc = swor(acc);
                else if (apply_swol) acc = swol(acc);
                out[static_cast<size_t>((oc * out_H + oh) * out_W + ow)] = acc;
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
    // [1, T, F]
    std::vector<float> cur(mel_frames, mel_frames + static_cast<size_t>(T * F));
    int32_t cur_H = static_cast<int32_t>(T);
    int32_t cur_W = F;

    std::vector<float> tmp;
    int32_t h1 = 0, w1 = 0;
    conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.conv0, true, false, tmp, h1, w1);
    cur.swap(tmp); cur_H = h1; cur_W = w1;

    int32_t h2 = 0, w2 = 0;
    conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.conv1, true, false, tmp, h2, w2);
    cur.swap(tmp); cur_H = h2; cur_W = w2;

    int32_t h3 = 0, w3 = 0;
    conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.conv2, true, false, tmp, h3, w3);
    cur.swap(tmp); cur_H = h3; cur_W = w3;

    if (cur_H <= 0 || cur_W <= 0) {
        out.clear();
        out_T = 0;
        return;
    }

    // ConvNeXt: bypass + pw2(SwooshL(pw1(dw7x7(x))))
    if (sub.has_convnext) {
        std::vector<float> dw, pw1, pw2;
        int32_t dh = 0, dw_w = 0;
        conv2d_nchw_forward(cur.data(), cur_H, cur_W, sub.convnext.depthwise_conv, false, false, dw, dh, dw_w);
        conv2d_nchw_forward(dw.data(), dh, dw_w, sub.convnext.pointwise_conv1, false, true, pw1, dh, dw_w);
        conv2d_nchw_forward(pw1.data(), dh, dw_w, sub.convnext.pointwise_conv2, false, false, pw2, dh, dw_w);
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] += pw2[i];
        }
    }

    // Transpose [C, T', F'] -> [T', C * F']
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

void convert_num_channels(
    const std::vector<float>& in,
    int64_t T,
    int32_t in_D,
    int32_t out_D,
    std::vector<float>& out) {
    if (in_D == out_D) {
        out = in;
        return;
    }
    out.assign(static_cast<size_t>(T * out_D), 0.0f);
    const int32_t copy_D = std::min(in_D, out_D);
    for (int64_t t = 0; t < T; ++t) {
        std::memcpy(
            out.data() + static_cast<size_t>(t * out_D),
            in.data() + static_cast<size_t>(t * in_D),
            static_cast<size_t>(copy_D) * sizeof(float));
    }
}

void simple_downsample(
    const float* x,
    int64_t T,
    int32_t D,
    int32_t factor,
    const std::vector<float>& bias,
    std::vector<float>& out,
    int64_t& out_T) {
    if (factor <= 1 || T <= 0) {
        out_T = T;
        out.assign(x, x + static_cast<size_t>(T * D));
        return;
    }
    std::vector<float> weights(static_cast<size_t>(factor), 0.0f);
    for (int32_t i = 0; i < factor; ++i) {
        weights[static_cast<size_t>(i)] = (static_cast<size_t>(i) < bias.size()) ? bias[static_cast<size_t>(i)] : 0.0f;
    }
    softmax_inplace(weights.data(), factor);

    out_T = (T + factor - 1) / factor;
    out.assign(static_cast<size_t>(out_T * D), 0.0f);
    for (int64_t ot = 0; ot < out_T; ++ot) {
        float* dst = out.data() + static_cast<size_t>(ot * D);
        for (int32_t k = 0; k < factor; ++k) {
            // Right-pad by repeating the last real frame
            const int64_t src_t = std::min(T - 1, ot * factor + k);
            const float w = weights[static_cast<size_t>(k)];
            const float* src = x + static_cast<size_t>(src_t * D);
            for (int32_t d = 0; d < D; ++d) {
                dst[d] += w * src[d];
            }
        }
    }
}

void simple_upsample(
    const float* x,
    int64_t in_T,
    int32_t D,
    int32_t factor,
    int64_t target_T,
    std::vector<float>& out) {
    out.assign(static_cast<size_t>(target_T * D), 0.0f);
    if (in_T <= 0 || target_T <= 0) return;
    const int32_t f = std::max(1, factor);
    for (int64_t t = 0; t < target_T; ++t) {
        const int64_t src_t = std::min(in_T - 1, t / f);
        std::memcpy(
            out.data() + static_cast<size_t>(t * D),
            x + static_cast<size_t>(src_t * D),
            static_cast<size_t>(D) * sizeof(float));
    }
}

void apply_bypass_per_channel(
    const std::vector<float>& src_orig,
    std::vector<float>& src,
    int64_t T,
    int32_t D,
    const std::vector<float>& scale) noexcept {
    for (int64_t t = 0; t < T; ++t) {
        const float* orig_r = src_orig.data() + static_cast<size_t>(t * D);
        float* cur_r = src.data() + static_cast<size_t>(t * D);
        for (int32_t d = 0; d < D; ++d) {
            const float s = scale.empty() ? 0.5f : scale[static_cast<size_t>(d)];
            cur_r[d] = orig_r[d] + (cur_r[d] - orig_r[d]) * s;
        }
    }
}

void compute_compact_rel_pos_emb(
    int64_t T,
    int32_t pos_dim,
    std::vector<float>& pe) {
    // Length: 2*T - 1 for offsets [-(T-1), ..., 0, ..., +(T-1)]
    const int64_t L = 2 * T - 1;
    pe.assign(static_cast<size_t>(L * pos_dim), 0.0f);
    if (T <= 0 || pos_dim < 2) return;

    const float comp_len = std::sqrt(static_cast<float>(pos_dim));
    const float log_comp = std::log(comp_len);
    const float length_scale = static_cast<float>(pos_dim) / (2.0f * kPi);
    const int32_t half = pos_dim / 2;

    for (int64_t i = 0; i < L; ++i) {
        const float d = static_cast<float>(i - (T - 1));
        const float sign = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        const float x_c = comp_len * sign * (std::log(std::fabs(d) + comp_len) - log_comp);
        const float x_atan = std::atan(x_c / length_scale);
        float* row = pe.data() + static_cast<size_t>(i * pos_dim);
        for (int32_t k = 0; k < half; ++k) {
            const float f = static_cast<float>(k + 1);
            row[2 * k] = std::cos(x_atan * f);
            row[2 * k + 1] = std::sin(x_atan * f);
        }
        row[pos_dim - 1] = 1.0f; // bias dim
    }
}

void ff_module_forward(
    const float* x,
    int64_t T,
    const FeedforwardWeights& ff,
    std::vector<float>& tmp_hidden,
    std::vector<float>& out) {
    tmp_hidden.resize(static_cast<size_t>(T * ff.in_proj.out_dim));
    linear_forward(x, T, ff.in_proj, tmp_hidden.data());
    for (float& v : tmp_hidden) {
        v = swol(v); // v9a uses SwooshL
    }
    out.resize(static_cast<size_t>(T * ff.out_proj.out_dim));
    linear_forward(tmp_hidden.data(), T, ff.out_proj, out.data());
}

void compute_attn_weights(
    const float* x,
    int64_t T,
    const ZipformerStageConfig& sc,
    const AttnWeightsModule& awm,
    const std::vector<float>& pos_emb_proj, // [2*T-1, H * pos_head_dim]
    std::vector<float>& attn_weights) {     // [H, T, T]
    const int32_t H = sc.num_heads;
    const int32_t qd = sc.query_head_dim;
    const int32_t pd = sc.pos_head_dim;
    const int32_t q_dim = H * qd;
    const int32_t proj_dim = 2 * q_dim + H * pd;

    std::vector<float> qkp(static_cast<size_t>(T * proj_dim));
    linear_forward(x, T, awm.in_proj, qkp.data());

    attn_weights.assign(static_cast<size_t>(H * T * T), 0.0f);
    for (int32_t h = 0; h < H; ++h) {
        const int32_t q_off = h * qd;
        const int32_t k_off = q_dim + h * qd;
        const int32_t p_off = 2 * q_dim + h * pd;
        const int32_t pe_off = h * pd;

        for (int64_t t = 0; t < T; ++t) {
            const float* qt = qkp.data() + static_cast<size_t>(t * proj_dim + q_off);
            const float* pt = qkp.data() + static_cast<size_t>(t * proj_dim + p_off);
            float* scores = attn_weights.data() + static_cast<size_t>((h * T + t) * T);

            for (int64_t s = 0; s < T; ++s) {
                const float* ks = qkp.data() + static_cast<size_t>(s * proj_dim + k_off);
                // NO 1/sqrt(d) scaling in Zipformer2 (initial_scale handles it)
                float dot = 0.0f;
                for (int32_t d = 0; d < qd; ++d) {
                    dot += qt[d] * ks[d];
                }
                // as_strided index: (T - 1) + (s - t)
                const int64_t rel_idx = (T - 1) + (s - t);
                const float* pet = pos_emb_proj.data() + static_cast<size_t>(rel_idx * (H * pd) + pe_off);
                float pdot = 0.0f;
                for (int32_t d = 0; d < pd; ++d) {
                    pdot += pt[d] * pet[d];
                }
                scores[s] = dot + pdot;
            }
            softmax_inplace(scores, T);
        }
    }
}

void nonlin_attention_forward(
    const float* x,
    int64_t T,
    const NonlinAttentionWeights& nla,
    const float* attn_w_head0, // [T, T]
    std::vector<float>& out) {
    const int32_t H = nla.out_proj.in_dim; // hidden_channels = 3*D/4
    std::vector<float> proj(static_cast<size_t>(T * 3 * H));
    linear_forward(x, T, nla.in_proj, proj.data());

    std::vector<float> xs(static_cast<size_t>(T * H));
    for (int64_t t = 0; t < T; ++t) {
        const float* row = proj.data() + static_cast<size_t>(t * 3 * H);
        const float* s = row;
        const float* xv = row + H;
        float* dst = xs.data() + static_cast<size_t>(t * H);
        for (int32_t c = 0; c < H; ++c) {
            dst[c] = xv[c] * std::tanh(s[c]);
        }
    }

    std::vector<float> attn_out(static_cast<size_t>(T * H), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        const float* w_row = attn_w_head0 + static_cast<size_t>(t * T);
        const float* y_row = proj.data() + static_cast<size_t>(t * 3 * H + 2 * H);
        float* dst = attn_out.data() + static_cast<size_t>(t * H);
        for (int64_t s = 0; s < T; ++s) {
            const float w = w_row[s];
            const float* src = xs.data() + static_cast<size_t>(s * H);
            for (int32_t c = 0; c < H; ++c) {
                dst[c] += w * src[c];
            }
        }
        for (int32_t c = 0; c < H; ++c) {
            dst[c] *= y_row[c];
        }
    }

    out.resize(static_cast<size_t>(T * nla.out_proj.out_dim));
    linear_forward(attn_out.data(), T, nla.out_proj, out.data());
}

void self_attention_forward(
    const float* x,
    int64_t T,
    int32_t num_heads,
    int32_t val_head_dim,
    const SelfAttentionWeights& sa,
    const std::vector<float>& attn_weights, // [H, T, T]
    std::vector<float>& out) {
    const int32_t val_dim = num_heads * val_head_dim;
    std::vector<float> v(static_cast<size_t>(T * val_dim));
    linear_forward(x, T, sa.in_proj, v.data());

    std::vector<float> ctx(static_cast<size_t>(T * val_dim), 0.0f);
    for (int32_t h = 0; h < num_heads; ++h) {
        const int32_t off = h * val_head_dim;
        for (int64_t t = 0; t < T; ++t) {
            const float* w_row = attn_weights.data() + static_cast<size_t>((h * T + t) * T);
            float* dst = ctx.data() + static_cast<size_t>(t * val_dim + off);
            for (int64_t s = 0; s < T; ++s) {
                const float w = w_row[s];
                const float* src = v.data() + static_cast<size_t>(s * val_dim + off);
                for (int32_t d = 0; d < val_head_dim; ++d) {
                    dst[d] += w * src[d];
                }
            }
        }
    }

    out.resize(static_cast<size_t>(T * sa.out_proj.out_dim));
    linear_forward(ctx.data(), T, sa.out_proj, out.data());
}

void conv_module_v9a_forward(
    const float* x,
    int64_t T,
    int32_t D,
    const ZipformerConvModuleWeights& cm,
    std::vector<float>& out) {
    // 1) in_proj -> GLU(x * sigmoid(s))
    std::vector<float> glu_in(static_cast<size_t>(T * 2 * D));
    linear_forward(x, T, cm.in_proj, glu_in.data());

    std::vector<float> gated(static_cast<size_t>(T * D));
    for (int64_t t = 0; t < T; ++t) {
        const float* src = glu_in.data() + static_cast<size_t>(t * 2 * D);
        float* dst = gated.data() + static_cast<size_t>(t * D);
        for (int32_t d = 0; d < D; ++d) {
            dst[d] = src[d] * sigmoid(src[D + d]);
        }
    }

    // 2) ChunkCausalDepthwiseConv1d (full-context: chunk_size = T)
    const auto& dw = cm.depthwise_conv;
    const int32_t K = dw.kernel_size;
    const int32_t causal_k = dw.causal_conv.kernel; // (K + 1) / 2
    const int32_t left_pad = K / 2;
    const int32_t half_k = K / 2;

    std::vector<float> conv_out(static_cast<size_t>(T * D), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        float* dst = conv_out.data() + static_cast<size_t>(t * D);
        for (int32_t d = 0; d < D; ++d) {
            // Causal conv (left_pad = K/2, causal_k = (K+1)/2)
            float acc_causal = dw.causal_conv.bias.empty() ? 0.0f : dw.causal_conv.bias[static_cast<size_t>(d)];
            const float* wc = dw.causal_conv.weight.data() + static_cast<size_t>(d * causal_k);
            for (int32_t k = 0; k < causal_k; ++k) {
                const int64_t src_t = t - left_pad + k;
                if (src_t >= 0 && src_t < T) {
                    acc_causal += gated[static_cast<size_t>(src_t * D + d)] * wc[k];
                }
            }

            // Chunkwise conv (centered padding = K/2)
            float acc_chunk = dw.chunkwise_conv.bias.empty() ? 0.0f : dw.chunkwise_conv.bias[static_cast<size_t>(d)];
            const float* wk = dw.chunkwise_conv.weight.data() + static_cast<size_t>(d * K);
            for (int32_t k = 0; k < K; ++k) {
                const int64_t src_t = t - half_k + k;
                if (src_t >= 0 && src_t < T) {
                    acc_chunk += gated[static_cast<size_t>(src_t * D + d)] * wk[k];
                }
            }

            // Edge scale: 1.0 + left_edge[d, t] + right_edge[d, K - (T - t)]
            float edge = 1.0f;
            if (!dw.chunkwise_conv_scale.empty()) {
                const float* left_e = dw.chunkwise_conv_scale.data() + static_cast<size_t>(d * K);
                const float* right_e = dw.chunkwise_conv_scale.data() + static_cast<size_t>((D + d) * K);
                if (t < K) {
                    edge += left_e[t];
                }
                const int64_t r_idx = K - (T - t);
                if (r_idx >= 0 && r_idx < K) {
                    edge += right_e[r_idx];
                }
            }

            dst[d] = swor(acc_causal + acc_chunk * edge);
        }
    }

    // 3) out_proj
    out.resize(static_cast<size_t>(T * D));
    linear_forward(conv_out.data(), T, cm.out_proj, out.data());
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
        const float denom = std::max(sum_sq / static_cast<float>(std::max(1, dim)) + eps, 1e-30f);
        const float scale = gain / std::sqrt(denom);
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
            lc.cached_key.clear();
            lc.cached_nonlin_attn.clear();
            lc.cached_val1.clear();
            lc.cached_val2.clear();
            lc.cached_conv1.assign(static_cast<size_t>(std::max(0, sc.conv_kernel / 2) * sc.d_model), 0.0f);
            lc.cached_conv2.assign(static_cast<size_t>(std::max(0, sc.conv_kernel / 2) * sc.d_model), 0.0f);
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
            lc.cached_key.clear();
            lc.cached_nonlin_attn.clear();
            lc.cached_val1.clear();
            lc.cached_val2.clear();
            std::fill(lc.cached_conv1.begin(), lc.cached_conv1.end(), 0.0f);
            std::fill(lc.cached_conv2.begin(), lc.cached_conv2.end(), 0.0f);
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
    int64_t& out_frames,
    int32_t lang_idx) {
    enc_out.clear();
    out_frames = 0;
    if (!mel_frames || num_frames < 7) {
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

    // Add lang_embed[lang_idx] broadcast across time
    if (lang_idx >= 0 && !weights.lang_embed.empty() &&
        static_cast<size_t>((lang_idx + 1) * cur_D) <= weights.lang_embed.size()) {
        const float* le = weights.lang_embed.data() + static_cast<size_t>(lang_idx * cur_D);
        for (int64_t t = 0; t < cur_T; ++t) {
            float* row = cur.data() + static_cast<size_t>(t * cur_D);
            for (int32_t d = 0; d < cur_D; ++d) {
                row[d] += le[d];
            }
        }
    }

    std::vector<std::vector<float>> stage_outputs;
    stage_outputs.reserve(weights.stages.size());

    for (size_t s = 0; s < weights.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        const auto& sw = weights.stages[s];
        const int32_t d = sc.d_model;

        std::vector<float> stage_in;
        convert_num_channels(cur, cur_T, cur_D, d, stage_in);
        cur_D = d;

        std::vector<float> ds;
        int64_t ds_T = 0;
        if (sw.downsample_factor > 1) {
            simple_downsample(stage_in.data(), cur_T, d, sw.downsample_factor, sw.downsample_bias, ds, ds_T);
        } else {
            ds = stage_in;
            ds_T = cur_T;
        }

        std::vector<float> pe;
        compute_compact_rel_pos_emb(ds_T, cfg.pos_dim, pe);

        std::vector<float> attn_weights;
        std::vector<float> tmp_ff;
        std::vector<float> mod_out;

        for (size_t l = 0; l < sw.layers.size(); ++l) {
            const auto& lw = sw.layers[l];
            const std::vector<float> src_orig = ds;

            // 1) attn_weights from layer input
            std::vector<float> pos_emb_proj(static_cast<size_t>((2 * ds_T - 1) * lw.self_attn_weights.linear_pos.out_dim));
            linear_forward(pe.data(), 2 * ds_T - 1, lw.self_attn_weights.linear_pos, pos_emb_proj.data());
            compute_attn_weights(ds.data(), ds_T, sc, lw.self_attn_weights, pos_emb_proj, attn_weights);

            // 2) FF1 (SwooshL, x1.0)
            ff_module_forward(ds.data(), ds_T, lw.ff1, tmp_ff, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 3) NLA (head 0 only)
            nonlin_attention_forward(ds.data(), ds_T, lw.nonlin_attention, attn_weights.data(), mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 4) SA1 (all heads)
            self_attention_forward(ds.data(), ds_T, sc.num_heads, sc.value_head_dim, lw.self_attn1, attn_weights, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 5) conv1 (causal + chunkwise + edge scales, SwooshR)
            conv_module_v9a_forward(ds.data(), ds_T, d, lw.conv_module1, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 6) FF2 (SwooshL, x1.0)
            ff_module_forward(ds.data(), ds_T, lw.ff2, tmp_ff, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 7) bypass_mid
            apply_bypass_per_channel(src_orig, ds, ds_T, d, lw.bypass_mid_scale);

            // 8) SA2 (all heads)
            self_attention_forward(ds.data(), ds_T, sc.num_heads, sc.value_head_dim, lw.self_attn2, attn_weights, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 9) conv2
            conv_module_v9a_forward(ds.data(), ds_T, d, lw.conv_module2, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 10) FF3 (SwooshL, x1.0)
            ff_module_forward(ds.data(), ds_T, lw.ff3, tmp_ff, mod_out);
            for (size_t i = 0; i < ds.size(); ++i) ds[i] += mod_out[i];

            // 11) BiasNorm (no eps)
            bias_norm_forward(ds.data(), ds_T, d, lw.norm, cfg.norm_eps, ds.data());

            // 12) bypass
            apply_bypass_per_channel(src_orig, ds, ds_T, d, lw.bypass_scale);

            if (cache != nullptr && s < cache->stages.size() && l < cache->stages[s].layers.size()) {
                cache->stages[s].layers[l].processed_frames += ds_T;
            }
        }

        if (sw.downsample_factor > 1) {
            simple_upsample(ds.data(), ds_T, d, sw.downsample_factor, cur_T, cur);
            apply_bypass_per_channel(stage_in, cur, cur_T, d, sw.out_combiner_bypass_scale);
        } else {
            cur = std::move(ds);
        }

        stage_outputs.push_back(cur);
    }

    // _get_full_dim_output: last stack (256) + stack 4 [256:384] + stack 3 [384:512] -> 512
    const int32_t out_dim = cfg.encoder_dim;
    std::vector<float> full_out(static_cast<size_t>(cur_T * out_dim), 0.0f);
    if (!stage_outputs.empty()) {
        int32_t filled = 0;
        for (int32_t i = static_cast<int32_t>(stage_outputs.size()) - 1; i >= 0 && filled < out_dim; --i) {
            const int32_t d_i = cfg.stages[static_cast<size_t>(i)].d_model;
            if (d_i > filled) {
                const int32_t take = std::min(d_i, out_dim) - filled;
                for (int64_t t = 0; t < cur_T; ++t) {
                    std::memcpy(
                        full_out.data() + static_cast<size_t>(t * out_dim + filled),
                        stage_outputs[static_cast<size_t>(i)].data() + static_cast<size_t>(t * d_i + filled),
                        static_cast<size_t>(take) * sizeof(float));
                }
                filled += take;
            }
        }
    }

    // Learned /2 downsample_output -> 25 Hz
    simple_downsample(
        full_out.data(),
        cur_T,
        out_dim,
        cfg.output_downsample_factor,
        weights.downsample_output_bias,
        enc_out,
        out_frames);

    if (cache != nullptr) {
        cache->total_input_frames += num_frames;
        cache->total_encoder_frames += out_frames;
    }
}

} // namespace strix::tinyasr
