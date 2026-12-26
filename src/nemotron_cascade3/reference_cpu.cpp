#include "strix/nemotron_cascade3/reference_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace strix::nemotron_cascade3::ref {
namespace {

void linear_mv(std::span<const float> w, std::uint32_t out_dim, std::uint32_t in_dim,
               std::span<const float> x, std::span<float> out) {
    if (w.size() != static_cast<std::size_t>(out_dim) * in_dim || x.size() != in_dim || out.size() != out_dim)
        throw std::invalid_argument("nemotron_cascade3::ref: linear_mv shape mismatch");
    for (std::uint32_t o = 0; o < out_dim; ++o) {
        const float* row = w.data() + static_cast<std::size_t>(o) * in_dim;
        float acc = 0.0f;
        for (std::uint32_t i = 0; i < in_dim; ++i) acc += row[i] * x[i];
        out[o] = acc;
    }
}

}  // namespace

float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

float softplus(float x) noexcept {
    // Numerically stable softplus matching PyTorch F.softplus(beta=1, threshold=20).
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

float relu2(float x) noexcept {
    const float r = x > 0.0f ? x : 0.0f;
    return r * r;
}

void rms_norm(std::span<const float> x, std::span<const float> weight, float eps, std::span<float> out) {
    if (x.size() != weight.size() || x.size() != out.size() || x.empty())
        throw std::invalid_argument("nemotron_cascade3::ref: rms_norm shape mismatch");
    float sum_sq = 0.0f;
    for (const float v : x) sum_sq += v * v;
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(x.size()) + eps);
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv_rms * weight[i];
}

void mamba_rms_norm_gated(std::span<const float> x, std::span<const float> z, std::span<const float> weight,
                          std::uint32_t group_size, float eps, bool norm_before_gate, std::span<float> out) {
    const std::size_t n = x.size();
    if (n == 0 || z.size() != n || weight.size() != n || out.size() != n ||
        group_size == 0U || (n % group_size) != 0U) {
        throw std::invalid_argument("nemotron_cascade3::ref: mamba_rms_norm_gated shape mismatch");
    }
    const std::size_t num_groups = n / group_size;
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t base = g * group_size;
        if (!norm_before_gate) {
            // Cascade-3 default (norm_before_gate == false):
            //   y = x * silu(z);  out = RMSNorm_group(y) * weight
            float sum_sq = 0.0f;
            for (std::uint32_t j = 0; j < group_size; ++j) {
                const float v = x[base + j] * silu(z[base + j]);
                out[base + j] = v;
                sum_sq += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(group_size) + eps);
            for (std::uint32_t j = 0; j < group_size; ++j) {
                out[base + j] = out[base + j] * inv_rms * weight[base + j];
            }
        } else {
            // Alternative (norm_before_gate == true):
            //   out = RMSNorm_group(x) * weight * silu(z)
            float sum_sq = 0.0f;
            for (std::uint32_t j = 0; j < group_size; ++j) sum_sq += x[base + j] * x[base + j];
            const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(group_size) + eps);
            for (std::uint32_t j = 0; j < group_size; ++j) {
                out[base + j] = (x[base + j] * inv_rms * weight[base + j]) * silu(z[base + j]);
            }
        }
    }
}

void causal_conv1d_step(std::span<const float> x_bc_raw, std::span<const float> weight,
                        std::span<const float> bias, bool use_bias, MambaConvState& state,
                        std::span<float> out_silu) {
    const std::uint32_t C = state.channels;
    const std::uint32_t K = state.kernel;
    if (C == 0U || K == 0U || state.data.size() != static_cast<std::size_t>(C) * K ||
        x_bc_raw.size() != C || out_silu.size() != C || weight.size() != static_cast<std::size_t>(C) * K ||
        (use_bias && bias.size() != C)) {
        throw std::invalid_argument("nemotron_cascade3::ref: causal_conv1d_step shape mismatch");
    }
    for (std::uint32_t c = 0; c < C; ++c) {
        float* ring = state.data.data() + static_cast<std::size_t>(c) * K;
        for (std::uint32_t k = 0; k + 1U < K; ++k) ring[k] = ring[k + 1U];
        ring[K - 1U] = x_bc_raw[c];
        const float* w = weight.data() + static_cast<std::size_t>(c) * K;
        float acc = use_bias ? bias[c] : 0.0f;
        for (std::uint32_t k = 0; k < K; ++k) acc += ring[k] * w[k];
        out_silu[c] = silu(acc);
    }
}

void causal_conv1d_sequence(std::span<const float> x_bc_raw_seq, std::uint32_t seq_len,
                            std::span<const float> weight, std::span<const float> bias, bool use_bias,
                            MambaConvState& state, std::span<float> out_silu_seq) {
    const std::uint32_t C = state.channels;
    if (x_bc_raw_seq.size() != static_cast<std::size_t>(seq_len) * C ||
        out_silu_seq.size() != static_cast<std::size_t>(seq_len) * C) {
        throw std::invalid_argument("nemotron_cascade3::ref: causal_conv1d_sequence shape mismatch");
    }
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const auto off = static_cast<std::size_t>(t) * C;
        causal_conv1d_step(x_bc_raw_seq.subspan(off, C), weight, bias, use_bias, state,
                           out_silu_seq.subspan(off, C));
    }
}

void mamba2_ssm_step(const Config& config, std::span<const float> x, std::span<const float> b,
                     std::span<const float> c, std::span<const float> dt, std::span<const float> a_log,
                     std::span<const float> d, MambaSsmState& ssm_state, std::span<float> y_out) {
    const std::uint32_t H = config.mamba_num_heads;
    const std::uint32_t P = config.mamba_head_dim;
    const std::uint32_t N = config.ssm_state_size;
    const std::uint32_t G = config.n_groups;
    const std::uint32_t hpg = H / G;
    const bool produce_y = !y_out.empty();
    if (ssm_state.num_heads != H || ssm_state.head_dim != P || ssm_state.state_size != N ||
        ssm_state.data.size() != static_cast<std::size_t>(H) * P * N ||
        x.size() != static_cast<std::size_t>(H) * P || b.size() != static_cast<std::size_t>(G) * N ||
        dt.size() != H || a_log.size() != H ||
        (produce_y && (c.size() != static_cast<std::size_t>(G) * N || d.size() != H ||
                       y_out.size() != static_cast<std::size_t>(H) * P))) {
        throw std::invalid_argument("nemotron_cascade3::ref: mamba2_ssm_step shape mismatch");
    }

    for (std::uint32_t h = 0; h < H; ++h) {
        const std::uint32_t g = h / hpg;
        const float A_h = -std::exp(a_log[h]);
        const float dt_h = dt[h];
        const float dA = std::exp(dt_h * A_h);
        const float* B_g = b.data() + static_cast<std::size_t>(g) * N;
        const float* C_g = produce_y ? (c.data() + static_cast<std::size_t>(g) * N) : nullptr;
        const float D_h = produce_y ? d[h] : 0.0f;

        for (std::uint32_t p = 0; p < P; ++p) {
            const float x_hp = x[static_cast<std::size_t>(h) * P + p];
            const float dtx = dt_h * x_hp;
            float* s_row = ssm_state.data.data() + ssm_state.index(h, p, 0U);
            float y_acc = 0.0f;
            for (std::uint32_t n = 0; n < N; ++n) {
                const float s_new = dA * s_row[n] + dtx * B_g[n];
                s_row[n] = s_new;
                if (produce_y) y_acc += s_new * C_g[n];
            }
            if (produce_y) y_out[static_cast<std::size_t>(h) * P + p] = y_acc + D_h * x_hp;
        }
    }
}

void mamba2_ssd_chunked(const Config& config, std::span<const float> x_seq, std::span<const float> b_seq,
                        std::span<const float> c_seq, std::span<const float> dt_seq,
                        std::span<const float> a_log, std::span<const float> d, std::uint32_t seq_len,
                        MambaSsmState& ssm_state, std::span<float> y_seq_out) {
    if (seq_len == 0U) return;
    const std::uint32_t H = config.mamba_num_heads;
    const std::uint32_t P = config.mamba_head_dim;
    const std::uint32_t N = config.ssm_state_size;
    const std::uint32_t G = config.n_groups;
    const std::uint32_t Q = config.chunk_size;
    const std::uint32_t hpg = H / G;
    const std::uint32_t d_inner = H * P;
    const std::uint32_t gn = G * N;

    if (Q == 0U || ssm_state.num_heads != H || ssm_state.head_dim != P || ssm_state.state_size != N ||
        ssm_state.data.size() != static_cast<std::size_t>(H) * P * N ||
        x_seq.size() != static_cast<std::size_t>(seq_len) * d_inner ||
        b_seq.size() != static_cast<std::size_t>(seq_len) * gn ||
        c_seq.size() != static_cast<std::size_t>(seq_len) * gn ||
        dt_seq.size() != static_cast<std::size_t>(seq_len) * H ||
        a_log.size() != H || d.size() != H ||
        y_seq_out.size() != static_cast<std::size_t>(seq_len) * d_inner) {
        throw std::invalid_argument("nemotron_cascade3::ref: mamba2_ssd_chunked shape mismatch");
    }

    const std::uint32_t num_chunks = (seq_len + Q - 1U) / Q;

    // Precompute A[h] = -exp(a_log[h]).
    std::vector<float> A(H);
    for (std::uint32_t h = 0; h < H; ++h) A[h] = -std::exp(a_log[h]);

    // Reusable per-chunk scratch buffers.
    std::vector<float> a_chunk(Q);
    std::vector<float> a_cumsum(Q);
    std::vector<float> L_mat(static_cast<std::size_t>(Q) * Q);
    std::vector<float> M_mat(static_cast<std::size_t>(Q) * Q);
    std::vector<float> x_hat(static_cast<std::size_t>(Q) * P);
    std::vector<float> chunk_state(static_cast<std::size_t>(P) * N);
    std::vector<float> decay_to_end(Q);

    // Process head-by-head across all chunks (exact 4-stage SSD decomposition):
    //   Zero-padding dt and x beyond seq_len sets a[t]=0 (exp(0)=1) and x_hat[t]=0,
    //   preserving the exact final state S_{seq_len - 1}.
    for (std::uint32_t h = 0; h < H; ++h) {
        const std::uint32_t g = h / hpg;
        float* S_h = ssm_state.data.data() + ssm_state.index(h, 0U, 0U);

        for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
            const std::uint32_t t0 = ch * Q;

            // Compute a[l] = dt[t0+l, h] * A[h] (0 for padded tail) and inclusive prefix sum A_cs[l].
            float running = 0.0f;
            for (std::uint32_t l = 0; l < Q; ++l) {
                const std::uint32_t t = t0 + l;
                const float dt_val = (t < seq_len) ? dt_seq[static_cast<std::size_t>(t) * H + h] : 0.0f;
                const float a_val = dt_val * A[h];
                a_chunk[l] = a_val;
                running += a_val;
                a_cumsum[l] = running;
            }

            // Stage 1: Intra-chunk causal decay matrix L[l, s] = exp(sum_{j=s+1..l} a[j]) and M[l, s] = L[l, s] * <C_l, B_s>.
            std::fill(L_mat.begin(), L_mat.end(), 0.0f);
            std::fill(M_mat.begin(), M_mat.end(), 0.0f);
            for (std::uint32_t l = 0; l < Q; ++l) {
                const std::uint32_t tl = t0 + l;
                float seg = 0.0f;
                for (std::int32_t s = static_cast<std::int32_t>(l); s >= 0; --s) {
                    const auto su = static_cast<std::uint32_t>(s);
                    if (su < l) seg += a_chunk[su + 1U];
                    const float L_ls = std::exp(seg);
                    L_mat[static_cast<std::size_t>(l) * Q + su] = L_ls;
                    const std::uint32_t ts = t0 + su;
                    if (tl < seq_len && ts < seq_len) {
                        const float* C_l = c_seq.data() + static_cast<std::size_t>(tl) * gn +
                                           static_cast<std::size_t>(g) * N;
                        const float* B_s = b_seq.data() + static_cast<std::size_t>(ts) * gn +
                                           static_cast<std::size_t>(g) * N;
                        float cb = 0.0f;
                        for (std::uint32_t n = 0; n < N; ++n) cb += C_l[n] * B_s[n];
                        M_mat[static_cast<std::size_t>(l) * Q + su] = L_ls * cb;
                    }
                }
            }

            // Discretized inputs x_hat[s, p] = dt[t0+s, h] * x[t0+s, h, p] (0 for padded tail).
            for (std::uint32_t s = 0; s < Q; ++s) {
                const std::uint32_t ts = t0 + s;
                float* dst = x_hat.data() + static_cast<std::size_t>(s) * P;
                if (ts < seq_len) {
                    const float dt_val = dt_seq[static_cast<std::size_t>(ts) * H + h];
                    const float* x_src = x_seq.data() + static_cast<std::size_t>(ts) * d_inner +
                                         static_cast<std::size_t>(h) * P;
                    for (std::uint32_t p = 0; p < P; ++p) dst[p] = dt_val * x_src[p];
                } else {
                    std::fill_n(dst, P, 0.0f);
                }
            }

            // Stage 4 + Stage 1 output combination for this chunk using state_in = S_h:
            //   Y[l, p] = sum_{s<=l} M[l, s] * x_hat[s, p] + exp(A_cs[l]) * <C_l, S_h[p, :]> + D[h] * x[l, p]
            for (std::uint32_t l = 0; l < Q; ++l) {
                const std::uint32_t tl = t0 + l;
                if (tl >= seq_len) break;
                const float state_decay = std::exp(a_cumsum[l]);
                const float* C_l = c_seq.data() + static_cast<std::size_t>(tl) * gn +
                                   static_cast<std::size_t>(g) * N;
                const float* x_l = x_seq.data() + static_cast<std::size_t>(tl) * d_inner +
                                   static_cast<std::size_t>(h) * P;
                float* y_l = y_seq_out.data() + static_cast<std::size_t>(tl) * d_inner +
                             static_cast<std::size_t>(h) * P;
                const float* M_row = M_mat.data() + static_cast<std::size_t>(l) * Q;

                for (std::uint32_t p = 0; p < P; ++p) {
                    float y_diag = 0.0f;
                    for (std::uint32_t s = 0; s <= l; ++s) {
                        y_diag += M_row[s] * x_hat[static_cast<std::size_t>(s) * P + p];
                    }
                    const float* S_hp = S_h + static_cast<std::size_t>(p) * N;
                    float y_off = 0.0f;
                    for (std::uint32_t n = 0; n < N; ++n) y_off += C_l[n] * S_hp[n];
                    y_off *= state_decay;
                    y_l[p] = y_diag + y_off + d[h] * x_l[p];
                }
            }

            // Stage 2: Intra-chunk state contribution chunk_state[p, n] = sum_s exp(sum_{j=s+1..Q-1} a[j]) * B[s, n] * x_hat[s, p].
            for (std::uint32_t s = 0; s < Q; ++s) {
                decay_to_end[s] = L_mat[static_cast<std::size_t>(Q - 1U) * Q + s];
            }
            std::fill(chunk_state.begin(), chunk_state.end(), 0.0f);
            for (std::uint32_t s = 0; s < Q; ++s) {
                const std::uint32_t ts = t0 + s;
                if (ts >= seq_len) break;
                const float dec = decay_to_end[s];
                const float* B_s = b_seq.data() + static_cast<std::size_t>(ts) * gn +
                                   static_cast<std::size_t>(g) * N;
                const float* xh_s = x_hat.data() + static_cast<std::size_t>(s) * P;
                for (std::uint32_t p = 0; p < P; ++p) {
                    const float scale = dec * xh_s[p];
                    float* cs_row = chunk_state.data() + static_cast<std::size_t>(p) * N;
                    for (std::uint32_t n = 0; n < N; ++n) cs_row[n] += scale * B_s[n];
                }
            }

            // Stage 3: Inter-chunk recurrence S_h <- exp(A_cs[Q-1]) * S_h + chunk_state.
            const float chunk_decay = std::exp(a_cumsum[Q - 1U]);
            for (std::uint32_t p = 0; p < P; ++p) {
                float* S_hp = S_h + static_cast<std::size_t>(p) * N;
                const float* cs_row = chunk_state.data() + static_cast<std::size_t>(p) * N;
                for (std::uint32_t n = 0; n < N; ++n) {
                    S_hp[n] = chunk_decay * S_hp[n] + cs_row[n];
                }
            }
        }
    }
}

void mamba2_forward(const Config& config, const Mamba2Weights& weights, std::span<const float> hidden_seq,
                    std::uint32_t seq_len, MambaPrefillMode mode, MambaConvState& conv_state,
                    MambaSsmState& ssm_state, std::span<float> out_seq,
                    std::vector<std::vector<float>>* replay_conv_out,
                    std::vector<MambaSsmReplayToken>* replay_ssm_out) {
    validate_config(config);
    if (seq_len == 0U) return;
    const std::uint32_t hidden = config.hidden;
    const std::uint32_t d_inner = config.mamba_d_inner();
    const std::uint32_t conv_ch = config.mamba_conv_channels();
    const std::uint32_t num_heads = config.mamba_num_heads;
    const std::uint32_t in_proj_w = config.mamba_in_proj_width();
    const std::uint32_t gn = config.n_groups * config.ssm_state_size;

    if (hidden_seq.size() != static_cast<std::size_t>(seq_len) * hidden ||
        out_seq.size() != static_cast<std::size_t>(seq_len) * hidden) {
        throw std::invalid_argument("nemotron_cascade3::ref: mamba2_forward sequence shape mismatch");
    }

    if (replay_conv_out != nullptr) replay_conv_out->clear();
    if (replay_ssm_out != nullptr) replay_ssm_out->clear();

    // 1. in_proj: [seq_len, hidden] -> split into z[seq_len, d_inner], xBC_raw[seq_len, conv_ch], dt_raw[seq_len, H].
    std::vector<float> proj_row(in_proj_w);
    std::vector<float> z_seq(static_cast<std::size_t>(seq_len) * d_inner);
    std::vector<float> xbc_raw_seq(static_cast<std::size_t>(seq_len) * conv_ch);
    std::vector<float> dt_seq(static_cast<std::size_t>(seq_len) * num_heads);

    for (std::uint32_t t = 0; t < seq_len; ++t) {
        linear_mv(weights.in_proj, in_proj_w, hidden,
                  hidden_seq.subspan(static_cast<std::size_t>(t) * hidden, hidden), proj_row);
        std::copy_n(proj_row.data(), d_inner, z_seq.data() + static_cast<std::size_t>(t) * d_inner);
        std::copy_n(proj_row.data() + d_inner, conv_ch,
                    xbc_raw_seq.data() + static_cast<std::size_t>(t) * conv_ch);
        if (replay_conv_out != nullptr) {
            replay_conv_out->emplace_back(proj_row.data() + d_inner, proj_row.data() + d_inner + conv_ch);
        }
        for (std::uint32_t h = 0; h < num_heads; ++h) {
            const float raw = proj_row[d_inner + conv_ch + h] + weights.dt_bias[h];
            // Nemotron-H runtime time_step_limit defaults to (0.0, +inf); softplus is strictly positive.
            dt_seq[static_cast<std::size_t>(t) * num_heads + h] = softplus(raw);
        }
    }

    // 2. Causal Conv1d + bias + SiLU.
    std::vector<float> xbc_act_seq(static_cast<std::size_t>(seq_len) * conv_ch);
    causal_conv1d_sequence(xbc_raw_seq, seq_len, weights.conv_weight, weights.conv_bias, config.conv_bias,
                           conv_state, xbc_act_seq);

    // Split post-conv xBC into x[seq_len, d_inner], B[seq_len, gn], C[seq_len, gn].
    std::vector<float> x_seq(static_cast<std::size_t>(seq_len) * d_inner);
    std::vector<float> b_seq(static_cast<std::size_t>(seq_len) * gn);
    std::vector<float> c_seq(static_cast<std::size_t>(seq_len) * gn);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const float* row = xbc_act_seq.data() + static_cast<std::size_t>(t) * conv_ch;
        std::copy_n(row, d_inner, x_seq.data() + static_cast<std::size_t>(t) * d_inner);
        std::copy_n(row + d_inner, gn, b_seq.data() + static_cast<std::size_t>(t) * gn);
        std::copy_n(row + d_inner + gn, gn, c_seq.data() + static_cast<std::size_t>(t) * gn);
        if (replay_ssm_out != nullptr) {
            MambaSsmReplayToken tok;
            tok.x.assign(row, row + d_inner);
            tok.b.assign(row + d_inner, row + d_inner + gn);
            tok.dt.assign(dt_seq.data() + static_cast<std::size_t>(t) * num_heads,
                          dt_seq.data() + static_cast<std::size_t>(t + 1U) * num_heads);
            replay_ssm_out->push_back(std::move(tok));
        }
    }

    // 3. SSM scan: step-by-step OR chunked SSD.
    std::vector<float> y_seq(static_cast<std::size_t>(seq_len) * d_inner);
    if (mode == MambaPrefillMode::step) {
        for (std::uint32_t t = 0; t < seq_len; ++t) {
            mamba2_ssm_step(config,
                            std::span<const float>(x_seq).subspan(static_cast<std::size_t>(t) * d_inner, d_inner),
                            std::span<const float>(b_seq).subspan(static_cast<std::size_t>(t) * gn, gn),
                            std::span<const float>(c_seq).subspan(static_cast<std::size_t>(t) * gn, gn),
                            std::span<const float>(dt_seq).subspan(static_cast<std::size_t>(t) * num_heads, num_heads),
                            weights.a_log, weights.d, ssm_state,
                            std::span<float>(y_seq).subspan(static_cast<std::size_t>(t) * d_inner, d_inner));
        }
    } else {
        mamba2_ssd_chunked(config, x_seq, b_seq, c_seq, dt_seq, weights.a_log, weights.d, seq_len, ssm_state, y_seq);
    }

    // 4. MambaRMSNormGated (norm_before_gate = false, group_size = d_inner / n_groups) + out_proj.
    std::vector<float> normed_row(d_inner);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        mamba_rms_norm_gated(
            std::span<const float>(y_seq).subspan(static_cast<std::size_t>(t) * d_inner, d_inner),
            std::span<const float>(z_seq).subspan(static_cast<std::size_t>(t) * d_inner, d_inner),
            weights.norm_weight, config.mamba_group_size(), config.rms_eps, config.norm_before_gate, normed_row);
        linear_mv(weights.out_proj, hidden, d_inner, normed_row,
                  out_seq.subspan(static_cast<std::size_t>(t) * hidden, hidden));
    }
}

std::vector<float> pack_ssm_replay_input(const Config& config, const MambaSsmReplayToken& token) {
    const std::uint32_t d_inner = config.mamba_d_inner();
    const std::uint32_t gn = config.n_groups * config.ssm_state_size;
    const std::uint32_t H = config.mamba_num_heads;
    if (token.x.size() != d_inner || token.b.size() != gn || token.dt.size() != H)
        throw std::invalid_argument("nemotron_cascade3::ref: pack_ssm_replay_input shape mismatch");
    std::vector<float> buf;
    buf.reserve(static_cast<std::size_t>(d_inner) + gn + H);
    buf.insert(buf.end(), token.x.begin(), token.x.end());
    buf.insert(buf.end(), token.b.begin(), token.b.end());
    buf.insert(buf.end(), token.dt.begin(), token.dt.end());
    return buf;
}

state::Update make_mamba_conv_replay_update(const Config& config) {
    const std::uint32_t C = config.mamba_conv_channels();
    const std::uint32_t K = config.conv_kernel;
    const std::size_t expected_state_bytes = static_cast<std::size_t>(C) * K * sizeof(float);
    const std::size_t expected_input_bytes = static_cast<std::size_t>(C) * sizeof(float);
    return [C, K, expected_state_bytes, expected_input_bytes](std::uint32_t /*position*/, state::Row previous,
                                                              state::Row input, std::span<std::byte> next) {
        if (previous.size() != expected_state_bytes || next.size() != expected_state_bytes ||
            input.size() != expected_input_bytes) {
            throw std::invalid_argument("nemotron_cascade3::ref: conv replay image size mismatch");
        }
        std::vector<float> prev_f(static_cast<std::size_t>(C) * K);
        std::vector<float> in_f(C);
        std::memcpy(prev_f.data(), previous.data(), expected_state_bytes);
        std::memcpy(in_f.data(), input.data(), expected_input_bytes);
        for (std::uint32_t c = 0; c < C; ++c) {
            float* ring = prev_f.data() + static_cast<std::size_t>(c) * K;
            for (std::uint32_t k = 0; k + 1U < K; ++k) ring[k] = ring[k + 1U];
            ring[K - 1U] = in_f[c];
        }
        std::memcpy(next.data(), prev_f.data(), expected_state_bytes);
    };
}

state::Update make_mamba_ssm_replay_update(const Config& config, std::vector<float> a_log) {
    validate_config(config);
    if (a_log.size() != config.mamba_num_heads)
        throw std::invalid_argument("nemotron_cascade3::ref: a_log size mismatch");
    const std::size_t expected_state_bytes = static_cast<std::size_t>(config.mamba_ssm_state_elements()) * sizeof(float);
    const std::size_t expected_input_bytes = config.mamba_ssm_replay_input_bytes();
    return [config, a_log = std::move(a_log), expected_state_bytes, expected_input_bytes](
               std::uint32_t /*position*/, state::Row previous, state::Row input, std::span<std::byte> next) {
        if (previous.size() != expected_state_bytes || next.size() != expected_state_bytes ||
            input.size() != expected_input_bytes) {
            throw std::invalid_argument("nemotron_cascade3::ref: ssm replay image size mismatch");
        }
        MambaSsmState s;
        s.init(config.mamba_num_heads, config.mamba_head_dim, config.ssm_state_size);
        std::memcpy(s.data.data(), previous.data(), expected_state_bytes);

        std::vector<float> packed(config.mamba_ssm_replay_input_floats());
        std::memcpy(packed.data(), input.data(), expected_input_bytes);

        const std::uint32_t d_inner = config.mamba_d_inner();
        const std::uint32_t gn = config.n_groups * config.ssm_state_size;
        const std::uint32_t H = config.mamba_num_heads;
        const std::span<const float> x_span(packed.data(), d_inner);
        const std::span<const float> b_span(packed.data() + d_inner, gn);
        const std::span<const float> dt_span(packed.data() + d_inner + gn, H);
        mamba2_ssm_step(config, x_span, b_span, {}, dt_span, a_log, {}, s, {});
        std::memcpy(next.data(), s.data.data(), expected_state_bytes);
    };
}

void relu2_mlp_forward(std::uint32_t hidden, const Relu2MlpWeights& weights, std::span<const float> x,
                       std::span<float> out) {
    const std::uint32_t inter = weights.intermediate;
    if (inter == 0U || x.size() != hidden || out.size() != hidden)
        throw std::invalid_argument("nemotron_cascade3::ref: relu2_mlp_forward shape mismatch");
    std::vector<float> act(inter);
    linear_mv(weights.up_proj, inter, hidden, x, act);
    for (float& v : act) v = relu2(v);
    linear_mv(weights.down_proj, hidden, inter, act, out);
}

MoeRouteResult moe_route_token(const Config& config, const MoeWeights& weights, std::span<const float> x) {
    validate_config(config);
    const std::uint32_t E = config.n_routed_experts;
    const std::uint32_t K = config.num_experts_per_tok;
    const std::uint32_t G = config.n_group;
    const std::uint32_t topk_g = config.topk_group;
    const std::uint32_t epg = E / G;

    if (weights.router_weight.size() != static_cast<std::size_t>(E) * config.hidden ||
        weights.e_score_correction_bias.size() != E || x.size() != config.hidden) {
        throw std::invalid_argument("nemotron_cascade3::ref: moe_route_token shape mismatch");
    }

    // 1. Router logits in FP32 -> sigmoid scores -> biased scores for selection.
    std::vector<float> logits(E);
    linear_mv(weights.router_weight, E, config.hidden, x, logits);
    std::vector<float> scores(E);
    std::vector<float> choice(E);
    for (std::uint32_t e = 0; e < E; ++e) {
        scores[e] = sigmoid(logits[e]);
        choice[e] = scores[e] + weights.e_score_correction_bias[e];
    }

    // 2. Group top-2 scoring (no-op when n_group == topk_group == 1, general otherwise).
    if (topk_g < G) {
        std::vector<std::pair<float, std::uint32_t>> g_scores(G);
        for (std::uint32_t g = 0; g < G; ++g) {
            float top1 = -std::numeric_limits<float>::infinity();
            float top2 = -std::numeric_limits<float>::infinity();
            for (std::uint32_t j = 0; j < epg; ++j) {
                const float v = choice[g * epg + j];
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            const float sum = (epg >= 2U) ? (top1 + top2) : top1;
            g_scores[g] = {sum, g};
        }
        std::stable_sort(g_scores.begin(), g_scores.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<bool> keep_group(G, false);
        for (std::uint32_t i = 0; i < topk_g; ++i) keep_group[g_scores[i].second] = true;
        for (std::uint32_t g = 0; g < G; ++g) {
            if (!keep_group[g]) {
                for (std::uint32_t j = 0; j < epg; ++j) choice[g * epg + j] = 0.0f;
            }
        }
    }

    // 3. Select top-K by biased `choice` (deterministic lower-index tie break).
    std::vector<std::uint32_t> order(E);
    std::iota(order.begin(), order.end(), 0U);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (choice[a] != choice[b]) return choice[a] > choice[b];
        return a < b;
    });

    MoeRouteResult res;
    res.indices.assign(order.begin(), order.begin() + K);
    res.weights.resize(K);

    // 4. Gather UNBIASED sigmoid scores, optionally renormalize (+ 1e-20), multiply by routed_scaling_factor.
    float sum_w = 0.0f;
    for (std::uint32_t i = 0; i < K; ++i) {
        res.weights[i] = scores[res.indices[i]];
        sum_w += res.weights[i];
    }
    if (config.norm_topk_prob) {
        const float denom = sum_w + 1e-20f;
        for (float& w : res.weights) w /= denom;
    }
    for (float& w : res.weights) w *= config.routed_scaling_factor;
    return res;
}

void moe_forward(const Config& config, const MoeWeights& weights, std::span<const float> hidden_seq,
                 std::uint32_t seq_len, std::span<float> out_seq) {
    validate_config(config);
    const std::uint32_t hidden = config.hidden;
    if (hidden_seq.size() != static_cast<std::size_t>(seq_len) * hidden ||
        out_seq.size() != static_cast<std::size_t>(seq_len) * hidden ||
        weights.experts.size() != config.n_routed_experts) {
        throw std::invalid_argument("nemotron_cascade3::ref: moe_forward shape mismatch");
    }

    std::vector<float> tmp(hidden);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const auto x = hidden_seq.subspan(static_cast<std::size_t>(t) * hidden, hidden);
        const auto y = out_seq.subspan(static_cast<std::size_t>(t) * hidden, hidden);
        std::fill(y.begin(), y.end(), 0.0f);

        const auto route = moe_route_token(config, weights, x);
        for (std::size_t i = 0; i < route.indices.size(); ++i) {
            relu2_mlp_forward(hidden, weights.experts[route.indices[i]], x, tmp);
            const float w = route.weights[i];
            for (std::uint32_t d = 0; d < hidden; ++d) y[d] += w * tmp[d];
        }
        if (config.n_shared_experts > 0U) {
            relu2_mlp_forward(hidden, weights.shared_expert, x, tmp);
            for (std::uint32_t d = 0; d < hidden; ++d) y[d] += tmp[d];
        }
    }
}

void nope_gqa_forward(const Config& config, const AttentionWeights& weights, std::span<const float> hidden_seq,
                      std::uint32_t seq_len, AttentionKvState& kv_state, std::span<float> out_seq) {
    validate_config(config);
    if (seq_len == 0U) return;
    const std::uint32_t hidden = config.hidden;
    const std::uint32_t n_q = config.num_attention_heads;
    const std::uint32_t n_kv = config.num_key_value_heads;
    const std::uint32_t hd = config.head_dim;
    const std::uint32_t group = n_q / n_kv;
    const std::uint32_t q_w = n_q * hd;
    const std::uint32_t kv_w = n_kv * hd;

    if (kv_state.num_kv_heads != n_kv || kv_state.head_dim != hd ||
        hidden_seq.size() != static_cast<std::size_t>(seq_len) * hidden ||
        out_seq.size() != static_cast<std::size_t>(seq_len) * hidden) {
        throw std::invalid_argument("nemotron_cascade3::ref: nope_gqa_forward shape mismatch");
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> q_row(q_w);
    std::vector<float> k_row(kv_w);
    std::vector<float> v_row(kv_w);
    std::vector<float> ctx_row(q_w);
    std::vector<float> scores;

    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const auto x = hidden_seq.subspan(static_cast<std::size_t>(t) * hidden, hidden);
        linear_mv(weights.q_proj, q_w, hidden, x, q_row);
        linear_mv(weights.k_proj, kv_w, hidden, x, k_row);
        linear_mv(weights.v_proj, kv_w, hidden, x, v_row);

        // Append K, V to cache (NoPE: no rotary embedding, no QK-norm).
        kv_state.k.insert(kv_state.k.end(), k_row.begin(), k_row.end());
        kv_state.v.insert(kv_state.v.end(), v_row.begin(), v_row.end());
        ++kv_state.seq_len;
        const std::uint32_t total_len = kv_state.seq_len;
        scores.resize(total_len);

        for (std::uint32_t h = 0; h < n_q; ++h) {
            const std::uint32_t kv_h = h / group;
            const float* q_ptr = q_row.data() + static_cast<std::size_t>(h) * hd;
            float max_s = -std::numeric_limits<float>::infinity();
            for (std::uint32_t pos = 0; pos < total_len; ++pos) {
                const float* k_ptr = kv_state.k.data() +
                                     (static_cast<std::size_t>(pos) * n_kv + kv_h) * hd;
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < hd; ++d) dot += q_ptr[d] * k_ptr[d];
                const float s = dot * scale;
                scores[pos] = s;
                if (s > max_s) max_s = s;
            }
            float denom = 0.0f;
            for (std::uint32_t pos = 0; pos < total_len; ++pos) {
                scores[pos] = std::exp(scores[pos] - max_s);
                denom += scores[pos];
            }
            const float inv_denom = 1.0f / denom;
            float* ctx_ptr = ctx_row.data() + static_cast<std::size_t>(h) * hd;
            std::fill_n(ctx_ptr, hd, 0.0f);
            for (std::uint32_t pos = 0; pos < total_len; ++pos) {
                const float p = scores[pos] * inv_denom;
                const float* v_ptr = kv_state.v.data() +
                                     (static_cast<std::size_t>(pos) * n_kv + kv_h) * hd;
                for (std::uint32_t d = 0; d < hd; ++d) ctx_ptr[d] += p * v_ptr[d];
            }
        }

        linear_mv(weights.o_proj, hidden, q_w, ctx_row,
                  out_seq.subspan(static_cast<std::size_t>(t) * hidden, hidden));
    }
}

BackboneState init_backbone_state(const Config& config) {
    validate_config(config);
    const auto pat = config.pattern();
    BackboneState st;
    st.mamba_ssm.resize(config.layers);
    st.mamba_conv.resize(config.layers);
    st.attn_kv.resize(config.layers);
    for (std::uint32_t l = 0; l < config.layers; ++l) {
        if (pat.kinds[l] == LayerKind::mamba2) {
            st.mamba_ssm[l].init(config.mamba_num_heads, config.mamba_head_dim, config.ssm_state_size);
            st.mamba_conv[l].init(config.mamba_conv_channels(), config.conv_kernel);
        } else if (pat.kinds[l] == LayerKind::attention) {
            st.attn_kv[l].init(config.num_key_value_heads, config.head_dim);
        }
    }
    return st;
}

std::vector<float> forward_tokens(const Config& config, const BackboneWeights& weights,
                                  std::span<const std::uint32_t> token_ids,
                                  MambaPrefillMode mamba_mode, LogitRows logit_rows,
                                  BackboneState& state) {
    validate_config(config);
    const auto seq_len = static_cast<std::uint32_t>(token_ids.size());
    if (seq_len == 0U) return {};
    const std::uint32_t hidden = config.hidden;
    if (weights.layers.size() != config.layers || weights.embeddings.size() != static_cast<std::size_t>(config.vocab) * hidden ||
        weights.norm_f.size() != hidden) {
        throw std::invalid_argument("nemotron_cascade3::ref: backbone weight shape mismatch");
    }

    // 1. Embedding lookup.
    std::vector<float> h(static_cast<std::size_t>(seq_len) * hidden);
    for (std::uint32_t t = 0; t < seq_len; ++t) {
        const std::uint32_t tok = token_ids[t];
        if (tok >= config.vocab) throw std::out_of_range("nemotron_cascade3::ref: token id out of vocab range");
        std::copy_n(weights.embeddings.data() + static_cast<std::size_t>(tok) * hidden, hidden,
                    h.data() + static_cast<std::size_t>(t) * hidden);
    }

    // 2. Hybrid layer stack (pre-norm residual blocks).
    std::vector<float> normed(h.size());
    std::vector<float> delta(h.size());
    for (std::uint32_t l = 0; l < config.layers; ++l) {
        const auto& lw = weights.layers[l];
        if (lw.kind != config.kind(l))
            throw std::invalid_argument("nemotron_cascade3::ref: layer weight kind disagrees with pattern");
        for (std::uint32_t t = 0; t < seq_len; ++t) {
            const auto off = static_cast<std::size_t>(t) * hidden;
            rms_norm(std::span<const float>(h).subspan(off, hidden), lw.norm_weight, config.rms_eps,
                     std::span<float>(normed).subspan(off, hidden));
        }
        switch (lw.kind) {
        case LayerKind::mamba2:
            mamba2_forward(config, lw.mamba2, normed, seq_len, mamba_mode, state.mamba_conv[l], state.mamba_ssm[l], delta);
            break;
        case LayerKind::moe:
            moe_forward(config, lw.moe, normed, seq_len, delta);
            break;
        case LayerKind::attention:
            nope_gqa_forward(config, lw.attention, normed, seq_len, state.attn_kv[l], delta);
            break;
        }
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += delta[i];
    }

    // 3. Final RMSNorm and optional LM head logits.
    if (logit_rows == LogitRows::none) return {};
    const std::span<const float> head_w = config.tie_word_embeddings ? std::span<const float>(weights.embeddings)
                                                                     : std::span<const float>(weights.lm_head);
    const std::uint32_t first_row = (logit_rows == LogitRows::last) ? (seq_len - 1U) : 0U;
    const std::uint32_t out_rows = seq_len - first_row;
    std::vector<float> logits(static_cast<std::size_t>(out_rows) * config.vocab);
    std::vector<float> final_h(hidden);
    for (std::uint32_t r = 0; r < out_rows; ++r) {
        const auto off = static_cast<std::size_t>(first_row + r) * hidden;
        rms_norm(std::span<const float>(h).subspan(off, hidden), weights.norm_f, config.rms_eps, final_h);
        linear_mv(head_w, config.vocab, hidden, final_h,
                  std::span<float>(logits).subspan(static_cast<std::size_t>(r) * config.vocab, config.vocab));
    }
    return logits;
}

}  // namespace strix::nemotron_cascade3::ref
