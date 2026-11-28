// GLM-5.3-Flash indexer + absorbed MLA attention device kernels (see glm_dsa.hpp). Operation order = host emulation
// (glm_host.cpp dsa_append / indexer_select / mla_attention). Build with -ffp-contract=off -fno-fast-math
// -fno-gpu-flush-denormals-to-zero.
#include "glm/kernels/glm_dsa.hpp"
#include "attn_core/selected_latent_decode.hpp"

#include <stdexcept>
#include <string>

namespace strix::glm::dev {

namespace {

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct DecodeLayout {
    using Cache = DsaSlot;
    using Weights = IndexerDev;
    static constexpr unsigned index_heads = kIdxHeads, index_dim = kIdxDim, pool = kKpool, max_pools = kIdxPools;
    static constexpr unsigned latent_dim = kKvLora, head_dim = kMlaDim;
    static constexpr float norm_epsilon = kLnEps, score_scale = kInvSqrt128, attention_scale = kMlaScale;
};

}  // namespace

void dsa_append(const DsaSlot* slots, const unsigned* t, const float* latent, const float* x, const IndexerDev& w,
                float* key_scratch, float* gate_scratch, unsigned* flag, unsigned rows, hipStream_t s) {
    dense(x, w.wk, WType::F16, kHidden, 0, kIdxDim, key_scratch, rows, s);
    dense(x, w.gate, WType::F16, kHidden, 0, kIdxDim, gate_scratch, rows, s);
    attn_core::dsa_store_kernel<DecodeLayout><<<rows, 128, 0, s>>>(slots, t, latent, w, key_scratch, gate_scratch, flag);
    ok(hipGetLastError(), "glm dsa_store");
}
void indexer_select(const DsaSlot& slot, unsigned t, const float* qI, const float* x, const IndexerDev& w, float* wh,
                    float* scores, std::uint32_t* work, std::uint32_t* tokens, std::uint32_t* n, hipStream_t s) {
    const unsigned P = (t + 1) / kKpool;
    if (P > 0) {
        dense(x, w.weights_proj, WType::F16, kHidden, 0, kIdxHeads, wh, 1, s);
        attn_core::scale_index_weights_kernel<256><<<1, 256, 0, s>>>(wh, kIdxHeads, kInvSqrt32);
        attn_core::idx_score_kernel<DecodeLayout><<<(P + 255) / 256, 256, 0, s>>>(slot.pooled, P, qI, wh, scores, work);
        ok(hipGetLastError(), "glm idx_score");
    }
    attn_core::idx_select_kernel<DecodeLayout><<<1, 1024, 0, s>>>(work, P, t, tokens, n);
    ok(hipGetLastError(), "glm idx_select");
}
void select_tokens(const std::uint32_t* keys, unsigned P, unsigned t, std::uint32_t* tokens, std::uint32_t* n, hipStream_t s) {
    attn_core::idx_select_kernel<DecodeLayout><<<1, 1024, 0, s>>>(keys, P, t, tokens, n);
    ok(hipGetLastError(), "glm idx_select");
}
void mla_attention(const DsaSlot& slot, const std::uint32_t* tokens, const std::uint32_t* n, const float* q,
                   const std::uint16_t* kv_b, unsigned heads, float* qt, float* o, hipStream_t s) {
    attn_core::mla_absorb_kernel<DecodeLayout><<<dim3(kKvLora / 256, heads), 256, 0, s>>>(q, kv_b, heads, qt);
    ok(hipGetLastError(), "glm mla_absorb");
    attn_core::mla_attn_kernel<DecodeLayout><<<heads, 256, 0, s>>>(slot, tokens, n, qt, kv_b, o);
    ok(hipGetLastError(), "glm mla_attn");
}

}  // namespace strix::glm::dev
