#pragma once
// Shared FAST flash form of the `Keys`-trait attend of attn_core/dense_decode.hpp (attend_sink_keys / attend_sink_selected):
// one row array whose rows are both key and value (kv heads 1), and per query position t the logical keys
// k = 0 .. keys.last(t), row keys.slot(t, k). Keys is any list of that trait: dense_decode::LinearKeys (causal prefix),
// window_pool::Keys (sliding window + pooled history rows), dense_decode::RowListKeys (a selected list per row). The
// exact form and this form walk the same list, so a layer's EXACT and FAST tiers attend the same keys; only the
// arithmetic differs. Policy of the shared sparse flash core (attn_core/sparse_flash_wmma.hpp): Q and P rounded to the
// operand (bf16, RNE), WMMA sums, online softmax with exp2, FP32 output. Identity class: FAST.
//
// Spec S (model data, no behaviour):
//   kHeads       query heads per launch row (16 | 32); kGroups head groups per position (1 | 2 | 4):
//                launch row r = token * kGroups + group, heads of a group contiguous
//   kDim         value width = key width before the tail (% 64 == 0)
//   kRope        key-only tail width after kDim (0, or % 64 == 0: MLA rotary part); a key row is [kDim | kRope]
//   kRowStride   bf16 elements per row of the row array (>= kDim + kRope; padding past the tail is never read)
//   kQueryStride FP32 elements per query head (>= kDim + kRope): queries [token][kGroups * kHeads][kQueryStride], the
//                tail at +kDim
//   kScale       softmax scale; kSink: learned sink per head, the dense_decode sink (a logit in scaled-score units with
//                a zero value): normalisation 1 / (l + exp(z - m))
// Output FP32 [token][kGroups * kHeads][kDim]. Rows of the array are read at slot * kRowStride (16-B aligned rows).
// Home: shared (attn_core); no model names. Bound by: ERNIE 5.5 HCA (window + pooled rows) and MLA (selected list).
#include "strix/hip/legacy_intrinsics.hpp"  // the WMMA and launch spellings the sparse flash core expects of its includer
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/sparse_flash_wmma.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::attn_core::sparse::keys {

namespace detail {
template <unsigned R> struct KeyTail {
    static constexpr unsigned kRope = R;
};
template <> struct KeyTail<0U> {};  // no tail: the core compiles the code without one
}  // namespace detail

template <class S, class Keys> struct Policy : detail::KeyTail<S::kRope> {
    struct Args {
        const std::uint16_t* rows;  // [slot][kRowStride] bf16
        Keys keys;                  // the exact form's list (RowListKeys: its pos0 = t0)
        unsigned t0;                // position of token 0
        const float* q;             // [token][kGroups * kHeads][kQueryStride]
        const float* sinks;         // [kGroups * kHeads] (kSink)
        float* out;                 // [token][kGroups * kHeads][kDim]
    };
    static constexpr unsigned kHeads = S::kHeads, kDim = S::kDim, kGroups = S::kGroups;
    static constexpr tile::Operand kOp = tile::Operand::bf16;
    static constexpr float kScaleLog2 = S::kScale * 1.4426950408889634F;
    static_assert(kGroups == 1U || kGroups == 2U || kGroups == 4U, "head groups: a power of two");
    static_assert(S::kRowStride >= S::kDim + S::kRope && S::kRowStride % 8U == 0U, "rows hold [kDim | kRope], 16-B aligned");
    static_assert(S::kQueryStride >= S::kDim + S::kRope && S::kQueryStride % 4U == 0U, "query heads hold [kDim | kRope]");

    __device__ static unsigned position(const Args& a, unsigned r) { return a.t0 + r / kGroups; }
    __device__ static unsigned count(const Args& a, unsigned r) { return a.keys.last(position(a, r)) + 1U; }
    __device__ static unsigned key(const Args& a, unsigned r, unsigned j) { return a.keys.slot(position(a, r), j); }
    __device__ static const std::uint16_t* key_row(const Args& a, unsigned, unsigned slot) {
        return a.rows + static_cast<std::size_t>(slot) * S::kRowStride;
    }
    __device__ static const std::uint16_t* value_row(const Args& a, unsigned r, unsigned slot) { return key_row(a, r, slot); }
    // dims 16 chunk .. + 15 of head `head` of row r (chunks past kDim / 16 are the tail, stored right after kDim)
    __device__ static void query16(const Args& a, unsigned r, unsigned head, unsigned chunk, float (&x)[16]) {
        const auto* q = static_cast<const float4*>(__builtin_assume_aligned(
            a.q + (static_cast<std::size_t>(r) * kHeads + head) * S::kQueryStride + 16U * chunk, 16));
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) {
            const float4 v = q[i];
            x[4U * i] = v.x;
            x[4U * i + 1U] = v.y;
            x[4U * i + 2U] = v.z;
            x[4U * i + 3U] = v.w;
        }
    }
    __device__ static float* out(const Args& a, unsigned r) { return a.out + static_cast<std::size_t>(r) * kHeads * kDim; }
    __device__ static float sink(const Args& a, unsigned r, unsigned head)
        requires(S::kSink)
    {
        return a.sinks[(r % kGroups) * kHeads + head];
    }
};

// One launch over `tokens` consecutive positions from t0 (grid tokens x kGroups). max_keys: the longest list of the
// launch (host bound; selects the pipelined-load form, attn_core/flash_pf_policy.hpp).
template <class S, class Keys, unsigned T = 32U>
inline void attend(const typename Policy<S, Keys>::Args& a, unsigned tokens, unsigned max_keys, hipStream_t stream) {
    launch_flash_rows<Policy<S, Keys>, T>(a, tokens * S::kGroups, stream, max_keys);
}

}  // namespace strix::attn_core::sparse::keys
