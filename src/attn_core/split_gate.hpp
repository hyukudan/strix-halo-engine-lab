#pragma once
#include "attn_core/split_decode.hpp"
#include "strix/exec/gqa_step_device.hpp"

namespace strix::attn_core::split_decode {
// Keep the same FP16 or fractional ring walk as unsplit causal attention.
// Both forms write 128 values, peak and mass at a stride of 132 floats.
template<class Cache>
inline void split_gate(float* q, const float* gate, const Cache* cache, const unsigned* start,
                       unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                       unsigned rows, float* partial, hipStream_t stream, unsigned noncausal=0) {
    exec::dense_step::causal_gate<1,1,true><<<dim3(heads,rows,gate_parts),32,0,stream>>>(
        q,gate,cache,start,capacity,window,heads,kv,noncausal,partial);
    combine_gate<128><<<heads*rows,32,0,stream>>>(q,gate,partial);
}

template<class Cache>
inline void split_gate_batched(float* q, const float* gate, const Cache* cache,
                               const exec::dense_step::RowPos* rows, std::size_t slot_stride,
                               unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                               unsigned total_rows, float* partial, hipStream_t stream) {
    exec::dense_step::causal_gate_batched<true><<<dim3(heads,total_rows,gate_parts),32,0,stream>>>(
        q,gate,cache,rows,slot_stride,capacity,window,heads,kv,partial);
    combine_gate<128><<<heads*total_rows,32,0,stream>>>(q,gate,partial);
}
}  // namespace strix::attn_core::split_decode
