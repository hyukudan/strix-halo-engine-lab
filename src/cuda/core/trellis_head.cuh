#pragma once
#include "trellis_layout.cuh"
#include <cuda_runtime.h>
namespace strix::cuda::core::trellis_ops {
// The vocabulary matrix is decoded once to FP16 [hidden,vocab] (K-major).
// Projection keeps the H128 input and
// output transforms and RN16 boundaries; the K chain is one ascending scalar
// FP32 __fmaf_rn chain per logit (the projection reference semantics).
struct HeadShape {unsigned hidden,vocab,bits;};
struct HeadWeights {const U16 *decoded,*suh,*svh;};
std::size_t head_decoded_bytes(HeadShape);
std::size_t head_workspace_bytes(HeadShape,unsigned rows);
// No public decode() bound applies: the output width exceeds the FFN diagnostic decoder.
cudaError_t decode_head(HeadShape,Matrix packed,U16* decoded,cudaStream_t);
// Final-normalized FP32 [rows,hidden] -> logits [rows,vocab] FP32.
cudaError_t enqueue_head(HeadShape,const HeadWeights&,const float* hidden,float* logits,unsigned rows,void* workspace,std::size_t bytes,cudaStream_t);
// Per row j of rows (logits + j*n): result[4j]=token (0xffffffff if none), result[4j+1]=nonfinite count,
// result[4j+2]=winning logit bits. Order: logit descending, token ascending; +0==-0; nonfinite never wins (the shared
// head pick, strix/head_argmax.hpp). workspace: argmax_workspace_bytes(rows) of device memory; rows <= 16.
std::size_t argmax_workspace_bytes(unsigned rows);
cudaError_t enqueue_argmax(const float* logits,unsigned n,unsigned rows,U32* result,void* workspace,cudaStream_t);
}
