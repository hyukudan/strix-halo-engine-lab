#ifdef STRIX_PACKED_ROWS_SM120
#include "cuda/core/arch/sm120/four_prefill.cuh"
#include "cuda/core/arch/sm120/four_lt.cuh"
#include "cuda/core/arch/sm120/four_lt_fp8.cuh"
#include "cuda/core/arch/sm120/fractional_a8.cuh"
#include <cstring>
#include "cuda/core/arch/sm120/gqa_rows.cuh"
#endif
#include "strix/exec/dense_step_device.hpp"
#include "strix/exec/gqa_step_device.hpp"
#if defined(__HIPCC__)
#include "attn_core/split_gate.hpp"
#endif
#include "spec/dflash/packed_step.hpp"
#include "strix/weight/formats/packed_four_device.hpp"
#include <cmath>
#include <cstring>
#include <string_view>
#include <cstdio>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__)
#include "strix/weight/formats/fractional_wmma.hpp"
#include "spec/dflash/packed_step.hpp"
#include "strix/dist/mapped_reduction_hip.hpp"
#define GPU(name) hip##name
#else
#define GPU(name) cuda##name
#endif

namespace {
void check(GPU(Error_t) status) {
    if (status != GPU(Success)) throw std::runtime_error(GPU(GetErrorString)(status));
}
template<class T>
T* buffer(unsigned n) {
    T* p = nullptr;
    check(GPU(MallocManaged)(reinterpret_cast<void**>(&p), n * sizeof(T)));
    return p;
}
#ifdef STRIX_PACKED_ROWS_SM120
void check_attention() {
    constexpr unsigned rows=69, heads=4, kv=2, slots=131;
    unsigned* start=buffer<unsigned>(1);
    auto cache=buffer<__half>(slots*kv*256);
    auto q=buffer<float>(rows*heads*128), ref=buffer<float>(rows*heads*128);
    auto gate=buffer<float>(rows*heads*128);
    for (unsigned i=0;i<slots*kv*256;++i) cache[i]=__float2half(float(int(i%47)-23)*.03125F);
    for (unsigned window : {0U,37U}) {
        *start=window?125:55;
        for (unsigned i=0;i<rows*heads*128;++i) {
            q[i]=ref[i]=float(int(i%31)-15)*.0625F;
            gate[i]=float(int(i%19)-9)*.125F;
        }
        strix::exec::dense_step::causal_gate<<<dim3(heads,rows),32>>>(ref,gate,cache,start,slots,window,heads,kv);
        strix::cuda::core::sm120::causal_rows<<<dim3(heads,(rows+15)/16),256>>>(q,gate,cache,start,slots,window,heads,kv,rows);
        check(cudaDeviceSynchronize());
        if (std::memcmp(q,ref,rows*heads*128*sizeof(float))) throw std::runtime_error("GQA prefill mismatch");
        for (unsigned i=0;i<rows*heads*128;++i) q[i]=float(int(i%31)-15)*.0625F;
        strix::cuda::core::sm120::tensor_attention<<<dim3(heads,(rows+63)/64),128>>>(
            q,gate,cache,start,slots,window,heads,kv,rows);
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<rows*heads*128;++i)
            if (!(fabsf(q[i]-ref[i])<=.002F)) throw std::runtime_error("tensor GQA mismatch");
    }
    namespace sm=strix::cuda::core::sm120;
    auto partial=buffer<sm::PartialAttention>(heads*16*sm::kv_splits);
    for (unsigned count : {1U,4U,8U,16U}) {
        for (unsigned i=0;i<count*heads*128;++i) q[i]=float(int(i%31)-15)*.0625F;
        sm::split_attention(q,gate,cache,start,slots,37,heads,kv,count,0,partial,nullptr);
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<count*heads*128;++i)
            if (!(fabsf(q[i]-ref[i])<=.001F)) throw std::runtime_error("split GQA mismatch");
    }
    check(cudaFree(partial));
    for (void* p : std::initializer_list<void*>{start,cache,q,ref,gate}) check(cudaFree(p));
}

void check_prefill() {
    namespace sm = strix::cuda::core::nvfp4::sm120;
    constexpr unsigned n=128, rows=128, k=1024;
    auto w=buffer<unsigned>(n*k/8), a=buffer<unsigned>(rows*k/8);
    auto ws=buffer<unsigned>(n*k/64), as=buffer<unsigned>(rows*k/64);
    auto scales=buffer<__half>(n*k/256), offsets=buffer<__half>(n*k/256);
    auto x=buffer<float>(rows*k), y=buffer<float>(rows*n), ref=buffer<float>(rows*n);
    unsigned seed=17;
    auto next=[&] { return seed=1664525U*seed+1013904223U; };
    for (unsigned i=0;i<n*k/8;++i) w[i]=next();
    for (unsigned i=0;i<rows*k/8;++i) a[i]=next();
    for (unsigned i=0;i<n*k/64;++i) ws[i]=0x30303030U+(next()&0x0f0f0f0fU);
    for (unsigned i=0;i<rows*k/64;++i) as[i]=0x30303030U+(next()&0x0f0f0f0fU);
    for (unsigned i=0;i<n*k/256;++i) {
        scales[i]=__float2half(float(next()>>24)*.001F);
        offsets[i]=__float2half(float(next()>>24)*.01F-8.F);
    }
    for (unsigned i=0;i<rows*k;++i) x[i]=float(next()>>16)*.0001F-3.F;
    sm::packed_rows<4><<<dim3(2,rows/32),128>>>(w,ws,a,as,ref,k,rows,.25F);
    sm::project_four<true>(w,ws,nullptr,a,as,y,n,k,rows,1,.25F,nullptr);
    check(cudaDeviceSynchronize());
    if (std::memcmp(y,ref,rows*n*sizeof(float))) throw std::runtime_error("FP4 prefill mismatch");
    for (unsigned count : {1U,4U,8U,16U}) {
        check(cudaMemset(y,0,count*n*sizeof(float)));
        sm::project_four<true>(w,ws,nullptr,a,as,y,n,k,count,1,.25F,nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(y,ref,count*n*sizeof(float))) throw std::runtime_error("FP4 streaming mismatch");
    }
    sm::FourLtRows lt(rows,{{n,k}});
    if (!lt.project(w,ws,a,as,y,n,k,rows,.25F,nullptr)) throw std::runtime_error("missing FP4 plan");
    check(cudaDeviceSynchronize());
    if (std::memcmp(y,ref,rows*n*sizeof(float))) throw std::runtime_error("FP4 scale layout mismatch");
    auto tmp=buffer<unsigned char>(rows*k/2+rows*k/16);
    strix::exec::dense_step::quantize<<<rows*k/16,16>>>(x,nullptr,16,.00390625F,tmp,tmp+rows*k/2);
    sm::pack_groups<<<rows*k/256,128>>>(x,reinterpret_cast<unsigned char*>(a),
        reinterpret_cast<unsigned char*>(as),rows*k/2,.00390625F);
    check(cudaDeviceSynchronize());
    if (std::memcmp(tmp,a,rows*k/2) || std::memcmp(tmp+rows*k/2,as,rows*k/16))
        throw std::runtime_error("activation packing mismatch");
    check(cudaFree(tmp));
    for (unsigned parts : {1U,2U}) {
        sm::fractional_rows<<<dim3(2,rows/16),128>>>(reinterpret_cast<unsigned char*>(w),scales,offsets,x,ref,k,rows,parts);
        sm::project_four<false>(w,scales,offsets,x,nullptr,y,n,k,rows,parts,1.F,nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(y,ref,rows*n*sizeof(float))) throw std::runtime_error("INT4 prefill mismatch");
        for (unsigned count : {1U,4U,8U,13U,16U}) {
            check(cudaMemset(y,0,count*n*sizeof(float)));
            sm::project_four<false>(w,scales,offsets,x,nullptr,y,n,k,count,parts,1.F,nullptr);
            check(cudaDeviceSynchronize());
            if (std::memcmp(y,ref,count*n*sizeof(float))) throw std::runtime_error("INT4 verify mismatch");
        }
    }
    // Verify W4A8 INT8 Tensor Core fast path: exact scale/int8 match + R=1..128 bit-exact parity + exact FP64 ref.
    {
        auto q8=buffer<std::int8_t>(rows*k);
        auto xsc=buffer<float>(rows);
        auto xgs=buffer<int>(rows*(k/256U));
        auto qref=buffer<float>(rows*k);
        auto ref128=buffer<float>(rows*n);
        strix::exec::dense_step::quantize<<<rows,256>>>(x,qref,k,0.F);
        sm::quantize_a8_rows(x,q8,xsc,xgs,k,rows,nullptr);
        check(cudaDeviceSynchronize());
        for (unsigned r=0; r<rows; ++r) {
            for (unsigned i=0; i<k; ++i) {
                float got = float(q8[r*k+i]) * xsc[r];
                if (got != qref[r*k+i]) throw std::runtime_error("INT4 A8 quantize mismatch");
            }
        }
        for (unsigned parts : {1U,2U}) {
            sm::project_fractional_a8(w,scales,offsets,q8,xsc,xgs,ref128,n,k,rows,parts,nullptr);
            check(cudaDeviceSynchronize());
            for (unsigned r : {0U,1U,7U,13U,15U,16U,31U,63U,127U}) {
                for (unsigned col=0; col<n; ++col) {
                    double acc=0.0;
                    unsigned panel=k/parts;
                    for (unsigned p=0; p<parts; ++p) {
                        for (unsigned pk=0; pk<panel; ++pk) {
                            std::size_t wi=(std::size_t{p}*n+col)*panel+pk;
                            unsigned nib=(w[wi/8U]>>(4U*(wi&7U)))&15U;
                            float sc=__half2float(scales[wi/256U]);
                            float off=__half2float(offsets[wi/256U]);
                            acc+=double((float(nib)+off)*sc)*double(qref[r*k+p*panel+pk]);
                        }
                    }
                    float expect=strix::weight::scalar_float::bf16_round(float(acc));
                    if (ref128[r*n+col]!=expect) throw std::runtime_error("INT4 A8 MMA exactness mismatch");
                }
            }
            for (unsigned count : {1U,4U,8U,13U,16U,17U,24U,32U,64U}) {
                check(cudaMemset(y,0,count*n*sizeof(float)));
                sm::quantize_a8_rows(x,q8,xsc,xgs,k,count,nullptr);
                sm::project_fractional_a8(w,scales,offsets,q8,xsc,xgs,y,n,k,count,parts,nullptr);
                check(cudaDeviceSynchronize());
                if (std::memcmp(y,ref128,count*n*sizeof(float))) throw std::runtime_error("INT4 A8 R=1..128 parity mismatch");
            }
        }
        // Verify bit-exact parity of fused SM120 norm/residual/swiglu + A8/NVFP4 pack kernels.
        {
            constexpr unsigned fr = 4U, fw = 1024U;
            auto* fx_ref = buffer<float>(fr * fw);
            auto* fy_ref = buffer<float>(fr * fw);
            auto* fx_got = buffer<float>(fr * fw);
            auto* fy_got = buffer<float>(fr * fw);
            auto* fu_in  = buffer<float>(fr * fw);
            auto* fw1    = buffer<unsigned short>(fw);
            auto* fw2    = buffer<unsigned short>(fw);
            auto* q8_ref = buffer<std::int8_t>(fr * fw);
            auto* q8_got = buffer<std::int8_t>(fr * fw);
            auto* sc_ref = buffer<float>(fr);
            auto* sc_got = buffer<float>(fr);
            auto* gs_ref = buffer<int>(fr * (fw / 256U));
            auto* gs_got = buffer<int>(fr * (fw / 256U));
            auto* rmax   = buffer<unsigned>(fr);
            auto* pk_ref = buffer<unsigned char>(fr * (fw / 2U));
            auto* bk_ref = buffer<unsigned char>(fr * (fw / 16U));
            auto* pk_got = buffer<unsigned char>(fr * (fw / 2U));
            auto* bk_got = buffer<unsigned char>(fr * (fw / 16U));
            for (unsigned i = 0; i < fr * fw; ++i) {
                fx_ref[i] = fx_got[i] = float(int((i * 19U) % 41U) - 20) * 0.0625F;
                fy_ref[i] = fy_got[i] = float(int((i * 13U) % 37U) - 18) * 0.0625F;
                fu_in[i]  = float(int((i * 23U) % 29U) - 14) * 0.0625F;
            }
            for (unsigned i = 0; i < fw; ++i) {
                fw1[i] = static_cast<unsigned short>(0x3c00U + ((i * 7U) & 0x1ffU));
                fw2[i] = static_cast<unsigned short>(0x3c00U + ((i * 11U) & 0x1ffU));
            }
            // 1) norm_a8_rows vs op::norm + quantize_a8_rows
            strix::exec::dense_step::norm<<<fr, 256>>>(fx_ref, fy_ref, fw1, fw, 1e-5F, true, false, 1.F);
            sm::quantize_a8_rows(fy_ref, q8_ref, sc_ref, gs_ref, fw, fr, nullptr);
            sm::norm_a8_rows(fx_got, fy_got, fw1, q8_got, sc_got, gs_got, fw, 1e-5F, fr, nullptr);
            check(cudaDeviceSynchronize());
            if (std::memcmp(q8_ref, q8_got, fr * fw) || std::memcmp(sc_ref, sc_got, fr * sizeof(float)) ||
                std::memcmp(gs_ref, gs_got, fr * (fw / 256U) * sizeof(int)))
                throw std::runtime_error("norm_a8_rows mismatch");
            // 2) norm_pack_groups vs op::norm + pack_groups
            sm::pack_groups<<<(fr * fw / 2U + 127U) / 128U, 128>>>(fy_ref, pk_ref, bk_ref, fr * fw / 2U, 0x1p-8F);
            sm::norm_pack_groups<<<fr, 256>>>(fx_got, fw1, fw, 1e-5F, pk_got, bk_got, 0x1p-8F);
            check(cudaDeviceSynchronize());
            if (std::memcmp(pk_ref, pk_got, fr * fw / 2U) || std::memcmp(bk_ref, bk_got, fr * fw / 16U))
                throw std::runtime_error("norm_pack_groups mismatch");
            // 3) norm_residual_prenorm_a8_rows & norm_residual_prenorm_pack_groups
            for (unsigned i = 0; i < fr * fw; ++i) {
                fx_ref[i] = fx_got[i] = float(int((i * 19U) % 41U) - 20) * 0.0625F;
                fy_ref[i] = fy_got[i] = float(int((i * 13U) % 37U) - 18) * 0.0625F;
            }
            strix::exec::dense_step::norm<<<fr, 256>>>(fy_ref, fx_ref, fw1, fw, 1e-8F, true, true, 1.F);
            strix::exec::dense_step::norm<<<fr, 256>>>(fx_ref, fy_ref, fw2, fw, 1e-5F, true, false, 1.F);
            sm::quantize_a8_rows(fy_ref, q8_ref, sc_ref, gs_ref, fw, fr, nullptr);
            sm::pack_groups<<<(fr * fw / 2U + 127U) / 128U, 128>>>(fy_ref, pk_ref, bk_ref, fr * fw / 2U, 0x1p-8F);
            sm::norm_residual_prenorm_a8_rows(fy_got, fx_got, fw1, fw2, q8_got, sc_got, gs_got, fw, 1e-8F, 1e-5F, fr, nullptr, rmax);
            check(cudaDeviceSynchronize());
            if (std::memcmp(fx_ref, fx_got, fr * fw * sizeof(float)) ||
                std::memcmp(q8_ref, q8_got, fr * fw) || std::memcmp(sc_ref, sc_got, fr * sizeof(float)) ||
                std::memcmp(gs_ref, gs_got, fr * (fw / 256U) * sizeof(int)))
                throw std::runtime_error("norm_residual_prenorm_a8_rows mismatch");
            for (unsigned i = 0; i < fr * fw; ++i) {
                fx_got[i] = float(int((i * 19U) % 41U) - 20) * 0.0625F;
                fy_got[i] = float(int((i * 13U) % 37U) - 18) * 0.0625F;
            }
            sm::norm_residual_prenorm_pack_groups<<<fr, 256>>>(fy_got, fx_got, fw1, fw2, fw, 1e-8F, 1e-5F, pk_got, bk_got, 0x1p-8F);
            check(cudaDeviceSynchronize());
            if (std::memcmp(fx_ref, fx_got, fr * fw * sizeof(float)) ||
                std::memcmp(pk_ref, pk_got, fr * fw / 2U) || std::memcmp(bk_ref, bk_got, fr * fw / 16U))
                throw std::runtime_error("norm_residual_prenorm_pack_groups mismatch");
            // 4) swiglu_a8_rows (multi-CTA) & swiglu_pack_groups
            for (unsigned i = 0; i < fr * fw; ++i) fx_ref[i] = fx_got[i] = float(int((i * 17U) % 39U) - 19) * 0.0625F;
            strix::exec::dense_step::swiglu<<<fr * fw / 256U, 256>>>(fx_ref, fu_in);
            sm::quantize_a8_rows(fx_ref, q8_ref, sc_ref, gs_ref, fw, fr, nullptr);
            sm::pack_groups<<<(fr * fw / 2U + 127U) / 128U, 128>>>(fx_ref, pk_ref, bk_ref, fr * fw / 2U, 0x1p-8F);
            sm::swiglu_pack_groups<<<(fr * fw / 2U + 127U) / 128U, 128>>>(fx_got, fu_in, pk_got, bk_got, fr * fw / 2U, 0x1p-8F);
            sm::swiglu_a8_rows(fx_got, fu_in, rmax, q8_got, sc_got, gs_got, fw, fr, nullptr, true);
            check(cudaDeviceSynchronize());
            if (std::memcmp(q8_ref, q8_got, fr * fw) || std::memcmp(sc_ref, sc_got, fr * sizeof(float)) ||
                std::memcmp(gs_ref, gs_got, fr * (fw / 256U) * sizeof(int)) ||
                std::memcmp(pk_ref, pk_got, fr * fw / 2U) || std::memcmp(bk_ref, bk_got, fr * fw / 16U))
                throw std::runtime_error("fused swiglu a8/nvfp4 mismatch");
            for (void* p : std::initializer_list<void*>{fx_ref,fy_ref,fx_got,fy_got,fu_in,fw1,fw2,q8_ref,q8_got,sc_ref,sc_got,gs_ref,gs_got,rmax,pk_ref,bk_ref,pk_got,bk_got})
                check(cudaFree(p));
        }
        // Verify NVFP4 SplitK (k=2048, n=256/1024) bit-exact invariance across R=1,4,8,16,24 + tight parity vs SplitK=1.
        {
            constexpr unsigned sk_k = 2048U, sk_rows = 24U;
            for (unsigned sk_n : {256U, 1024U}) {
                auto* sw = buffer<unsigned>(sk_n * sk_k / 8U);
                auto* sws = buffer<unsigned>(sk_n * sk_k / 64U);
                auto* sa = buffer<unsigned>(sk_rows * sk_k / 8U);
                auto* sas = buffer<unsigned>(sk_rows * sk_k / 64U);
                auto* sy_ref = buffer<float>(sk_rows * sk_n);
                auto* sy24 = buffer<float>(sk_rows * sk_n);
                auto* sy = buffer<float>(sk_rows * sk_n);
                for (unsigned i = 0; i < sk_n * sk_k / 8U; ++i) sw[i] = next();
                for (unsigned i = 0; i < sk_n * sk_k / 64U; ++i) sws[i] = 0x30303030U + (next() & 0x0f0f0f0fU);
                for (unsigned i = 0; i < sk_rows * sk_k / 8U; ++i) sa[i] = next();
                for (unsigned i = 0; i < sk_rows * sk_k / 64U; ++i) sas[i] = 0x30303030U + (next() & 0x0f0f0f0fU);
                sm::packed_rows<4, true, 4, 1><<<dim3(sk_n / 64U, 1U), 128>>>(sw, sws, sa, sas, sy_ref, sk_k, sk_rows, 0.25F);
                sm::project_four<true>(sw, sws, nullptr, sa, sas, sy24, sk_n, sk_k, sk_rows, 1U, 0.25F, nullptr);
                check(cudaDeviceSynchronize());
                for (unsigned i = 0; i < sk_rows * sk_n; ++i) {
                    const float tol = fmaxf(1e-3F, fabsf(sy_ref[i]) * 0.02F);
                    if (!std::isfinite(sy24[i]) || fabsf(sy24[i] - sy_ref[i]) > tol)
                        throw std::runtime_error("NVFP4 SplitK accuracy mismatch");
                }
                for (unsigned cnt : {1U, 4U, 8U, 16U, 24U}) {
                    check(cudaMemset(sy, 0, cnt * sk_n * sizeof(float)));
                    sm::project_four<true>(sw, sws, nullptr, sa, sas, sy, sk_n, sk_k, cnt, 1U, 0.25F, nullptr);
                    check(cudaDeviceSynchronize());
                    if (std::memcmp(sy, sy24, cnt * sk_n * sizeof(float)))
                        throw std::runtime_error("NVFP4 SplitK R=1..24 invariance mismatch");
                }
                for (void* p : std::initializer_list<void*>{sw, sws, sa, sas, sy_ref, sy24, sy}) check(cudaFree(p));
            }
        }
        check(cudaFree(q8)); check(cudaFree(xsc)); check(cudaFree(xgs)); check(cudaFree(qref)); check(cudaFree(ref128));
    }
    // Verify FourLtFp8Rows precomputed weight scales + reuse=true match dynamic path bit-for-bit.
    {
        auto out_dyn=buffer<float>(rows*n), out_pre=buffer<float>(rows*n);
        sm::FourLtFp8Rows fp8(rows,{{n,k}});
        fp8.project(w,scales,offsets,x,out_dyn,n,k,rows,1U,nullptr);
        fp8.prepare_weight_scales(w,scales,offsets,n,k,1U,nullptr);
        fp8.project(w,scales,offsets,x,out_pre,n,k,rows,1U,nullptr,1.0f,true);
        check(cudaDeviceSynchronize());
        if (std::memcmp(out_dyn,out_pre,rows*n*sizeof(float)))
            throw std::runtime_error("FourLtFp8Rows precomp/reuse mismatch");
        check(cudaFree(out_dyn)); check(cudaFree(out_pre));
    }
    for (void* p : std::initializer_list<void*>{w,a,ws,as,scales,offsets,x,y,ref}) check(cudaFree(p));
}
#endif

void check_batched_gqa_and_dflash() {
    namespace op = strix::exec::dense_step;
    namespace draft = strix::spec::dflash::packed;
    GPU(Stream_t) stream{};
    check(GPU(StreamCreate)(&stream));

    // 1. Batched GQA (store_heads_batched, causal_gate_batched, split_attention_batched / split_gate_batched)
    //    vs solo single-slot store_heads + causal_gate for C=2 and C=4, including ring wrap & noncausal draft block.
    //    Also tests heads=8, kv=2 so split_keys_batched<4> GQA sharing is directly exercised.
    constexpr unsigned heads = 8, kv = 2, capacity = 97;
    constexpr std::size_t slot_stride = std::size_t{capacity} * kv * 256;
    for (unsigned C : {2U, 4U}) {
        const std::vector<unsigned> seg_lens = (C == 2) ? std::vector<unsigned>{3, 7} : std::vector<unsigned>{1, 5, 16, 3};
        const std::vector<unsigned> starts = (C == 2) ? std::vector<unsigned>{12, 93} : std::vector<unsigned>{4, 91, 40, 95};
        unsigned total_rows = 0;
        for (unsigned n : seg_lens) total_rows += n;
        auto* cache_batch = buffer<__half>(static_cast<unsigned>(C * slot_stride));
        auto* cache_solo = buffer<__half>(static_cast<unsigned>(C * slot_stride));
        auto* q_batch = buffer<float>(total_rows * heads * 128);
        auto* q_solo = buffer<float>(total_rows * heads * 128);
        auto* k_in = buffer<float>(total_rows * kv * 128);
        auto* v_in = buffer<float>(total_rows * kv * 128);
        auto* gate = buffer<float>(total_rows * heads * 128);
        auto* rpos = buffer<op::RowPos>(total_rows);
        auto* solo_start = buffer<unsigned>(1);
        for (unsigned window : {0U, 37U}) {
            for (unsigned mode = 0; mode < 2; ++mode) { // 0 = causal, 1 = noncausal block
                for (std::size_t i = 0; i < C * slot_stride; ++i)
                    cache_batch[i] = cache_solo[i] = __float2half(float(int((i * 29) % 61) - 30) * .03125F);
                for (unsigned i = 0; i < total_rows * heads * 128; ++i) {
                    q_batch[i] = q_solo[i] = float(int((i * 17) % 37) - 18) * .0625F;
                    gate[i] = float(int((i * 11) % 23) - 11) * .125F;
                }
                for (unsigned i = 0; i < total_rows * kv * 128; ++i) {
                    k_in[i] = float(int((i * 13) % 29) - 14) * .0625F;
                    v_in[i] = float(int((i * 7) % 19) - 9) * .0625F;
                }
                unsigned off = 0;
                for (unsigned s = 0; s < C; ++s) {
                    unsigned base = window ? starts[s] : (starts[s] % 40);
                    for (unsigned r = 0; r < seg_lens[s]; ++r)
                        rpos[off + r] = op::RowPos{s, base + r, mode ? (base + seg_lens[s]) : 0U};
                    off += seg_lens[s];
                }
                op::store_heads_batched<<<dim3(heads + kv, total_rows), 64, 0, stream>>>(
                    q_batch, k_in, v_in, cache_batch, rpos, slot_stride, capacity, heads, kv,
                    window ? 500000.F : 0.F, !window);
                op::causal_gate_batched<<<dim3(heads, total_rows), 32, 0, stream>>>(
                    q_batch, mode ? nullptr : gate, cache_batch, rpos, slot_stride, capacity, window, heads, kv);
                check(GPU(StreamSynchronize)(stream));

                off = 0;
                for (unsigned s = 0; s < C; ++s) {
                    unsigned base = window ? starts[s] : (starts[s] % 40);
                    *solo_start = base;
                    op::store_heads<<<dim3(heads + kv, seg_lens[s]), 64, 0, stream>>>(
                        q_solo + off * heads * 128, k_in + off * kv * 128, v_in + off * kv * 128,
                        cache_solo + s * slot_stride, solo_start, capacity, heads, kv,
                        window ? 500000.F : 0.F, !window);
                    op::causal_gate<<<dim3(heads, seg_lens[s]), 32, 0, stream>>>(
                        q_solo + off * heads * 128, mode ? nullptr : (gate + off * heads * 128),
                        cache_solo + s * slot_stride, solo_start, capacity, window, heads, kv,
                        mode ? seg_lens[s] : 0U);
                    check(GPU(StreamSynchronize)(stream));
                    off += seg_lens[s];
                }
                if (std::memcmp(cache_batch, cache_solo, C * slot_stride * sizeof(__half)) != 0)
                    throw std::runtime_error("batched GQA KV slab mismatch / cross-slot contamination");
                if (std::memcmp(q_batch, q_solo, total_rows * heads * 128 * sizeof(float)) != 0)
                    throw std::runtime_error("batched GQA attention output mismatch vs solo");
#ifdef STRIX_PACKED_ROWS_SM120
                namespace sm = strix::cuda::core::sm120;
                auto* partial = buffer<sm::PartialAttention>(heads * total_rows * sm::kv_splits);
                for (unsigned i = 0; i < total_rows * heads * 128; ++i)
                    q_batch[i] = q_solo[i] = float(int((i * 17) % 37) - 18) * .0625F;
                sm::split_attention_batched(q_batch, mode ? nullptr : gate, cache_batch, rpos, slot_stride,
                    capacity, window, heads, kv, total_rows, partial, stream);
                check(GPU(StreamSynchronize)(stream));
                off = 0;
                for (unsigned s = 0; s < C; ++s) {
                    unsigned base = window ? starts[s] : (starts[s] % 40);
                    *solo_start = base;
                    sm::split_attention(q_solo + off * heads * 128, mode ? nullptr : (gate + off * heads * 128),
                        cache_solo + s * slot_stride, solo_start, capacity, window, heads, kv,
                        seg_lens[s], mode ? seg_lens[s] : 0U, partial, stream);
                    check(GPU(StreamSynchronize)(stream));
                    off += seg_lens[s];
                }
                if (std::memcmp(q_batch, q_solo, total_rows * heads * 128 * sizeof(float)) != 0)
                    throw std::runtime_error("SM120 split_attention_batched mismatch vs solo");
                check(GPU(Free)(partial));
#endif
            }
        }
        for (void* p : std::initializer_list<void*>{cache_batch, cache_solo, q_batch, q_solo, k_in, v_in, gate, rpos, solo_start})
            check(GPU(Free)(p));
    }

    // 2. 128-step autoregressive GPU decode loop: C=2 & C=4 batched vs C=1 solo = 128/128 exact IDs per slot!
    constexpr unsigned kVocab = 512, kHeads = 4, kKv = 2, kCap = 160, kWin = 48, kSteps = 128;
    constexpr std::size_t kSlab = std::size_t{kCap} * kKv * 256;
    auto* w_codes = buffer<unsigned>(kVocab * 512 / 8);
    auto* w_scales = buffer<__half>(kVocab * 512 / 256);
    auto* w_offsets = buffer<__half>(kVocab * 512 / 256);
    unsigned rng = 42;
    auto lcg = [&] { return rng = rng * 1664525U + 1013904223U; };
    for (unsigned i = 0; i < kVocab * 512 / 8; ++i) w_codes[i] = lcg();
    for (unsigned i = 0; i < kVocab * 512 / 256; ++i) {
        w_scales[i] = __float2half(0.0625F + float(lcg() & 7U) * 0.015625F);
        w_offsets[i] = __float2half(-7.5F + float(lcg() & 3U) * 0.25F);
    }
    auto run_solo_128 = [&](unsigned seed_tok, unsigned init_pos) {
        auto* cache = buffer<__half>(static_cast<unsigned>(kSlab));
        auto* q = buffer<float>(kHeads * 128);
        auto* k = buffer<float>(kKv * 128);
        auto* v = buffer<float>(kKv * 128);
        auto* g = buffer<float>(kHeads * 128);
        auto* logits = buffer<float>(kVocab);
        auto* start_buf = buffer<unsigned>(1);
        auto* argmax_buf = buffer<unsigned>(1);
        for (std::size_t i = 0; i < kSlab; ++i) cache[i] = __float2half(0.F);
        std::vector<unsigned> ids;
        ids.reserve(kSteps);
        unsigned tok = seed_tok;
        for (unsigned step = 0; step < kSteps; ++step) {
            *start_buf = init_pos + step;
            for (unsigned i = 0; i < kHeads * 128; ++i) {
                q[i] = float(int((tok * 31 + i * 7) % 41) - 20) * 0.03125F;
                g[i] = float(int((tok * 13 + i * 5) % 17) - 8) * 0.125F;
            }
            for (unsigned i = 0; i < kKv * 128; ++i) {
                k[i] = float(int((tok * 19 + i * 3) % 37) - 18) * 0.03125F;
                v[i] = float(int((tok * 23 + i * 11) % 29) - 14) * 0.03125F;
            }
            op::store_heads<<<dim3(kHeads + kKv, 1), 64, 0, stream>>>(q, k, v, cache, start_buf, kCap, kHeads, kKv, 500000.F, false);
            op::causal_gate<<<dim3(kHeads, 1), 32, 0, stream>>>(q, g, cache, start_buf, kCap, kWin, kHeads, kKv);
            strix::weight::packed_four_tile<false, 1><<<dim3(kVocab / 4, 1), 128, 0, stream>>>(
                reinterpret_cast<uint4*>(w_codes), w_scales, w_offsets, 1.F, q, logits, 512, 1, true);
            op::capped_argmax<<<1, 256, 0, stream>>>(logits, kVocab, 0.19611614F, 20.F, argmax_buf);
            check(GPU(StreamSynchronize)(stream));
            tok = *argmax_buf;
            ids.push_back(tok);
        }
        for (void* p : std::initializer_list<void*>{cache, q, k, v, g, logits, start_buf, argmax_buf})
            check(GPU(Free)(p));
        return ids;
    };
    for (unsigned C : {2U, 4U}) {
        std::vector<unsigned> seed_toks(C), init_pos(C);
        std::vector<std::vector<unsigned>> solo_ids(C);
        for (unsigned s = 0; s < C; ++s) {
            seed_toks[s] = 17 + s * 73;
            init_pos[s] = 5 + s * 11;
            solo_ids[s] = run_solo_128(seed_toks[s], init_pos[s]);
        }
        auto* cache = buffer<__half>(static_cast<unsigned>(C * kSlab));
        auto* q = buffer<float>(C * kHeads * 128);
        auto* k = buffer<float>(C * kKv * 128);
        auto* v = buffer<float>(C * kKv * 128);
        auto* g = buffer<float>(C * kHeads * 128);
        auto* logits = buffer<float>(C * kVocab);
        auto* rpos = buffer<op::RowPos>(C);
        auto* argmax_buf = buffer<unsigned>(C);
        for (std::size_t i = 0; i < C * kSlab; ++i) cache[i] = __float2half(0.F);
        std::vector<unsigned> cur = seed_toks;
        for (unsigned step = 0; step < kSteps; ++step) {
            for (unsigned s = 0; s < C; ++s) {
                rpos[s] = op::RowPos{s, init_pos[s] + step, 0U};
                for (unsigned i = 0; i < kHeads * 128; ++i) {
                    q[s * kHeads * 128 + i] = float(int((cur[s] * 31 + i * 7) % 41) - 20) * 0.03125F;
                    g[s * kHeads * 128 + i] = float(int((cur[s] * 13 + i * 5) % 17) - 8) * 0.125F;
                }
                for (unsigned i = 0; i < kKv * 128; ++i) {
                    k[s * kKv * 128 + i] = float(int((cur[s] * 19 + i * 3) % 37) - 18) * 0.03125F;
                    v[s * kKv * 128 + i] = float(int((cur[s] * 23 + i * 11) % 29) - 14) * 0.03125F;
                }
            }
            op::store_heads_batched<<<dim3(kHeads + kKv, C), 64, 0, stream>>>(
                q, k, v, cache, rpos, kSlab, kCap, kHeads, kKv, 500000.F, false);
            op::causal_gate_batched<<<dim3(kHeads, C), 32, 0, stream>>>(
                q, g, cache, rpos, kSlab, kCap, kWin, kHeads, kKv);
            if (C == 4) {
                strix::weight::packed_four_tile<false, 4><<<dim3(kVocab / 4, 1), 128, 0, stream>>>(
                    reinterpret_cast<uint4*>(w_codes), w_scales, w_offsets, 1.F, q, logits, 512, 1, true);
            } else {
                strix::weight::packed_four_tile<false, 1><<<dim3(kVocab / 4, C), 128, 0, stream>>>(
                    reinterpret_cast<uint4*>(w_codes), w_scales, w_offsets, 1.F, q, logits, 512, 1, true);
            }
            op::capped_argmax<<<C, 256, 0, stream>>>(logits, kVocab, 0.19611614F, 20.F, argmax_buf);
            check(GPU(StreamSynchronize)(stream));
            for (unsigned s = 0; s < C; ++s) {
                cur[s] = argmax_buf[s];
                if (cur[s] != solo_ids[s][step])
                    throw std::runtime_error("128-step batched GPU decode diverged from C=1 solo");
            }
        }
        for (void* p : std::initializer_list<void*>{cache, q, k, v, g, logits, rpos, argmax_buf})
            check(GPU(Free)(p));
    }
    for (void* p : std::initializer_list<void*>{w_codes, w_scales, w_offsets}) check(GPU(Free)(p));

    // 3. Batched DFlash-2 shortlist_batched + select_path_batched + verify_prefix_batched at C=4 vs solo (blk=16, 24).
    for (unsigned blk : {16U, 24U}) {
    constexpr unsigned C = 4, small_v = 256;
    const unsigned steps = blk - 1U;
    auto* d_logits_b = buffer<float>(C * blk * small_v);
    auto* d_logits_s = buffer<float>(C * blk * small_v);
    auto* ids_b = buffer<unsigned>(C * steps * 16);
    auto* ids_s = buffer<unsigned>(C * steps * 16);
    auto* unary_b = buffer<float>(C * steps * 16);
    auto* unary_s = buffer<float>(C * steps * 16);
    auto* hidden = buffer<float>(C * blk * 256);
    auto* pred = buffer<std::uint16_t>(small_v * 256);
    auto* succ = buffer<std::uint16_t>(small_v * 256);
    auto* toks_b = buffer<unsigned>(C * blk);
    auto* toks_s = buffer<unsigned>(C * blk);
    for (unsigned i = 0; i < C * blk * small_v; ++i)
        d_logits_b[i] = d_logits_s[i] = float(int((i * 43) % 211) - 105) * 0.0625F;
    for (unsigned i = 0; i < C * blk * 256; ++i)
        hidden[i] = float(int((i * 19) % 31) - 15) * 0.03125F;
    for (unsigned i = 0; i < small_v * 256; ++i) {
        pred[i] = static_cast<std::uint16_t>(0x3c00U + ((i * 7) & 0x3ffU));
        succ[i] = static_cast<std::uint16_t>(0x3c00U + ((i * 11) & 0x3ffU));
    }
    for (unsigned b = 0; b < C; ++b) {
        toks_b[b * blk] = toks_s[b * blk] = (b * 37 + 5) % small_v;
        for (unsigned r = 1; r < blk; ++r) toks_b[b * blk + r] = toks_s[b * blk + r] = 0;
    }
    draft::shortlist_batched<<<dim3(C * steps, 1), 256, 0, stream>>>(
        d_logits_b, small_v, 1.F, 0.F, ids_b, unary_b, blk);
    draft::select_path_batched<<<C, 512, 0, stream>>>(ids_b, unary_b, hidden, pred, succ, toks_b, steps, blk);
    for (unsigned b = 0; b < C; ++b) {
        draft::shortlist<<<steps, 256, 0, stream>>>(
            d_logits_s + b * blk * small_v, small_v, 1.F, 0.F,
            ids_s + b * steps * 16, unary_s + b * steps * 16);
        draft::select_path<<<1, 512, 0, stream>>>(
            ids_s + b * steps * 16, unary_s + b * steps * 16, hidden + b * blk * 256,
            pred, succ, toks_s + b * blk, steps);
    }
    check(GPU(StreamSynchronize)(stream));
    if (std::memcmp(toks_b, toks_s, C * blk * sizeof(unsigned)) != 0)
        throw std::runtime_error("batched DFlash select_path mismatch vs solo");

    auto* res_b = buffer<unsigned>(C * blk);
    auto* res_s = buffer<unsigned>(blk + 1);
    auto* offsets = buffer<unsigned>(C);
    auto* counts = buffer<unsigned>(C);
    auto* kept_b = buffer<unsigned>(C);
    auto* stops = buffer<unsigned>(2);
    stops[0] = 1; stops[1] = 250;
    for (unsigned b = 0; b < C; ++b) {
        offsets[b] = b * blk;
        counts[b] = blk;
        for (unsigned r = 0; r < blk; ++r)
            res_b[b * blk + r] = (r < b * 3 + 2) ? toks_b[b * blk + r + 1] : 99;
    }
    draft::verify_prefix_batched<<<C, 1, 0, stream>>>(toks_b, res_b, offsets, counts, kept_b, stops);
    check(GPU(StreamSynchronize)(stream));
    for (unsigned b = 0; b < C; ++b) {
        std::memcpy(res_s, res_b + b * blk, blk * sizeof(unsigned));
        draft::verify_prefix<<<1, 1, 0, stream>>>(toks_b + b * blk + 1, res_s, blk, stops);
        check(GPU(StreamSynchronize)(stream));
        if (kept_b[b] != res_s[blk])
            throw std::runtime_error("batched DFlash verify_prefix mismatch vs solo");
    }
    for (void* p : std::initializer_list<void*>{d_logits_b, d_logits_s, ids_b, ids_s, unary_b, unary_s,
            hidden, pred, succ, toks_b, toks_s, res_b, res_s, offsets, counts, kept_b, stops})
        check(GPU(Free)(p));
    }
    check(GPU(StreamDestroy)(stream));
}
} // namespace

int main() try {
#ifdef STRIX_PACKED_ROWS_SM120
    check_prefill();
    check_attention();
#endif
    check_batched_gqa_and_dflash();
    constexpr unsigned k = 6656, n = 8, tokens = 16;
    auto* codes = buffer<unsigned>(k*n/8);
    auto* scales = buffer<__half>(k*n/256);
    auto* offsets = buffer<__half>(k*n/256);
    auto* blocks = buffer<std::uint8_t>(k*n/16);
    auto* x = buffer<float>(k*tokens);
    auto* y = buffer<float>(n*tokens*4);
    auto* pos=buffer<unsigned>(1);
    auto* cache=buffer<__half>(20*256);
    auto* query=buffer<float>(tokens*128);
    auto* key=buffer<float>(tokens*128);
    auto* value=buffer<float>(tokens*128);
    auto* gate=buffer<float>(tokens*128);
    auto* winner=buffer<unsigned>(tokens);
    for (unsigned i=0; i<20*256; ++i) cache[i]=__float2half(0);
    for (unsigned i=0; i<tokens*128; ++i) {
        key[i]=gate[i]=0;
        value[i]=float(2*(i/128+1));
    }
    for (unsigned i = 0; i < k*n/8; ++i) codes[i] = 0x76543210U;
    for (unsigned i = 0; i < k*n/256; ++i) {
        scales[i] = __float2half(i % 2 ? .5F : 1.F);
        offsets[i] = __float2half(-.25F);
    }
    for (unsigned i = 0; i < k*n/16; ++i) blocks[i] = 0x38;
    for (unsigned i = 0; i < k*tokens; ++i) x[i] = static_cast<float>(i / k + 1);
#ifdef STRIX_PACKED_ROWS_SM120
    // Distinct row scales exercise both halves of each MMA fragment.
    auto* tiled=buffer<float>(tokens*128);
    auto* fractional=buffer<float>(tokens*64);
    auto* a=buffer<unsigned>(64*8);
    auto* sa=buffer<unsigned>(64);
    auto* b=buffer<unsigned>(tokens*8);
    auto* sb=buffer<unsigned>(tokens);
    auto* mma=buffer<float>(64*(tokens+1));
    for (unsigned i=0; i<64; ++i) {
        sa[i]=(i%2?0x38383838U:0x30303030U);
        for (unsigned j=0; j<8; ++j) a[i*8+j]=(i%16<8?0x22222222U:0x44444444U);
    }
    for (unsigned i=0; i<tokens; ++i) {
        sb[i]=i%2?0x30303030U:0x38383838U;
        for (unsigned j=0; j<8; ++j) b[i*8+j]=i<8?0x22222222U:0x44444444U;
    }
#endif
    GPU(Stream_t) stream{};
    GPU(Graph_t) graph{};
    GPU(GraphExec_t) exec{};
    check(GPU(StreamCreate)(&stream));
    check(GPU(StreamBeginCapture)(stream,GPU(StreamCaptureModeGlobal)));
    strix::weight::packed_four_project<false><<<dim3(2,tokens),128,0,stream>>>(
        codes,scales,offsets,1,x,y,k);
    strix::weight::packed_four_project<true><<<dim3(2,tokens),128,0,stream>>>(
        codes,blocks,nullptr,.5F,x,y+n*tokens,k);
    strix::weight::packed_four_tile<false,4><<<dim3(2,tokens/4),128,0,stream>>>(
        reinterpret_cast<uint4*>(codes),scales,offsets,1,x,y+2*n*tokens,k,1);
    strix::weight::packed_four_tile<true,1><<<dim3(2,tokens),128,0,stream>>>(
        reinterpret_cast<uint4*>(codes),blocks,nullptr,.5F,x,y+3*n*tokens,k,1);
    namespace op=strix::exec::dense_step;
    op::store_heads<<<dim3(2,tokens),64,0,stream>>>(query,key,value,cache,pos,20,1,1,500000,false);
    op::causal_gate<<<dim3(1,tokens),32,0,stream>>>(query,gate,cache,pos,20,4,1,1);
    op::capped_argmax<<<tokens,256,0,stream>>>(query,128,.19611614F,20,winner);
#ifdef STRIX_PACKED_ROWS_SM120
    strix::cuda::core::sm120::causal_rows<<<dim3(1,1),256,0,stream>>>(tiled,gate,cache,pos,20,4,1,1,tokens-1);
    // Two 256-column panels, with a different scale per output channel.
    strix::cuda::core::nvfp4::sm120::fractional_rows<<<1,128,0,stream>>>(
        reinterpret_cast<unsigned char*>(codes),scales,offsets,x,fractional,512,tokens,2);
    strix::cuda::core::nvfp4::sm120::packed_rows<2><<<1,128,0,stream>>>(a,sa,b,sb,mma,64,tokens,.25F);
    strix::cuda::core::nvfp4::sm120::packed_rows<<<1,128,0,stream>>>(a,sa,b,sb,mma+64*tokens,64,1,.25F);
#endif
    check(GPU(StreamEndCapture)(stream,&graph));
    check(GPU(GraphInstantiate)(&exec,graph,nullptr,nullptr,0));
    for (unsigned pass = 0; pass < 2; ++pass) {
        // Replay after keeping only the first two rows, across wrap.
        *pos=18+pass*2;
        for (unsigned i=0; i<tokens*128; ++i) query[i]=0;
#ifdef STRIX_PACKED_ROWS_SM120
        for (unsigned i=0; i<tokens*128; ++i) tiled[i]=0;
#endif
        x[0] = 1 + static_cast<float>(pass);
        check(GPU(GraphLaunch)(exec,stream));
        check(GPU(StreamSynchronize)(stream));
#ifdef STRIX_PACKED_ROWS_SM120
        for (unsigned i=0; i<(tokens-1)*128; ++i)
            if (tiled[i]!=query[i]) throw std::runtime_error("tiled GQA rollback mismatch");
        for (unsigned r=0; r<tokens; ++r)
            for (unsigned i=0; i<64; ++i) {
                float sum=0;
                for (unsigned j=0; j<512; ++j)
                    sum+=(float(j%8)-.25F)*x[r*512+j];
                if (fractional[r*64+i]!=strix::weight::scalar_float::bf16_round(sum*(i%2?.5F:1.F)))
                    throw std::runtime_error("fractional MMA panel mismatch");
            }
#endif
        if (query[0]!=(pass?1.F:.25F) || query[15*128]!=14.5F || winner[0]!=0)
            throw std::runtime_error("GQA rollback or argmax mismatch");
        for (unsigned i = 0; i < n*tokens; ++i) {
            for (unsigned part=0; part<2; ++part) {
                auto j=i+part*n*tokens;
                if (y[j+2*n*tokens]!=strix::weight::scalar_float::bf16_round(y[j]))
                    throw std::runtime_error("tiled projection mismatch");
            }
            const float m = static_cast<float>(i/n + 1);
            const float correction = i < n ? .25F * static_cast<float>(pass) : 0;
            if (y[i] != k * 3.25F * .75F * m - correction ||
                y[n*tokens+i] != k * 18.F / 16.F * m)
                throw std::runtime_error("packed projection mismatch");
        }
    }
#ifdef STRIX_PACKED_ROWS_SM120
    for (unsigned r=0; r<=tokens; ++r)
        for (unsigned i=0; i<64; ++i) {
            unsigned row=r%tokens;
            float expected=16.F*(i%2?1.F:.5F)*(i%16<8?1.F:2.F)*(row%2?.5F:1.F)*(row<8?1.F:2.F);
            if (mma[64*r+i]!=expected) throw std::runtime_error("native FP4 projection mismatch");
        }
    for (void* p : std::initializer_list<void*>{a,sa,b,sb,mma,tiled,fractional}) check(GPU(Free)(p));
#endif
#if defined(__HIPCC__)
    {
        namespace draft=strix::spec::dflash::packed;
        // Tied maxima across uneven chunk boundaries must resolve to
        // the same ordered token ids as a single vocabulary scan.
        constexpr unsigned size=202048, choices=draft::chunks*16;
        auto* logits=buffer<float>(3*size);
        auto* scores=buffer<float>(choices+32);
        auto* ids=buffer<unsigned>(choices+32);
        for (unsigned j=0; j<size; ++j)
            logits[j+size]=logits[j+size*2]=float((j*37)%509);
        draft::shortlist<<<1,256,0,stream>>>(logits,size,.01F,8,ids,scores);
        draft::shortlist<<<dim3(1,draft::chunks),256,0,stream>>>(
            logits+size,size,.01F,8,ids+32,scores+32);
        draft::shortlist<true><<<1,256,0,stream>>>(
            scores+32,choices,1,1,ids+16,scores+16,ids+32);
        check(hipStreamSynchronize(stream));
        for (unsigned j=0; j<16; ++j)
            if (ids[j]!=ids[j+16] || scores[j]!=scores[j+16] || (j && ids[j]<=ids[j-1]))
                throw std::runtime_error("partitioned shortlist mismatch");
        // Split the vocabulary at the TP2 64-row boundary, pack/unpack each
        // rank's top-16, and verify bitwise agreement with the full scan.
        constexpr unsigned split=101056U, right_n=size-split;
        auto* left_logits=buffer<float>(2*split);
        auto* right_logits=buffer<float>(2*right_n);
        auto* wire_l=buffer<float>(32);
        auto* wire_r=buffer<float>(32);
        for (unsigned j=0; j<split; ++j) left_logits[split+j]=float((j*37)%509);
        for (unsigned j=0; j<right_n; ++j) right_logits[right_n+j]=float(((split+j)*37)%509);
        draft::shortlist<<<dim3(1,draft::chunks),256,0,stream>>>(
            left_logits,split,.01F,8,ids+32,scores+32,nullptr,nullptr,0);
        draft::shortlist<true><<<1,256,0,stream>>>(scores+32,choices,1,1,ids+16,scores+16,ids+32);
        strix::dist::pack_shortlist<<<1,256,0,stream>>>(scores+16,ids+16,wire_l,16);
        draft::shortlist<<<dim3(1,draft::chunks),256,0,stream>>>(
            right_logits,right_n,.01F,8,ids+32,scores+32,nullptr,nullptr,split);
        draft::shortlist<true><<<1,256,0,stream>>>(scores+32,choices,1,1,ids+16,scores+16,ids+32);
        strix::dist::pack_shortlist<<<1,256,0,stream>>>(scores+16,ids+16,wire_r,16);
        strix::dist::unpack_shortlist<<<1,256,0,stream>>>(wire_l,wire_r,scores+32,ids+32,1,16);
        draft::shortlist<true><<<1,256,0,stream>>>(scores+32,32,1,1,ids+16,scores+16,ids+32);
        check(hipStreamSynchronize(stream));
        for (unsigned j=0; j<16; ++j)
            if (ids[j]!=ids[j+16] || scores[j]!=scores[j+16])
                throw std::runtime_error("TP2 sharded shortlist mismatch");
        check(hipFree(wire_r));
        check(hipFree(wire_l));
        check(hipFree(right_logits));
        check(hipFree(left_logits));
        check(hipFree(logits));
        check(hipFree(scores));
        check(hipFree(ids));
    }
    // Reuse key as a second query buffer after replay. Exercise nonzero
    // scores, gates, a full prefix, and a sliding window across ring wrap.
    for (unsigned i=0; i<20*256; ++i)
        cache[i]=__float2half(float(int((i*37)%101)-50)/32.F);
    auto* partial=buffer<float>(tokens*strix::attn_core::split_decode::gate_workspace);
    auto* starts=buffer<unsigned>(tokens);
    for (unsigned window : {0U,4U}) {
        *pos=window ? 18 : 4;
        for (unsigned i=0; i<tokens*128; ++i) {
            key[i]=query[i]=float(int((i*13)%31)-15)/16.F;
            gate[i]=float(int(i%7)-3)/4.F;
        }
        op::causal_gate<<<dim3(1,tokens),32,0,stream>>>(query,gate,cache,pos,20,window,1,1);
        op::causal_gate<4,4><<<dim3(1,tokens/16),128,0,stream>>>(key,gate,cache,pos,20,window,1,1);
        check(hipStreamSynchronize(stream));
        for (unsigned i=0; i<tokens*128; ++i)
            if (query[i]!=key[i]) throw std::runtime_error("tiled causal attention mismatch");
        // Each committed row must see the same window and partition
        // boundaries as the corresponding row of a speculative block.
        for (unsigned r=0; r<tokens; ++r) starts[r]=*pos+r;
        strix::attn_core::split_decode::split_gate(query,gate,cache,pos,20,window,1,1,tokens,partial,stream);
        for (unsigned r=0; r<tokens; ++r)
            strix::attn_core::split_decode::split_gate(key+r*128,gate+r*128,cache,starts+r,20,window,1,1,1,partial,stream);
        check(hipStreamSynchronize(stream));
        for (unsigned i=0; i<tokens*128; ++i)
            if (query[i]!=key[i]) throw std::runtime_error("partitioned causal attention mismatch");
    }
    check(hipFree(starts));
    check(hipFree(partial));
    int device;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&prop,device));
    if (std::string_view(prop.gcnArchName).starts_with("gfx1151")) {
        // Compare both part layouts on exactly representable operands,
        // including a partial row tile, full 128-row tile, and unrounded TP output.
        constexpr unsigned cols=64, width=512;
        for (unsigned rows : {1U,2U,3U,4U,5U,6U,7U,8U,9U,10U,11U,12U,13U,14U,15U,16U,65U,128U,135U}) {
            auto* dots=buffer<float>(rows*cols*2);
            auto* packed=buffer<float>(rows*width);
            auto* rounded=buffer<float>(rows*cols+1);
            auto* bf16_fused=buffer<unsigned>(rows*(cols/2)+1);
            auto* bf16_ref=buffer<unsigned>(rows*(cols/2));
            rounded[rows*cols]=123.F;
            bf16_fused[rows*(cols/2)]=0xDEADBEEFU;
            for (unsigned j=0; j<cols*width/8; ++j) codes[j]=j*1664525U+1013904223U;
            for (unsigned j=0; j<rows*width; ++j) x[j]=float(int(j%17)-8)*.125F;
            for (unsigned parts : {1U,2U}) {
                strix::weight::packed_four_tile<false,1><<<dim3(cols/4,rows),128,0,stream>>>(
                    reinterpret_cast<uint4*>(codes),scales,offsets,1,x,dots,width,parts,false);
                strix::weight::launch_fractional_fragments(x,packed,width,rows,stream);
                strix::weight::launch_fractional_wmma(
                    codes,scales,offsets,packed,dots+rows*cols,width,rows,parts,false,cols,stream);
                strix::weight::launch_fractional_wmma(
                    codes,scales,offsets,packed,rounded,width,rows,parts,true,cols,stream);
                strix::weight::launch_fractional_wmma_packed_bf16(
                    codes,scales,offsets,packed,reinterpret_cast<float*>(bf16_fused),width,rows,parts,cols,stream);
                if ((rows*(cols/2))%256U==0U) {
                    strix::dist::pack_bf16<<<(rows*(cols/2))/256U,256,0,stream>>>(
                        dots+rows*cols,reinterpret_cast<float*>(bf16_ref));
                }
                check(hipStreamSynchronize(stream));
                if (rounded[rows*cols]!=123.F) throw std::runtime_error("fractional WMMA row tail");
                if (bf16_fused[rows*(cols/2)]!=0xDEADBEEFU)
                    throw std::runtime_error("fractional WMMA packed BF16 row tail");
                for (unsigned j=0; j<rows*cols; ++j) {
                    // A tiny FP32 difference can cross a BF16 midpoint. Bound
                    // the raw dot error and check the epilogue independently.
                    float raw=dots[j+rows*cols];
                    if (!(std::abs(dots[j]-raw)<=0x1p-14F) ||
                        rounded[j]!=strix::weight::scalar_float::bf16_round(raw))
                        throw std::runtime_error("fractional WMMA mismatch");
                }
                for (unsigned j=0; j<rows*(cols/2); ++j) {
                    const unsigned a=static_cast<unsigned>(strix::weight::scalar_float::bf16_encode(dots[rows*cols+2*j]));
                    const unsigned b=static_cast<unsigned>(strix::weight::scalar_float::bf16_encode(dots[rows*cols+2*j+1]));
                    const unsigned expect=a | (b<<16U);
                    if (bf16_fused[j]!=expect ||
                        ((rows*(cols/2))%256U==0U && bf16_fused[j]!=bf16_ref[j]))
                        throw std::runtime_error("fractional WMMA packed BF16 mismatch");
                }
            }
            // Exercise the residual and compare a two-part projection
            // against independent one-row, one-shard launches before rounding.
            for (unsigned j=0; j<rows*width; ++j) x[j]=float(int(j%89)-44)/43.F;
            strix::weight::fractional_fragments<<<rows*width/256,16,0,stream>>>(x,packed,width);
            strix::weight::launch_fractional_wmma(
                codes,scales,offsets,packed,rounded,width,rows,2,false,cols,stream);
            for (unsigned r=0; r<rows; ++r) {
                for (unsigned p=0; p<2; ++p) {
                    unsigned base=p*cols*(width/2);
                    strix::weight::fractional_fragments<<<1,16,0,stream>>>(
                        x+r*width+p*(width/2),packed,width/2);
                    strix::weight::launch_fractional_wmma(codes+base/8,scales+base/256,
                        offsets+base/256,packed,dots+(2*r+p)*cols,width/2,1,1,false,cols,stream);
                }
            }
            check(hipStreamSynchronize(stream));
            for (unsigned r=0; r<rows; ++r)
                for (unsigned c=0; c<cols; ++c) {
                    auto parts=dots+2*r*cols+c;
                    if (rounded[r*cols+c]!=parts[0]+parts[cols])
                        throw std::runtime_error("fractional WMMA shard sum mismatch");
                }
            check(hipFree(bf16_ref));
            check(hipFree(bf16_fused));
            check(hipFree(rounded));
            check(hipFree(packed));
            check(hipFree(dots));
        }
        // Also cover wide n > 256 (Panels=8, Waves=4) packed-BF16 epilogue for full & tail tiles.
        {
            constexpr unsigned wcols=320, wwidth=256;
            auto* wcodes=buffer<unsigned>(wcols*wwidth/8);
            auto* wscales=buffer<__half>(wcols*(wwidth/256));
            auto* woffsets=buffer<__half>(wcols*(wwidth/256));
            for (unsigned j=0; j<wcols*wwidth/8; ++j) wcodes[j]=j*1664525U+1013904223U;
            for (unsigned j=0; j<wcols*(wwidth/256); ++j) {
                wscales[j]=__float2half(0.0625F+0.015625F*float(j%7));
                woffsets[j]=__float2half(-8.F+0.5F*float(j%5));
            }
            for (unsigned rows : {128U, 135U}) {
                auto* wx=buffer<float>(rows*wwidth);
                auto* wpacked=buffer<float>(rows*wwidth);
                auto* wfp32=buffer<float>(rows*wcols);
                auto* wbf16=buffer<unsigned>(rows*(wcols/2)+1);
                auto* wref=buffer<unsigned>(rows*(wcols/2));
                wbf16[rows*(wcols/2)]=0xCAFEBABEU;
                for (unsigned j=0; j<rows*wwidth; ++j) wx[j]=float(int(j%41)-20)*0.0625F;
                strix::weight::launch_fractional_fragments(wx,wpacked,wwidth,rows,stream);
                strix::weight::launch_fractional_wmma(
                    wcodes,wscales,woffsets,wpacked,wfp32,wwidth,rows,1,false,wcols,stream);
                strix::weight::launch_fractional_wmma_packed_bf16(
                    wcodes,wscales,woffsets,wpacked,reinterpret_cast<float*>(wbf16),wwidth,rows,1,wcols,stream);
                if ((rows*(wcols/2))%256U==0U) {
                    strix::dist::pack_bf16<<<(rows*(wcols/2))/256U,256,0,stream>>>(
                        wfp32,reinterpret_cast<float*>(wref));
                }
                check(hipStreamSynchronize(stream));
                if (wbf16[rows*(wcols/2)]!=0xCAFEBABEU)
                    throw std::runtime_error("wide fractional WMMA packed BF16 row tail");
                for (unsigned j=0; j<rows*(wcols/2); ++j) {
                    const unsigned a=static_cast<unsigned>(strix::weight::scalar_float::bf16_encode(wfp32[2*j]));
                    const unsigned b=static_cast<unsigned>(strix::weight::scalar_float::bf16_encode(wfp32[2*j+1]));
                    const unsigned expect=a | (b<<16U);
                    if (wbf16[j]!=expect ||
                        ((rows*(wcols/2))%256U==0U && wbf16[j]!=wref[j]))
                        throw std::runtime_error("wide fractional WMMA packed BF16 mismatch");
                }
                for (void* p : std::initializer_list<void*>{wx,wpacked,wfp32,wbf16,wref}) check(hipFree(p));
            }
            for (void* p : std::initializer_list<void*>{wcodes,wscales,woffsets}) check(hipFree(p));
        }
        // Verify gfx1151 WMMA FP16 prefill attention vs scalar causal_gate across
        // full causal and sliding-window ring-wrapped geometries (including non-64 tail).
        {
            constexpr unsigned w_rows=69, w_heads=4, w_kv=2, w_slots=131;
            auto* w_start=buffer<unsigned>(1);
            auto* w_cache=buffer<__half>(w_slots*w_kv*256);
            auto* w_q=buffer<float>(w_rows*w_heads*128);
            auto* w_ref=buffer<float>(w_rows*w_heads*128);
            auto* w_gate=buffer<float>(w_rows*w_heads*128);
            for (unsigned i=0; i<w_slots*w_kv*256; ++i)
                w_cache[i]=__float2half(float(int(i%47)-23)*0.03125F);
            for (unsigned window : {0U,37U}) {
                *w_start=window ? 125U : 55U;
                for (unsigned i=0; i<w_rows*w_heads*128; ++i) {
                    w_q[i]=w_ref[i]=float(int(i%31)-15)*0.0625F;
                    w_gate[i]=float(int(i%19)-9)*0.125F;
                }
                op::causal_gate<<<dim3(w_heads,w_rows),32,0,stream>>>(
                    w_ref,w_gate,w_cache,w_start,w_slots,window,w_heads,w_kv);
                op::causal_gate_wmma<<<dim3(w_heads,(w_rows+63)/64),128,0,stream>>>(
                    w_q,w_gate,w_cache,w_start,w_slots,window,w_heads,w_kv,w_rows);
                check(hipStreamSynchronize(stream));
                for (unsigned i=0; i<w_rows*w_heads*128; ++i)
                    if (!(std::abs(w_q[i]-w_ref[i])<=0.004F))
                        throw std::runtime_error("gfx1151 causal_gate_wmma mismatch");
            }
            for (void* p : std::initializer_list<void*>{w_start,w_cache,w_q,w_ref,w_gate})
                check(hipFree(p));
        }
        // Verify fused launch_quantized_fractional_fragments is bitwise identical
        // to op::quantize + launch_fractional_fragments (solo and distributed).
        {
            constexpr unsigned q_rows=32, q_width=512;
            auto* q_in=buffer<float>(q_rows*q_width);
            auto* q_tmp=buffer<float>(q_rows*q_width);
            auto* q_ref_packed=buffer<float>(q_rows*q_width);
            auto* q_fused_packed=buffer<float>(q_rows*q_width);
            auto* q_peaks=buffer<float>(q_rows);
            auto* q_remote=buffer<float>(q_rows);
            for (unsigned i=0; i<q_rows*q_width; ++i)
                q_in[i]=float(int((i*29)%199)-99)*0.03125F;
            for (unsigned r=0; r<q_rows; ++r) q_remote[r]=float((r%7)+1)*1.5F;
            for (int dist_mode=0; dist_mode<2; ++dist_mode) {
                const float* rem=dist_mode ? q_remote : nullptr;
                op::quantize<<<q_rows,256,0,stream>>>(q_in,q_tmp,q_width,0.F,nullptr,nullptr,rem);
                strix::weight::launch_fractional_fragments(q_tmp,q_ref_packed,q_width,q_rows,stream);
                if (dist_mode) {
                    strix::dist::row_peak<<<q_rows,256,0,stream>>>(q_in,q_width,q_peaks);
                    strix::weight::launch_quantized_fractional_fragments(
                        q_in,q_fused_packed,q_tmp,q_peaks,rem,q_width,q_rows,stream);
                } else {
                    strix::weight::launch_quantized_fractional_fragments(
                        q_in,q_fused_packed,q_tmp,nullptr,nullptr,q_width,q_rows,stream);
                }
                check(hipStreamSynchronize(stream));
                const std::size_t packed_bytes=(std::size_t{q_rows}*(q_width/2)+std::size_t{q_rows}*(q_width/256))*sizeof(float);
                if (std::memcmp(q_ref_packed,q_fused_packed,packed_bytes)!=0)
                    throw std::runtime_error("fused quantized fractional fragments mismatch");
            }
            for (void* p : std::initializer_list<void*>{q_in,q_tmp,q_ref_packed,q_fused_packed,q_peaks,q_remote})
                check(hipFree(p));
        }
        // Verify pack_int8_g256 + sum_mapped_int8_g256 wire compression accuracy.
        {
            for (unsigned groups : {26U, 27U}) {
                const unsigned elems=groups*256U;
                const unsigned wire=strix::dist::int8_g256_floats(elems);
                auto* a_src=buffer<float>(elems);
                auto* b_src=buffer<float>(elems);
                auto* a_wire=buffer<float>(wire);
                auto* b_wire=buffer<float>(wire);
                auto* out=buffer<float>(elems);
                for (unsigned i=0; i<elems; ++i) {
                    a_src[i]=float(int((i*37)%251)-125)*0.02F;
                    b_src[i]=float(int((i*53)%251)-125)*0.015F;
                }
                strix::dist::pack_int8_g256<<<groups,64,0,stream>>>(a_src,a_wire,groups);
                strix::dist::pack_int8_g256<<<groups,64,0,stream>>>(b_src,b_wire,groups);
                strix::dist::sum_mapped_int8_g256<<<groups,64,0,stream>>>(a_wire,b_wire,out,groups);
                check(hipStreamSynchronize(stream));
                double err2=0.0, ref2=0.0;
                float max_abs=0.0F;
                for (unsigned i=0; i<elems; ++i) {
                    const float ref=strix::weight::scalar_float::bf16_round(a_src[i]+b_src[i]);
                    const float diff=std::abs(out[i]-ref);
                    max_abs=std::max(max_abs,diff);
                    err2+=double(diff)*double(diff);
                    ref2+=double(ref)*double(ref);
                }
                const double rel_l2=std::sqrt(err2/ref2);
                if (!(rel_l2<0.01 && max_abs<0.05F))
                    throw std::runtime_error("int8_g256 mapped reduction accuracy mismatch");
                for (void* p : std::initializer_list<void*>{a_src,b_src,a_wire,b_wire,out})
                    check(hipFree(p));
            }
        }
        // Verify norm_residual_prenorm and swiglu_peak are bitwise identical to unfused kernels.
        {
            constexpr unsigned f_rows=16, f_w=512;
            auto* x_ref=buffer<float>(f_rows*f_w);
            auto* y_ref=buffer<float>(f_rows*f_w);
            auto* x_fus=buffer<float>(f_rows*f_w);
            auto* y_fus=buffer<float>(f_rows*f_w);
            auto* w1=buffer<unsigned short>(f_w);
            auto* w2=buffer<unsigned short>(f_w);
            auto* p_ref=buffer<float>(f_rows);
            auto* p_fus=buffer<float>(f_rows);
            for (unsigned i=0; i<f_rows*f_w; ++i) {
                x_ref[i]=x_fus[i]=float(int((i*17)%131)-65)*0.03125F;
                y_ref[i]=y_fus[i]=float(int((i*23)%127)-63)*0.03125F;
            }
            for (unsigned j=0; j<f_w; ++j) {
                w1[j]=static_cast<unsigned short>(strix::weight::scalar_float::f2u(float(int(j%19)-9)*0.0625F)>>16);
                w2[j]=static_cast<unsigned short>(strix::weight::scalar_float::f2u(float(int(j%23)-11)*0.0625F)>>16);
            }
            op::norm<<<f_rows,256,0,stream>>>(y_ref,x_ref,w1,f_w,1e-8F,true,true,1.F);
            op::norm<<<f_rows,256,0,stream>>>(x_ref,y_ref,w2,f_w,1e-5F,true,false,1.F);
            strix::dist::row_peak<<<f_rows,256,0,stream>>>(y_ref,f_w,p_ref);
            op::norm_residual_prenorm<<<f_rows,256,0,stream>>>(y_fus,x_fus,w1,w2,f_w,1e-8F,1e-5F,p_fus);
            check(hipStreamSynchronize(stream));
            if (std::memcmp(x_ref,x_fus,f_rows*f_w*sizeof(float))!=0 ||
                std::memcmp(y_ref,y_fus,f_rows*f_w*sizeof(float))!=0 ||
                std::memcmp(p_ref,p_fus,f_rows*sizeof(float))!=0)
                throw std::runtime_error("fused norm_residual_prenorm mismatch");
            op::swiglu<<<f_rows*f_w/256,256,0,stream>>>(x_ref,y_ref);
            strix::dist::row_peak<<<f_rows,256,0,stream>>>(x_ref,f_w,p_ref);
            op::swiglu_peak<<<f_rows,256,0,stream>>>(x_fus,y_fus,p_fus,f_w);
            check(hipStreamSynchronize(stream));
            if (std::memcmp(x_ref,x_fus,f_rows*f_w*sizeof(float))!=0 ||
                std::memcmp(p_ref,p_fus,f_rows*sizeof(float))!=0)
                throw std::runtime_error("fused swiglu_peak mismatch");
            // Verify sum_mapped_int8_norm_residual_prenorm matches sum_mapped_int8_g256 + norm_residual_prenorm.
            {
                const unsigned groups=(f_rows*f_w)/256U;
                const unsigned wire=strix::dist::int8_g256_floats(f_rows*f_w);
                auto* la=buffer<float>(wire);
                auto* rb=buffer<float>(wire);
                auto* y_sum=buffer<float>(f_rows*f_w);
                for (unsigned i=0; i<f_rows*f_w; ++i) {
                    x_ref[i]=x_fus[i]=float(int((i*17)%131)-65)*0.03125F;
                    y_ref[i]=float(int((i*23)%127)-63)*0.03125F;
                    y_fus[i]=float(int((i*31)%113)-56)*0.025F;
                }
                strix::dist::pack_int8_g256<<<groups,64,0,stream>>>(y_ref,la,groups);
                strix::dist::pack_int8_g256<<<groups,64,0,stream>>>(y_fus,rb,groups);
                strix::dist::sum_mapped_int8_g256<<<groups,64,0,stream>>>(la,rb,y_sum,groups);
                op::norm_residual_prenorm<<<f_rows,256,0,stream>>>(y_sum,x_ref,w1,w2,f_w,1e-8F,1e-5F,p_ref);
                strix::dist::sum_mapped_int8_norm_residual_prenorm<<<f_rows,256,0,stream>>>(
                    la,rb,groups,x_fus,y_fus,w1,w2,f_w,1e-8F,1e-5F,p_fus);
                check(hipStreamSynchronize(stream));
                for (unsigned i=0; i<f_rows*f_w; ++i) {
                    if (!(std::abs(x_ref[i]-x_fus[i])<=1e-3F) || !(std::abs(y_sum[i]-y_fus[i])<=1e-3F))
                        throw std::runtime_error("fused sum_mapped_int8_norm_residual_prenorm mismatch");
                }
                for (unsigned r=0; r<f_rows; ++r) {
                    if (!(std::abs(p_ref[r]-p_fus[r])<=1e-3F))
                        throw std::runtime_error("fused sum_mapped_int8_norm_residual_prenorm peak mismatch");
                }
                for (void* p : std::initializer_list<void*>{la,rb,y_sum}) check(hipFree(p));
            }
            for (void* p : std::initializer_list<void*>{x_ref,y_ref,x_fus,y_fus,w1,w2,p_ref,p_fus})
                check(hipFree(p));
        }
        // Verify column-split fused INT8 and BF16 mapped norm_residual_prenorm (width=6656, K=0,2,3,4).
        {
            constexpr unsigned c_rows=4, c_w=6656;
            auto* x_orig=buffer<float>(c_rows*c_w);
            auto* ya=buffer<float>(c_rows*c_w);
            auto* yb=buffer<float>(c_rows*c_w);
            auto* x_ref=buffer<float>(c_rows*c_w);
            auto* y_ref=buffer<float>(c_rows*c_w);
            auto* x_got=buffer<float>(c_rows*c_w);
            auto* y_got=buffer<float>(c_rows*c_w);
            auto* y_sum=buffer<float>(c_rows*c_w);
            auto* w1=buffer<unsigned short>(c_w);
            auto* w2=buffer<unsigned short>(c_w);
            auto* p_ref=buffer<float>(c_rows);
            auto* p_got=buffer<float>(c_rows);
            for (unsigned i=0; i<c_rows*c_w; ++i) {
                x_orig[i]=float(int((i*17)%131)-65)*0.03125F;
                ya[i]=float(int((i*23)%127)-63)*0.03125F;
                yb[i]=float(int((i*31)%113)-56)*0.025F;
            }
            for (unsigned j=0; j<c_w; ++j) {
                w1[j]=static_cast<unsigned short>(strix::weight::scalar_float::f2u(float(int(j%19)-9)*0.0625F)>>16);
                w2[j]=static_cast<unsigned short>(strix::weight::scalar_float::f2u(float(int(j%23)-11)*0.0625F)>>16);
            }
            const unsigned total_groups=(c_rows*c_w)/256U;
            const unsigned total_i8_wire=strix::dist::int8_g256_floats(c_rows*c_w)+256U;
            const unsigned total_bf16_wire=(c_rows*c_w)/2U+256U;
            auto* la_i8=buffer<float>(total_i8_wire);
            auto* rb_i8=buffer<float>(total_i8_wire);
            auto* la_b16=buffer<float>(total_bf16_wire);
            auto* rb_b16=buffer<float>(total_bf16_wire);
            auto* tmp_a=buffer<float>(c_rows*c_w);
            auto* tmp_b=buffer<float>(c_rows*c_w);

            // Reference INT8 (single contiguous)
            strix::dist::pack_int8_g256<<<total_groups,64,0,stream>>>(ya,la_i8,total_groups);
            strix::dist::pack_int8_g256<<<total_groups,64,0,stream>>>(yb,rb_i8,total_groups);
            strix::dist::sum_mapped_int8_g256<<<total_groups,64,0,stream>>>(la_i8,rb_i8,y_sum,total_groups);
            std::memcpy(x_ref,x_orig,c_rows*c_w*sizeof(float));
            check(hipStreamSynchronize(stream));
            op::norm_residual_prenorm<<<c_rows,256,0,stream>>>(y_sum,x_ref,w1,w2,c_w,1e-8F,1e-5F,p_ref);
            check(hipStreamSynchronize(stream));

            for (unsigned k : {2U, 3U, 4U}) {
                unsigned widths[4]{};
                if (k==2U) { widths[0]=3328U; widths[1]=3328U; }
                else if (k==3U) { widths[0]=2304U; widths[1]=2304U; widths[2]=2048U; }
                else { widths[0]=1792U; widths[1]=1792U; widths[2]=1536U; widths[3]=1536U; }
                strix::dist::ColChunks cc{};
                cc.count=k;
                unsigned col_off=0U, f_off=0U;
                for (unsigned c=0U; c<k; ++c) {
                    const unsigned cw=widths[c];
                    cc.floats_off[c]=f_off;
                    cc.vec_off[c]=col_off/4U;
                    cc.vec_end[c]=(col_off+cw)/4U;
                    cc.chunk_grps[c]=(c_rows*cw)/256U;
                    for (unsigned r=0U; r<c_rows; ++r) {
                        std::memcpy(tmp_a+std::size_t{r}*cw, ya+std::size_t{r}*c_w+col_off, cw*sizeof(float));
                        std::memcpy(tmp_b+std::size_t{r}*cw, yb+std::size_t{r}*c_w+col_off, cw*sizeof(float));
                    }
                    strix::dist::pack_int8_g256<<<cc.chunk_grps[c],64,0,stream>>>(tmp_a,la_i8+f_off,cc.chunk_grps[c]);
                    strix::dist::pack_int8_g256<<<cc.chunk_grps[c],64,0,stream>>>(tmp_b,rb_i8+f_off,cc.chunk_grps[c]);
                    check(hipStreamSynchronize(stream));
                    const unsigned wf=strix::dist::int8_g256_floats(c_rows*cw);
                    f_off+=(wf+15U)&~15U;
                    col_off+=cw;
                }
                std::memcpy(x_got,x_orig,c_rows*c_w*sizeof(float));
                strix::dist::sum_mapped_int8_cols_norm_residual_prenorm<<<c_rows,256,0,stream>>>(
                    la_i8,rb_i8,cc,x_got,y_got,w1,w2,c_w,1e-8F,1e-5F,p_got);
                check(hipStreamSynchronize(stream));
                for (unsigned i=0; i<c_rows*c_w; ++i) {
                    if (!(std::abs(x_ref[i]-x_got[i])<=1e-3F) || !(std::abs(y_sum[i]-y_got[i])<=1e-3F))
                        throw std::runtime_error("col-split INT8 fused norm mismatch");
                }
                for (unsigned r=0; r<c_rows; ++r) {
                    if (!(std::abs(p_ref[r]-p_got[r])<=1e-3F))
                        throw std::runtime_error("col-split INT8 fused norm peak mismatch");
                }
            }

            // Reference BF16 (single contiguous): must be BITWISE IDENTICAL for k=0,2,3,4
            strix::dist::pack_bf16<<<(c_rows*c_w/2U)/256U,256,0,stream>>>(ya,la_b16);
            strix::dist::pack_bf16<<<(c_rows*c_w/2U)/256U,256,0,stream>>>(yb,rb_b16);
            strix::dist::sum_mapped_bf16<<<(c_rows*c_w/2U)/256U,256,0,stream>>>(la_b16,rb_b16,y_sum);
            std::memcpy(x_ref,x_orig,c_rows*c_w*sizeof(float));
            check(hipStreamSynchronize(stream));
            op::norm_residual_prenorm<<<c_rows,256,0,stream>>>(y_sum,x_ref,w1,w2,c_w,1e-8F,1e-5F,p_ref);
            check(hipStreamSynchronize(stream));
            // Check k=0 (contiguous)
            {
                strix::dist::ColChunks cc{};
                std::memcpy(x_got,x_orig,c_rows*c_w*sizeof(float));
                strix::dist::sum_mapped_bf16_cols_norm_residual_prenorm<<<c_rows,256,0,stream>>>(
                    la_b16,rb_b16,cc,x_got,y_got,w1,w2,c_w,1e-8F,1e-5F,p_got);
                check(hipStreamSynchronize(stream));
                if (std::memcmp(x_ref,x_got,c_rows*c_w*sizeof(float))!=0 ||
                    std::memcmp(y_sum,y_got,c_rows*c_w*sizeof(float))!=0 ||
                    std::memcmp(p_ref,p_got,c_rows*sizeof(float))!=0)
                    throw std::runtime_error("contiguous BF16 fused norm mismatch");
            }
            for (unsigned k : {2U, 3U, 4U}) {
                unsigned widths[4]{};
                if (k==2U) { widths[0]=3328U; widths[1]=3328U; }
                else if (k==3U) { widths[0]=2304U; widths[1]=2304U; widths[2]=2048U; }
                else { widths[0]=1792U; widths[1]=1792U; widths[2]=1536U; widths[3]=1536U; }
                strix::dist::ColChunks cc{};
                cc.count=k;
                unsigned col_off=0U, f_off=0U;
                for (unsigned c=0U; c<k; ++c) {
                    const unsigned cw=widths[c];
                    cc.floats_off[c]=f_off;
                    cc.vec_off[c]=col_off/4U;
                    cc.vec_end[c]=(col_off+cw)/4U;
                    for (unsigned r=0U; r<c_rows; ++r) {
                        std::memcpy(tmp_a+std::size_t{r}*cw, ya+std::size_t{r}*c_w+col_off, cw*sizeof(float));
                        std::memcpy(tmp_b+std::size_t{r}*cw, yb+std::size_t{r}*c_w+col_off, cw*sizeof(float));
                    }
                    strix::dist::pack_bf16<<<(c_rows*cw/2U)/256U,256,0,stream>>>(tmp_a,la_b16+f_off);
                    strix::dist::pack_bf16<<<(c_rows*cw/2U)/256U,256,0,stream>>>(tmp_b,rb_b16+f_off);
                    check(hipStreamSynchronize(stream));
                    const unsigned wf=(c_rows*cw)/2U;
                    f_off+=(wf+15U)&~15U;
                    col_off+=cw;
                }
                std::memcpy(x_got,x_orig,c_rows*c_w*sizeof(float));
                strix::dist::sum_mapped_bf16_cols_norm_residual_prenorm<<<c_rows,256,0,stream>>>(
                    la_b16,rb_b16,cc,x_got,y_got,w1,w2,c_w,1e-8F,1e-5F,p_got);
                check(hipStreamSynchronize(stream));
                if (std::memcmp(x_ref,x_got,c_rows*c_w*sizeof(float))!=0 ||
                    std::memcmp(y_sum,y_got,c_rows*c_w*sizeof(float))!=0 ||
                    std::memcmp(p_ref,p_got,c_rows*sizeof(float))!=0)
                    throw std::runtime_error("col-split BF16 fused norm mismatch");
            }
            for (void* p : std::initializer_list<void*>{x_orig,ya,yb,x_ref,y_ref,x_got,y_got,y_sum,w1,w2,p_ref,p_got,la_i8,rb_i8,la_b16,rb_b16,tmp_a,tmp_b})
                check(hipFree(p));
        }
    }
#endif
    check(GPU(GraphExecDestroy)(exec));
    check(GPU(GraphDestroy)(graph));
    check(GPU(StreamDestroy)(stream));
    for (void* p : std::initializer_list<void*>{codes,scales,offsets,blocks,x,y,pos,cache,query,key,value,gate,winner}) check(GPU(Free)(p));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
