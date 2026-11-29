// CUTLASS FastF32 decomposes both operands into TF32 high/residual terms,
// accumulating high*high, high*low and low*high on tensor cores.
template<class Layout>
using AccurateKernel=typename cutlass::gemm::kernel::DefaultGemmGrouped<
    float,Row,cutlass::ComplexTransform::kNone,4,
    float,Layout,cutlass::ComplexTransform::kNone,4,
    float,Row,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64,64,16>,cutlass::gemm::GemmShape<32,32,16>,
    cutlass::gemm::GemmShape<16,8,8>,
    cutlass::epilogue::thread::LinearCombination<float,4,float,float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    3,cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly,
    cutlass::arch::OpMultiplyAddFastF32>::GemmKernel;
template<class L>using Accurate=cutlass::gemm::device::GemmGrouped<AccurateKernel<L>>;
struct AccurateProblem {cutlass::gemm::GemmCoord size;float *a,*b,*d;int64_t lda,ldb,ldd;};
__global__ void accurate_problem(AccurateProblem* p,const float* a,const float* b,float* d,unsigned r,unsigned in,unsigned out,bool row) {
    if(threadIdx.x==0){p->size={int(r),int(out),int(in)};p->a=(float*)a;p->b=(float*)b;p->d=d;p->lda=in;p->ldb=row?out:in;p->ldd=out;}
}
__global__ void widen(const U16* a,float* b,std::size_t n){auto j=std::size_t(blockIdx.x)*256+threadIdx.x;if(j<n)b[j]=hf(a[j]);}
template<class L>
cudaError_t accurate_gemm(const float* x,const float* w,float* y,unsigned r,unsigned in,unsigned out,AccurateProblem* p,cudaStream_t s) {
    accurate_problem<<<1,1,0,s>>>(p,x,w,y,r,in,out,std::is_same_v<L,Row>);
    using G=Accurate<L>;using K=typename G::GemmKernel;
    typename G::Arguments args(&p->size,1,256,{1.f,0.f},&p->a,&p->b,&p->d,&p->d,&p->lda,&p->ldb,&p->ldd,&p->ldd);
    typename K::Params params(args);
    cutlass::Kernel<K><<<256,K::kThreadCount,sizeof(typename K::SharedStorage),s>>>(params);
    return cudaGetLastError();
}
// Independent IEEE paired-half model: binary16 products are exact in binary64.
// One RN32 after the three-term sum; no claim about AMD DOT2 truncation.
__global__ void paired_projection(const U16* a,const U16* w,float* y,unsigned rows,unsigned in,unsigned out) {
    auto j=std::size_t(blockIdx.x)*256+threadIdx.x;if(j>=std::size_t(rows)*out)return;
    unsigned r=j/out,n=j%out,tiles=in/16,splits=(out<=1024?32:(out<=4096&&in>=4096?16:4));
    float total=0;
    for(unsigned sp=0;sp<splits;++sp){float v[4]={0,0,0,0};
        unsigned begin=tiles*sp/splits,end=tiles*(sp+1)/splits;
        for(unsigned kt=begin;kt<end;++kt)for(unsigned lane=0;lane<4;++lane){
            unsigned k=kt*16+lane*2;
            v[lane]=paired_half_model(hf(a[std::size_t(r)*in+k]),hf(w[std::size_t(k)*out+n]),
                hf(a[std::size_t(r)*in+k+1]),hf(w[std::size_t(k+1)*out+n]),v[lane]);
            k+=8;
            v[lane]=paired_half_model(hf(a[std::size_t(r)*in+k]),hf(w[std::size_t(k)*out+n]),
                hf(a[std::size_t(r)*in+k+1]),hf(w[std::size_t(k+1)*out+n]),v[lane]);
        }
        total=__fadd_rn(total,__fadd_rn(__fadd_rn(v[0],v[2]),__fadd_rn(v[1],v[3])));
    }
    y[j]=total;
}
