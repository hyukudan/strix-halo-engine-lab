struct MtpArena {
    Problem* problem;U16 *decoded,*operand;float* raw;
    float *cat,*z,*xn,*part,*residual,*routed,*shared,*logits,*rates;
    U32* ids;void *dsa,*moe;std::size_t dsa_bytes,moe_bytes,size;
    MtpArena(void* p,unsigned rows,unsigned cap){std::size_t off=0;auto take=[&](std::size_t n){auto at=off;off+=(n+255)&~std::size_t(255);return p?static_cast<char*>(p)+at:nullptr;};
        problem=(Problem*)take(sizeof(Problem));decoded=(U16*)take(std::size_t(8192)*4096*2);operand=(U16*)take(std::size_t(rows)*8192*2);raw=(float*)take(std::size_t(rows)*4096*4);
        cat=(float*)take(std::size_t(rows)*8192*4);
        auto hidden=[&](){return (float*)take(std::size_t(rows)*4096*4);};
        z=hidden();xn=hidden();part=hidden();residual=hidden();routed=hidden();shared=hidden();
        logits=(float*)take(std::size_t(rows)*288*4);rates=(float*)take(std::size_t(rows)*8*4);ids=(U32*)take(std::size_t(rows)*8*4);
        dsa_bytes=dsa_workspace_bytes(rows,cap);dsa=take(dsa_bytes);
        moe_bytes=std::max({workspace_bytes_cutlass(rows,288,4096,2048),workspace_bytes_cutlass(rows,1,4096,2048),workspace_bytes(rows,288,4096,2048),workspace_bytes_dense(rows,4096,2048)});moe=take(moe_bytes);size=off;
    }
};
__global__ void mtp_cat(const float* e,const float* h,float* cat,unsigned rows) {auto j=std::size_t(blockIdx.x)*256+threadIdx.x;if(j<std::size_t(rows)*4096){unsigned r=j/4096,d=j%4096;cat[std::size_t(r)*8192+d]=e[j];cat[std::size_t(r)*8192+4096+d]=h[j];}}
__global__ void mtp_add(const float* a,const float* b,float* y,unsigned rows,unsigned* flag){auto j=std::size_t(blockIdx.x)*256+threadIdx.x;if(j<std::size_t(rows)*4096){float v=a[j]+b[j];finite(v,flag);y[j]=v;}}
// MTP router logits: the shared serial-lane route projection (src/cuda/core/route_project_serial.cuh), each expert's
// ascending fmaf chain over the 4096 inputs from +0 (FP16 weights widened exactly); this epilogue keeps the logit and
// raises the nonfinite flag.
struct MtpRouteLogit{
    float* logits;unsigned* flag;
    __device__ void operator()(std::size_t r,unsigned e,float v)const{finite(v,flag);logits[r*288+e]=v;}
};
__global__ void router_select(const float* logits,const float* bias,U32* ids,float* rates) {
    __shared__ float sg[288];__shared__ U32 keys[288];unsigned r=blockIdx.x,e=threadIdx.x;
    if(e<288){float v=sig(logits[std::size_t(r)*288+e]);sg[e]=v;keys[e]=ordered(v+bias[e]);}__syncthreads();if(e!=0)return;
    bool used[288]{};unsigned pick[8];for(unsigned j=0;j<8;++j){unsigned best=288;for(unsigned k=0;k<288;++k)if(!used[k]&&(best==288||keys[k]>keys[best]))best=k;pick[j]=best;used[best]=true;}
    for(unsigned j=1;j<8;++j)for(unsigned k=j;k&&pick[k-1]>pick[k];--k){unsigned t=pick[k-1];pick[k-1]=pick[k];pick[k]=t;}
    float den=0;for(unsigned j=0;j<8;++j)den+=sg[pick[j]];den+=1.e-20f;
    for(unsigned j=0;j<8;++j){ids[std::size_t(r)*8+j]=pick[j];rates[std::size_t(r)*8+j]=sg[pick[j]]/den*2.5f;}
}
