__global__ void store(DsaState st,unsigned first,const float* lat,const float* key,const float* gate,const U16* nw,const U16* nb,unsigned* flag,bool mimic,bool skip_latent) {
    __shared__ float sums[128];unsigned r=blockIdx.x,i=threadIdx.x;auto at=std::size_t(r)*128+i;float k=key[at];sums[i]=k;__syncthreads();
    for(unsigned off=64;off;off/=2){if(i<off)sums[i]+=sums[i+off];__syncthreads();}float mean=sums[0]/128;__syncthreads();
    float d=k-mean;sums[i]=d*d;__syncthreads();for(unsigned off=64;off;off/=2){if(i<off)sums[i]+=sums[i+off];__syncthreads();}
    float arg=sums[0]/128+1.e-6f;
    float norm=mimic?__fmul_rn(d,__fdiv_rn(1.f,float(__dsqrt_rn(double(arg))))):d/sqrtf(arg);
    U16 kb=tobf(norm*hf(nw[i])+hf(nb[i])),gb=tobf(gate[at]);
    finite(bf(kb),flag);finite(bf(gb),flag);auto dst=std::size_t(first+r)*128+i;st.key[dst]=kb;st.gate[dst]=gb;
    for(unsigned j=i;!skip_latent&&j<512;j+=128){U16 lb=tobf(lat[std::size_t(r)*512+j]);finite(bf(lb),flag);st.latent[std::size_t(first+r)*512+j]=lb;}
}
__global__ void pool(DsaState st,unsigned base,const float* ape,unsigned* flag) {
    unsigned p=base+blockIdx.x,i=threadIdx.x;float g[4],k[4],e[4];
    for(unsigned j=0;j<4;++j){auto at=std::size_t(p*4+j)*128+i;g[j]=bf(st.gate[at])+ape[j*128+i];k[j]=bf(st.key[at]);}
    float m=g[0];for(unsigned j=1;j<4;++j)m=fmaxf(m,g[j]);for(unsigned j=0;j<4;++j)e[j]=declared_exp(g[j]-m);
    float den=((e[0]+e[1])+e[2])+e[3];for(unsigned j=0;j<4;++j)e[j]/=den;
    float v=((e[0]*k[0]+e[1]*k[1])+e[2]*k[2])+e[3]*k[3];finite(v,flag);st.pooled[std::size_t(p)*128+i]=v;
}
// Batched head-wise q*K / ob*V, using original F16 kv_b rows [head,2,256,512].
// Query contraction is over 256; value contraction over 512. One warp/tile.
template<bool Value,bool Ref>
__global__ void absorb(const float* x,const U16* w,float* y,unsigned rows) {
    unsigned h=blockIdx.z,r0=blockIdx.x*16,n0=blockIdx.y*16,l=threadIdx.x;
    constexpr unsigned in=Value?512:256,out=Value?256:512;
    if constexpr(Ref){for(unsigned j=l;j<256;j+=32){unsigned r=r0+j/16,n=n0+j%16;if(r>=rows)continue;float v=0;
        for(unsigned k=0;k<in;++k){auto wi=(std::size_t(h)*512+(Value?256+n:k))*512+(Value?k:n);v=__fmaf_rn(x[(std::size_t(r)*64+h)*in+k],hf(w[wi]),v);}y[(std::size_t(r)*64+h)*out+n]=v;} }
    else {
        __shared__ __align__(32) __half a[256],b[256];__shared__ __align__(32) float c[256];
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf0;
        wmma::fragment<wmma::accumulator,16,16,16,float> cf;wmma::fill_fragment(cf,0.f);
        for(unsigned k0=0;k0<in;k0+=16){for(unsigned j=l;j<256;j+=32){unsigned r=r0+j/16,k=k0+j%16;
            a[j]=__float2half_rn(r<rows?x[(std::size_t(r)*64+h)*in+k]:0);unsigned kk=k0+j/16,n=n0+j%16;
            b[j]=__ushort_as_half(w[(std::size_t(h)*512+(Value?256+n:kk))*512+(Value?kk:n)]);}
            __syncwarp();wmma::load_matrix_sync(af,a,16);wmma::load_matrix_sync(bf0,b,16);wmma::mma_sync(cf,af,bf0,cf);__syncwarp();}
        wmma::store_matrix_sync(c,cf,16,wmma::mem_row_major);__syncwarp();for(unsigned j=l;j<256;j+=32){unsigned r=r0+j/16;if(r<rows)y[(std::size_t(r)*64+h)*out+n0+j%16]=c[j];}
    }
}
