#pragma once
#include "strix/dist/transport.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/pair/lockstep.hpp"
#include "strix/device/runtime.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include <exception>
#include <map>

namespace strix::dist {
// The GPU writes its partial directly to the network frame and reads the
// peer frame in the next kernel. A stream host node handles transport only.
// One serial stream owns both frames. Host nodes never invoke HIP APIs.
class MappedReduction {
    struct Frame {
        pair::LockstepHeader header;
        unsigned count;
    };
    struct Storage {
        Frame *cpu{}, *gpu{};
        explicit Storage(unsigned count) {
            if (!count) return;
            device::native::check(hipHostMalloc(reinterpret_cast<void**>(&cpu),
                sizeof(Frame)+count*sizeof(float),hipHostMallocMapped|hipHostMallocCoherent),"allocate UMA frame");
            auto status=hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu),cpu,0);
            if (status!=hipSuccess) {
                (void)hipHostFree(cpu);
                device::native::check(status,"map UMA frame");
            }
            *cpu={};
        }
        ~Storage() { if (cpu) (void)hipHostFree(cpu); }
    };
    Transport& link_;
    pair::Lockstep order_;
    DeviceExchange* direct_;
    DeviceReplay* replay_=nullptr;
    DeviceReplay::Round* recording_=nullptr;
    device::native::Buffer<float> local_, remote_;
    std::uint64_t sequence_=0;
    Storage tx_, rx_;
    std::exception_ptr error_;
    struct Request { MappedReduction* owner; unsigned count; };
    std::map<unsigned,Request> requests_;
    static void exchange(void* data) noexcept {
        auto& req=*static_cast<Request*>(data);
        auto& self=*req.owner;
        if (self.error_) return;
        try {
            auto out=self.tx_.cpu, in=self.rx_.cpu;
            out->header=self.order_.header();
            out->count=req.count;
            auto bytes=sizeof(Frame)+req.count*sizeof(float);
            self.link_.exchange({reinterpret_cast<const std::byte*>(out),bytes},
                                {reinterpret_cast<std::byte*>(in),bytes});
            self.order_.accept(in->header);
            if (in->count!=req.count) throw pair::ProtocolError("unexpected reduction length");
        } catch (...) { self.error_=std::current_exception(); }
    }
    unsigned capacity_;
    static constexpr unsigned kMaxOverlapChunks = 5;
    hipStream_t comm_stream_{};
    hipEvent_t ev_pack_[kMaxOverlapChunks]{};
    hipEvent_t ev_rx_{};
    void ensure_comm() {
        if (!comm_stream_) {
            device::native::check(hipStreamCreateWithFlags(&comm_stream_, hipStreamNonBlocking), "allocate comm stream");
            for (auto& e : ev_pack_)
                device::native::check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "allocate pack event");
            device::native::check(hipEventCreateWithFlags(&ev_rx_, hipEventDisableTiming), "allocate rx event");
        }
    }
public:
    MappedReduction(Transport& link, unsigned rank, unsigned capacity, DeviceExchange* direct)
        : link_(link), order_(rank), direct_(direct), local_(direct?capacity:0), remote_(direct?capacity:0),
          tx_(direct?0:capacity), rx_(direct?0:capacity), capacity_(capacity) {}
    ~MappedReduction() {
        if (ev_rx_) (void)hipEventDestroy(ev_rx_);
        for (auto& e : ev_pack_) if (e) (void)hipEventDestroy(e);
        if (comm_stream_) (void)hipStreamDestroy(comm_stream_);
    }
    bool has_direct() const noexcept { return direct_ != nullptr; }
    bool is_recording() const noexcept { return recording_ != nullptr; }
    void record_chunk_ready(hipStream_t compute, unsigned idx) {
        if (idx >= kMaxOverlapChunks) throw std::invalid_argument("overlap chunk index out of range");
        ensure_comm();
        device::native::check(hipEventRecord(ev_pack_[idx], compute), "record pack event");
    }
    void submit_chunk_async(unsigned idx, unsigned offset, unsigned count, unsigned next_hint = 0) {
        if (idx >= kMaxOverlapChunks) throw std::invalid_argument("overlap chunk index out of range");
        ensure_comm();
        device::native::check(hipStreamWaitEvent(comm_stream_, ev_pack_[idx], 0), "wait pack event");
        submit_slice(comm_stream_, offset, count, next_hint);
    }
    void wait_chunks(hipStream_t compute) {
        if (!comm_stream_) return;
        device::native::check(hipEventRecord(ev_rx_, comm_stream_), "record rx event");
        device::native::check(hipStreamWaitEvent(compute, ev_rx_, 0), "wait rx event");
    }
    struct Graph {
        DeviceReplay::Round round;
        hipGraphExec_t executable{};
        ~Graph() { if (executable) (void)hipGraphExecDestroy(executable); }
        Graph()=default;
        Graph(const Graph&)=delete;
    };
    template<class Step>
    bool launch(Graph& graph, hipStream_t stream, unsigned messages, Step& step) {
        if (!replay_) return false;
        auto& round=graph.round;
        auto phase=replay_->replay_phase();
        if (graph.executable && round.phase!=phase) {
            device::native::check(hipGraphExecDestroy(graph.executable),"release USB4 graph");
            graph.executable=nullptr;
        }
        if (!graph.executable) {
            bool capturing=false;
            auto record=[&] {
                replay_->begin_replay(round,messages);
                recording_=&round;
                step();
            };
            auto g=device::native::record_step_graph(stream,capturing,record);
            recording_=nullptr;
            if (!g) throw std::runtime_error("USB4 graph capture failed");
            auto status=device::native::instantiate_step_graph(&graph.executable,g);
            (void)hipGraphDestroy(g);
            device::native::check(status,"instantiate USB4 graph");
        }
        if (!replay_->prepare_replay(round,messages)) throw std::runtime_error("USB4 graph geometry mismatch");
        try {
            device::native::check(hipGraphLaunch(graph.executable,stream),"launch USB4 graph");
            replay_->submit_replay(round);
        } catch (...) {
            replay_->fail_replay();
            throw;
        }
        return true;
    }
    void begin_step(hipStream_t stream, unsigned max_message = 0) {
        check();
        if (!direct_) return;
        auto replay=direct_->replay(stream);
        const std::size_t need=(max_message ? std::size_t{max_message} : std::size_t{capacity_})*sizeof(float);
        unsigned available=replay && direct_->capacity()>=need, peer=0;
        link_.exchange(std::as_bytes(std::span(&available,1)),std::as_writable_bytes(std::span(&peer,1)));
        replay_=available && peer ? replay : nullptr;
        auto out=order_.header();
        pair::LockstepHeader in{};
        link_.exchange(std::as_bytes(std::span(&out,1)),std::as_writable_bytes(std::span(&in,1)));
        order_.accept(in);
    }
    MappedReduction(const MappedReduction&)=delete;
    float* local() const { return direct_?local_.data():reinterpret_cast<float*>(tx_.gpu+1); }
    float* remote() const { return direct_?remote_.data():reinterpret_cast<float*>(rx_.gpu+1); }
    void submit_slice(hipStream_t stream, unsigned offset, unsigned count, unsigned next_hint = 0) {
        if (offset + count > capacity_) throw std::invalid_argument("reduction exceeds UMA frame");
        if (direct_) {
            if (recording_) {
                if (offset) throw std::runtime_error("USB4 replay does not support sliced offset");
                auto bytes=(count*sizeof(float)+63U)&~std::size_t{63};
                if (bytes>direct_->capacity()) throw std::runtime_error("USB4 replay message exceeds slot");
                replay_->record_exchange(*recording_,local(),remote(),bytes,direct_->rings(),
                    {capacity_,0,count,static_cast<unsigned>(recording_->shapes->size())},{});
                return;
            }
            auto chunk=direct_->capacity()/sizeof(float);
            if (!chunk) throw std::runtime_error("USB4 direct capacity");
            for (std::size_t base=0; base<count; base+=chunk) {
                auto bytes=std::min(chunk,count-base)*sizeof(float);
                if (base+chunk<count) {
                    auto next_bytes=std::min(chunk,count-(base+chunk))*sizeof(float);
                    direct_->expect_next(next_bytes,0);
                } else if (next_hint) {
                    auto next_bytes=std::min<std::size_t>(chunk,next_hint)*sizeof(float);
                    direct_->expect_next(next_bytes,0);
                }
                direct_->start(stream,local()+offset+base,bytes,{order_.header().round,sequence_++,count,0});
                direct_->finish(stream,remote()+offset+base);
            }
            return;
        }
        if (offset) throw std::runtime_error("host UMA exchange does not support sliced offset");
        auto& request=requests_.try_emplace(count,Request{this,count}).first->second;
        device::native::check(hipLaunchHostFunc(stream,exchange,&request),"enqueue UMA exchange");
    }
    void submit(hipStream_t stream, unsigned count, unsigned next_hint = 0) {
        submit_slice(stream, 0, count, next_hint);
    }
    void check() const {
        if (error_) std::rethrow_exception(error_);
        if (direct_) {
            auto failure=direct_->failure();
            if (!failure.empty()) throw std::runtime_error(failure);
        }
    }
};

__global__ void sum_mapped(const float* local, const float* remote, float* dst) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    dst[i]=weight::scalar_float::bf16_round(local[i]+remote[i]);
}

__global__ void pack_bf16(const float* src, float* dst) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned a=weight::scalar_float::f2u(weight::scalar_float::bf16_round(src[2*i]))>>16;
    unsigned b=weight::scalar_float::f2u(weight::scalar_float::bf16_round(src[2*i+1]))>>16;
    reinterpret_cast<unsigned*>(dst)[i]=a | (b<<16);
}

__global__ void sum_mapped_bf16(const float* local, const float* remote, float* dst) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned la=reinterpret_cast<const unsigned*>(local)[i];
    unsigned ra=reinterpret_cast<const unsigned*>(remote)[i];
    float l0=weight::scalar_float::u2f(la<<16);
    float r0=weight::scalar_float::u2f(ra<<16);
    float l1=weight::scalar_float::u2f(la & 0xFFFF0000U);
    float r1=weight::scalar_float::u2f(ra & 0xFFFF0000U);
    dst[2*i]=weight::scalar_float::bf16_round(l0+r0);
    dst[2*i+1]=weight::scalar_float::bf16_round(l1+r1);
}

inline constexpr unsigned int8_g256_floats(unsigned elems) noexcept {
    return elems / 4U + (elems / 256U + 1U) / 2U;
}

__global__ void pack_int8_g256(const float* src, float* dst, unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float4 v = reinterpret_cast<const float4*>(src)[std::size_t{g} * 64U + t];
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#if defined(__gfx1151__)
    __shared__ float wave_max[2];
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if ((t & 31U) == 0U) wave_max[t >> 5] = peak;
    __syncthreads();
    const float gmax = fmaxf(wave_max[0], wave_max[1]);
#else
    __shared__ float peaks[64];
    peaks[t] = peak;
    __syncthreads();
    for (unsigned d = 32U; d; d >>= 1) {
        if (t < d) peaks[t] = fmaxf(peaks[t], peaks[t + d]);
        __syncthreads();
    }
    const float gmax = peaks[0];
#endif
    const __half h_scale = __float2half(fmaxf(gmax / 127.0F, 0x1p-24F));
    const float inv = 1.0F / __half2float(h_scale);
    auto q8 = [&](float x) -> unsigned {
        int q = static_cast<int>(nearbyintf(fminf(127.0F, fmaxf(-127.0F, x * inv))));
        return static_cast<unsigned>(static_cast<unsigned char>(static_cast<signed char>(q)));
    };
    reinterpret_cast<unsigned*>(dst)[std::size_t{g} * 64U + t] =
        q8(v.x) | (q8(v.y) << 8) | (q8(v.z) << 16) | (q8(v.w) << 24);
    if (t == 0U) {
        auto* scales = reinterpret_cast<__half*>(dst + std::size_t{groups} * 64U);
        scales[g] = h_scale;
        if (g + 1U == groups && (groups & 1U)) scales[groups] = __float2half(0.0F);
    }
}

__global__ void sum_mapped_int8_g256(const float* local, const float* remote, float* dst, unsigned groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float l_scale = __half2float(reinterpret_cast<const __half*>(local + std::size_t{groups} * 64U)[g]);
    const float r_scale = __half2float(reinterpret_cast<const __half*>(remote + std::size_t{groups} * 64U)[g]);
    const unsigned lw = reinterpret_cast<const unsigned*>(local)[std::size_t{g} * 64U + t];
    const unsigned rw = reinterpret_cast<const unsigned*>(remote)[std::size_t{g} * 64U + t];
    auto add_lane = [&](unsigned shift) -> float {
        const float lv = static_cast<float>(static_cast<signed char>((lw >> shift) & 0xFFU));
        const float rv = static_cast<float>(static_cast<signed char>((rw >> shift) & 0xFFU));
        return weight::scalar_float::bf16_round(l_scale * lv + r_scale * rv);
    };
    reinterpret_cast<float4*>(dst)[std::size_t{g} * 64U + t] =
        float4{add_lane(0U), add_lane(8U), add_lane(16U), add_lane(24U)};
}

// Fused INT8_G256 mapped sum + post-norm residual + optional next pre-norm + row peak.
// Eliminates writing/reading the intermediate FP32 [rows, width] partial sum tensor.
__global__ void sum_mapped_int8_norm_residual_prenorm(
    const float* local, const float* remote, unsigned total_groups,
    float* x, float* y_next,
    const unsigned short* w_post, const unsigned short* w_pre,
    unsigned width, float eps_post, float eps_pre, float* peaks,
    unsigned chunk_rows = 0, unsigned chunk_floats = 0) {
    __shared__ float smem[256];
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const unsigned vec_w = width / 4U;
    const unsigned groups_per_row = width / 256U;
    const unsigned c_idx = chunk_rows ? (row / chunk_rows) : 0U;
    const unsigned r_in_c = chunk_rows ? (row % chunk_rows) : row;
    const unsigned groups_in_c = chunk_rows ? (chunk_rows * groups_per_row) : total_groups;
    const float* l_base = local + std::size_t{c_idx} * chunk_floats;
    const float* r_base = remote + std::size_t{c_idx} * chunk_floats;
    const unsigned row_grp_base = r_in_c * groups_per_row;
    const unsigned* l_words = reinterpret_cast<const unsigned*>(l_base) + std::size_t{r_in_c} * vec_w;
    const unsigned* r_words = reinterpret_cast<const unsigned*>(r_base) + std::size_t{r_in_c} * vec_w;
    const __half* l_scales = reinterpret_cast<const __half*>(l_base + std::size_t{groups_in_c} * 64U) + row_grp_base;
    const __half* r_scales = reinterpret_cast<const __half*>(r_base + std::size_t{groups_in_c} * 64U) + row_grp_base;
    float4* x_vec = reinterpret_cast<float4*>(x) + std::size_t{row} * vec_w;
    const ushort4* w1_vec = reinterpret_cast<const ushort4*>(w_post);

    auto decode4 = [&](unsigned j) -> float4 {
        const unsigned g = j >> 6;
        const float ls = __half2float(l_scales[g]);
        const float rs = __half2float(r_scales[g]);
        const unsigned lw = l_words[j];
        const unsigned rw = r_words[j];
        auto lane = [&](unsigned s) -> float {
            const float lv = static_cast<float>(static_cast<signed char>((lw >> s) & 0xFFU));
            const float rv = static_cast<float>(static_cast<signed char>((rw >> s) & 0xFFU));
            return weight::scalar_float::bf16_round(ls * lv + rs * rv);
        };
        return float4{lane(0U), lane(8U), lane(16U), lane(24U)};
    };

    float s1 = 0.F;
    float4 cached[7];
    const bool use_cache = vec_w <= 256U * 7U;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < vec_w; j += 256U, ++idx) {
            const float4 yv = decode4(j);
            cached[idx] = yv;
            s1 += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
        }
    } else {
        for (unsigned j = t; j < vec_w; j += 256U) {
            const float4 yv = decode4(j);
            s1 += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
        }
    }
    smem[t] = s1;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    const float inv1 = 1.F / sqrtf(smem[0] / static_cast<float>(width) + eps_post);

    float s2 = 0.F;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < vec_w; j += 256U, ++idx) {
            const float4 yv = cached[idx];
            const ushort4 w1 = w1_vec[j];
            const float4 xv = x_vec[j];
            float4 xn;
            xn.x = weight::scalar_float::bf16_round(xv.x + weight::scalar_float::bf16_round(yv.x * inv1 * (weight::scalar_float::u2f(unsigned(w1.x) << 16) + 1.F)));
            xn.y = weight::scalar_float::bf16_round(xv.y + weight::scalar_float::bf16_round(yv.y * inv1 * (weight::scalar_float::u2f(unsigned(w1.y) << 16) + 1.F)));
            xn.z = weight::scalar_float::bf16_round(xv.z + weight::scalar_float::bf16_round(yv.z * inv1 * (weight::scalar_float::u2f(unsigned(w1.z) << 16) + 1.F)));
            xn.w = weight::scalar_float::bf16_round(xv.w + weight::scalar_float::bf16_round(yv.w * inv1 * (weight::scalar_float::u2f(unsigned(w1.w) << 16) + 1.F)));
            x_vec[j] = xn;
            cached[idx] = xn;
            if (w_pre) s2 += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
        }
    } else {
        for (unsigned j = t; j < vec_w; j += 256U) {
            const float4 yv = decode4(j);
            const ushort4 w1 = w1_vec[j];
            const float4 xv = x_vec[j];
            float4 xn;
            xn.x = weight::scalar_float::bf16_round(xv.x + weight::scalar_float::bf16_round(yv.x * inv1 * (weight::scalar_float::u2f(unsigned(w1.x) << 16) + 1.F)));
            xn.y = weight::scalar_float::bf16_round(xv.y + weight::scalar_float::bf16_round(yv.y * inv1 * (weight::scalar_float::u2f(unsigned(w1.y) << 16) + 1.F)));
            xn.z = weight::scalar_float::bf16_round(xv.z + weight::scalar_float::bf16_round(yv.z * inv1 * (weight::scalar_float::u2f(unsigned(w1.z) << 16) + 1.F)));
            xn.w = weight::scalar_float::bf16_round(xv.w + weight::scalar_float::bf16_round(yv.w * inv1 * (weight::scalar_float::u2f(unsigned(w1.w) << 16) + 1.F)));
            x_vec[j] = xn;
            if (w_pre) s2 += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
        }
    }
    if (!w_pre) return;

    __syncthreads();
    smem[t] = s2;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    const float inv2 = 1.F / sqrtf(smem[0] / static_cast<float>(width) + eps_pre);
    float4* y_vec = reinterpret_cast<float4*>(y_next) + std::size_t{row} * vec_w;
    const ushort4* w2_vec = reinterpret_cast<const ushort4*>(w_pre);
    float peak = 0.F;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < vec_w; j += 256U, ++idx) {
            const float4 xv = cached[idx];
            const ushort4 w2 = w2_vec[j];
            float4 yn;
            yn.x = weight::scalar_float::bf16_round(xv.x * inv2 * (weight::scalar_float::u2f(unsigned(w2.x) << 16) + 1.F));
            yn.y = weight::scalar_float::bf16_round(xv.y * inv2 * (weight::scalar_float::u2f(unsigned(w2.y) << 16) + 1.F));
            yn.z = weight::scalar_float::bf16_round(xv.z * inv2 * (weight::scalar_float::u2f(unsigned(w2.z) << 16) + 1.F));
            yn.w = weight::scalar_float::bf16_round(xv.w * inv2 * (weight::scalar_float::u2f(unsigned(w2.w) << 16) + 1.F));
            y_vec[j] = yn;
            if (peaks) peak = fmaxf(peak, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
        }
    } else {
        for (unsigned j = t; j < vec_w; j += 256U) {
            const float4 xv = x_vec[j];
            const ushort4 w2 = w2_vec[j];
            float4 yn;
            yn.x = weight::scalar_float::bf16_round(xv.x * inv2 * (weight::scalar_float::u2f(unsigned(w2.x) << 16) + 1.F));
            yn.y = weight::scalar_float::bf16_round(xv.y * inv2 * (weight::scalar_float::u2f(unsigned(w2.y) << 16) + 1.F));
            yn.z = weight::scalar_float::bf16_round(xv.z * inv2 * (weight::scalar_float::u2f(unsigned(w2.z) << 16) + 1.F));
            yn.w = weight::scalar_float::bf16_round(xv.w * inv2 * (weight::scalar_float::u2f(unsigned(w2.w) << 16) + 1.F));
            y_vec[j] = yn;
            if (peaks) peak = fmaxf(peak, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
        }
    }
    if (peaks) {
        __syncthreads();
        smem[t] = peak;
        __syncthreads();
        for (unsigned d = 128U; d; d >>= 1) {
            if (t < d) smem[t] = fmaxf(smem[t], smem[t + d]);
            __syncthreads();
        }
        if (!t) peaks[row] = smem[0];
    }
}

struct ColChunks {
    unsigned count = 0;
    unsigned floats_off[5]{};
    unsigned vec_off[5]{};
    unsigned vec_end[5]{};
    unsigned chunk_grps[5]{};
};

// Fused column-split INT8_G256 mapped sum + post-norm residual + optional next pre-norm + row peak.
__global__ void sum_mapped_int8_cols_norm_residual_prenorm(
    const float* local, const float* remote, ColChunks chunks,
    float* x, float* y_next,
    const unsigned short* w_post, const unsigned short* w_pre,
    unsigned width, float eps_post, float eps_pre, float* peaks) {
    __shared__ float smem[256];
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const unsigned vec_w = width / 4U;
    float4* x_vec = reinterpret_cast<float4*>(x) + std::size_t{row} * vec_w;
    const ushort4* w1_vec = reinterpret_cast<const ushort4*>(w_post);

    auto decode4 = [&](unsigned j) -> float4 {
        unsigned c = 0U;
        if (chunks.count > 1U && j >= chunks.vec_end[0]) c = 1U;
        if (chunks.count > 2U && j >= chunks.vec_end[1]) c = 2U;
        if (chunks.count > 3U && j >= chunks.vec_end[2]) c = 3U;
        if (chunks.count > 4U && j >= chunks.vec_end[3]) c = 4U;
        const unsigned c_vec_w = chunks.vec_end[c] - chunks.vec_off[c];
        const unsigned c_grp_w = c_vec_w >> 6;
        const unsigned lj = j - chunks.vec_off[c];
        const unsigned g = lj >> 6;
        const float* l_base = local + chunks.floats_off[c];
        const float* r_base = remote + chunks.floats_off[c];
        const unsigned lw = reinterpret_cast<const unsigned*>(l_base)[std::size_t{row} * c_vec_w + lj];
        const unsigned rw = reinterpret_cast<const unsigned*>(r_base)[std::size_t{row} * c_vec_w + lj];
        const float ls = __half2float(reinterpret_cast<const __half*>(l_base + std::size_t{chunks.chunk_grps[c]} * 64U)[std::size_t{row} * c_grp_w + g]);
        const float rs = __half2float(reinterpret_cast<const __half*>(r_base + std::size_t{chunks.chunk_grps[c]} * 64U)[std::size_t{row} * c_grp_w + g]);
        auto lane = [&](unsigned s) -> float {
            const float lv = static_cast<float>(static_cast<signed char>((lw >> s) & 0xFFU));
            const float rv = static_cast<float>(static_cast<signed char>((rw >> s) & 0xFFU));
            return weight::scalar_float::bf16_round(ls * lv + rs * rv);
        };
        return float4{lane(0U), lane(8U), lane(16U), lane(24U)};
    };

    float s1 = 0.F;
    float4 cached[7];
    const bool use_cache = vec_w <= 256U * 7U;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < vec_w; j += 256U, ++idx) {
            const float4 yv = decode4(j);
            cached[idx] = yv;
            s1 += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
        }
    } else {
        for (unsigned j = t; j < vec_w; j += 256U) {
            const float4 yv = decode4(j);
            s1 += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
        }
    }
    smem[t] = s1;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    const float inv1 = 1.F / sqrtf(smem[0] / static_cast<float>(width) + eps_post);

    float s2 = 0.F;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < vec_w; j += 256U, ++idx) {
            const float4 yv = cached[idx];
            const ushort4 w1 = w1_vec[j];
            const float4 xv = x_vec[j];
            float4 xn;
            xn.x = weight::scalar_float::bf16_round(xv.x + weight::scalar_float::bf16_round(yv.x * inv1 * (weight::scalar_float::u2f(unsigned(w1.x) << 16) + 1.F)));
            xn.y = weight::scalar_float::bf16_round(xv.y + weight::scalar_float::bf16_round(yv.y * inv1 * (weight::scalar_float::u2f(unsigned(w1.y) << 16) + 1.F)));
            xn.z = weight::scalar_float::bf16_round(xv.z + weight::scalar_float::bf16_round(yv.z * inv1 * (weight::scalar_float::u2f(unsigned(w1.z) << 16) + 1.F)));
            xn.w = weight::scalar_float::bf16_round(xv.w + weight::scalar_float::bf16_round(yv.w * inv1 * (weight::scalar_float::u2f(unsigned(w1.w) << 16) + 1.F)));
            x_vec[j] = xn;
            cached[idx] = xn;
            if (w_pre) s2 += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
        }
    } else {
        for (unsigned j = t; j < vec_w; j += 256U) {
            const float4 yv = decode4(j);
            const ushort4 w1 = w1_vec[j];
            const float4 xv = x_vec[j];
            float4 xn;
            xn.x = weight::scalar_float::bf16_round(xv.x + weight::scalar_float::bf16_round(yv.x * inv1 * (weight::scalar_float::u2f(unsigned(w1.x) << 16) + 1.F)));
            xn.y = weight::scalar_float::bf16_round(xv.y + weight::scalar_float::bf16_round(yv.y * inv1 * (weight::scalar_float::u2f(unsigned(w1.y) << 16) + 1.F)));
            xn.z = weight::scalar_float::bf16_round(xv.z + weight::scalar_float::bf16_round(yv.z * inv1 * (weight::scalar_float::u2f(unsigned(w1.z) << 16) + 1.F)));
            xn.w = weight::scalar_float::bf16_round(xv.w + weight::scalar_float::bf16_round(yv.w * inv1 * (weight::scalar_float::u2f(unsigned(w1.w) << 16) + 1.F)));
            x_vec[j] = xn;
            if (w_pre) s2 += xn.x * xn.x + xn.y * xn.y + xn.z * xn.z + xn.w * xn.w;
        }
    }
    if (!w_pre) return;

    __syncthreads();
    smem[t] = s2;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    const float inv2 = 1.F / sqrtf(smem[0] / static_cast<float>(width) + eps_pre);
    float4* y_vec = reinterpret_cast<float4*>(y_next) + std::size_t{row} * vec_w;
    const ushort4* w2_vec = reinterpret_cast<const ushort4*>(w_pre);
    float peak = 0.F;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < vec_w; j += 256U, ++idx) {
            const float4 xv = cached[idx];
            const ushort4 w2 = w2_vec[j];
            float4 yn;
            yn.x = weight::scalar_float::bf16_round(xv.x * inv2 * (weight::scalar_float::u2f(unsigned(w2.x) << 16) + 1.F));
            yn.y = weight::scalar_float::bf16_round(xv.y * inv2 * (weight::scalar_float::u2f(unsigned(w2.y) << 16) + 1.F));
            yn.z = weight::scalar_float::bf16_round(xv.z * inv2 * (weight::scalar_float::u2f(unsigned(w2.z) << 16) + 1.F));
            yn.w = weight::scalar_float::bf16_round(xv.w * inv2 * (weight::scalar_float::u2f(unsigned(w2.w) << 16) + 1.F));
            y_vec[j] = yn;
            if (peaks) peak = fmaxf(peak, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
        }
    } else {
        for (unsigned j = t; j < vec_w; j += 256U) {
            const float4 xv = x_vec[j];
            const ushort4 w2 = w2_vec[j];
            float4 yn;
            yn.x = weight::scalar_float::bf16_round(xv.x * inv2 * (weight::scalar_float::u2f(unsigned(w2.x) << 16) + 1.F));
            yn.y = weight::scalar_float::bf16_round(xv.y * inv2 * (weight::scalar_float::u2f(unsigned(w2.y) << 16) + 1.F));
            yn.z = weight::scalar_float::bf16_round(xv.z * inv2 * (weight::scalar_float::u2f(unsigned(w2.z) << 16) + 1.F));
            yn.w = weight::scalar_float::bf16_round(xv.w * inv2 * (weight::scalar_float::u2f(unsigned(w2.w) << 16) + 1.F));
            y_vec[j] = yn;
            if (peaks) peak = fmaxf(peak, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
        }
    }
    if (peaks) {
        __syncthreads();
        smem[t] = peak;
        __syncthreads();
        for (unsigned d = 128U; d; d >>= 1) {
            if (t < d) smem[t] = fmaxf(smem[t], smem[t + d]);
            __syncthreads();
        }
        if (!t) peaks[row] = smem[0];
    }
}

// Bitwise-exact fused BF16 mapped sum (contiguous when chunks.count==0, or column-split 2..5)
// + post-norm residual + optional next pre-norm + row peak.
// Preserves op::visit_row scalar iteration order (j = t + k*256) for exact 0-ULP FP32 parity.
__global__ void sum_mapped_bf16_cols_norm_residual_prenorm(
    const float* local, const float* remote, ColChunks chunks,
    float* x, float* y_next,
    const unsigned short* w_post, const unsigned short* w_pre,
    unsigned width, float eps_post, float eps_pre, float* peaks) {
    __shared__ float smem[256];
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const unsigned base = row * width;

    auto decode1 = [&](unsigned j) -> float {
        unsigned c = 0U;
        unsigned c_w = width;
        unsigned lj = j;
        unsigned f_off = 0U;
        if (chunks.count) {
            const unsigned vj = j >> 2;
            if (chunks.count > 1U && vj >= chunks.vec_end[0]) c = 1U;
            if (chunks.count > 2U && vj >= chunks.vec_end[1]) c = 2U;
            if (chunks.count > 3U && vj >= chunks.vec_end[2]) c = 3U;
            if (chunks.count > 4U && vj >= chunks.vec_end[3]) c = 4U;
            c_w = (chunks.vec_end[c] - chunks.vec_off[c]) << 2;
            lj = j - (chunks.vec_off[c] << 2);
            f_off = chunks.floats_off[c];
        }
        const std::size_t idx = std::size_t{row} * (c_w >> 1) + (lj >> 1);
        const unsigned la = reinterpret_cast<const unsigned*>(local + f_off)[idx];
        const unsigned ra = reinterpret_cast<const unsigned*>(remote + f_off)[idx];
        const unsigned l_bits = (lj & 1U) ? (la & 0xFFFF0000U) : (la << 16);
        const unsigned r_bits = (lj & 1U) ? (ra & 0xFFFF0000U) : (ra << 16);
        return weight::scalar_float::bf16_round(weight::scalar_float::u2f(l_bits) + weight::scalar_float::u2f(r_bits));
    };

    float s1 = 0.F;
    float cached[26];
    const bool use_cache = width <= 256U * 26U;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < width; j += 256U, ++idx) {
            const float yv = decode1(j);
            cached[idx] = yv;
            s1 += yv * yv;
        }
    } else {
        for (unsigned j = t; j < width; j += 256U) {
            const float yv = decode1(j);
            s1 += yv * yv;
        }
    }
    smem[t] = s1;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    const float inv1 = 1.F / sqrtf(smem[0] / static_cast<float>(width) + eps_post);

    float s2 = 0.F;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < width; j += 256U, ++idx) {
            const float yv = cached[idx];
            const float w1 = weight::scalar_float::u2f(unsigned(w_post[j]) << 16) + 1.F;
            const float xn = weight::scalar_float::bf16_round(x[base + j] + weight::scalar_float::bf16_round(yv * inv1 * w1));
            x[base + j] = xn;
            cached[idx] = xn;
            if (w_pre) s2 += xn * xn;
        }
    } else {
        for (unsigned j = t; j < width; j += 256U) {
            const float yv = decode1(j);
            const float w1 = weight::scalar_float::u2f(unsigned(w_post[j]) << 16) + 1.F;
            const float xn = weight::scalar_float::bf16_round(x[base + j] + weight::scalar_float::bf16_round(yv * inv1 * w1));
            x[base + j] = xn;
            if (w_pre) s2 += xn * xn;
        }
    }
    if (!w_pre) return;

    __syncthreads();
    smem[t] = s2;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) smem[t] += smem[t + d];
        __syncthreads();
    }
    const float inv2 = 1.F / sqrtf(smem[0] / static_cast<float>(width) + eps_pre);
    float peak = 0.F;
    if (use_cache) {
        unsigned idx = 0U;
        for (unsigned j = t; j < width; j += 256U, ++idx) {
            const float xv = cached[idx];
            const float w2 = weight::scalar_float::u2f(unsigned(w_pre[j]) << 16) + 1.F;
            const float yn = weight::scalar_float::bf16_round(xv * inv2 * w2);
            y_next[base + j] = yn;
            if (peaks) peak = fmaxf(peak, fabsf(yn));
        }
    } else {
        for (unsigned j = t; j < width; j += 256U) {
            const float xv = x[base + j];
            const float w2 = weight::scalar_float::u2f(unsigned(w_pre[j]) << 16) + 1.F;
            const float yn = weight::scalar_float::bf16_round(xv * inv2 * w2);
            y_next[base + j] = yn;
            if (peaks) peak = fmaxf(peak, fabsf(yn));
        }
    }
    if (peaks) {
        __syncthreads();
        smem[t] = peak;
        __syncthreads();
        for (unsigned d = 128U; d; d >>= 1) {
            if (t < d) smem[t] = fmaxf(smem[t], smem[t + d]);
            __syncthreads();
        }
        if (!t) peaks[row] = smem[0];
    }
}

__global__ void concat_halves_bf16(const float* local, const float* remote, float* dst,
                                   unsigned half_width, unsigned rank) {
    unsigned i = blockIdx.x * 256U + threadIdx.x;
    unsigned pair_hw = half_width / 2U;
    unsigned row = i / pair_hw, col2 = i % pair_hw;
    const unsigned* left = reinterpret_cast<const unsigned*>(rank ? remote : local);
    const unsigned* right = reinterpret_cast<const unsigned*>(rank ? local : remote);
    unsigned lv = left[i], rv = right[i];
    unsigned base = row * (half_width * 2U);
    dst[base + 2U * col2] = weight::scalar_float::u2f(lv << 16);
    dst[base + 2U * col2 + 1U] = weight::scalar_float::u2f(lv & 0xFFFF0000U);
    dst[base + half_width + 2U * col2] = weight::scalar_float::u2f(rv << 16);
    dst[base + half_width + 2U * col2 + 1U] = weight::scalar_float::u2f(rv & 0xFFFF0000U);
}

__global__ void concat_halves(const float* local, const float* remote, float* dst,
                              unsigned half_width, unsigned rank) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned row=i/half_width, col=i%half_width;
    const float* left=rank ? remote : local;
    const float* right=rank ? local : remote;
    dst[row*(half_width*2)+col]=left[i];
    dst[row*(half_width*2)+half_width+col]=right[i];
}

__global__ void pack_shortlist(const float* scores, const unsigned* ids, float* dst, unsigned count) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    if (i<count) {
        dst[i]=scores[i];
        reinterpret_cast<unsigned*>(dst+count)[i]=ids[i];
    }
}

__global__ void unpack_shortlist(const float* local, const float* remote,
                                 float* scores, unsigned* ids, unsigned rows, unsigned k) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned total=rows*k;
    if (i<total) {
        unsigned r=i/k, c=i%k;
        unsigned base=r*(k*2);
        scores[base+c]=local[i];
        ids[base+c]=reinterpret_cast<const unsigned*>(local+total)[i];
        scores[base+k+c]=remote[i];
        ids[base+k+c]=reinterpret_cast<const unsigned*>(remote+total)[i];
    }
}

__global__ void row_peak(const float* x, unsigned width, float* peaks) {
    unsigned t=threadIdx.x;
    __shared__ float vals[256];
    float peak=0;
    for (unsigned j=t; j<width; j+=256) peak=fmaxf(peak,fabsf(x[blockIdx.x*width+j]));
    vals[t]=peak;
    __syncthreads();
    for (unsigned d=128; d; d/=2) {
        if (t<d) vals[t]=fmaxf(vals[t],vals[t+d]);
        __syncthreads();
    }
    if (!t) peaks[blockIdx.x]=vals[0];
    // Replay frames use whole cache lines. Clear unused words before DMA.
    if (!blockIdx.x && t>=gridDim.x && t<16) peaks[t]=0;
}
} // namespace strix::dist
