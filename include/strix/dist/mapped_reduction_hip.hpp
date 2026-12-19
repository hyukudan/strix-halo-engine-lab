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
public:
    MappedReduction(Transport& link, unsigned rank, unsigned capacity, DeviceExchange* direct)
        : link_(link), order_(rank), direct_(direct), local_(direct?capacity:0), remote_(direct?capacity:0),
          tx_(direct?0:capacity), rx_(direct?0:capacity), capacity_(capacity) {}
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
    void submit(hipStream_t stream, unsigned count) {
        if (count>capacity_) throw std::invalid_argument("reduction exceeds UMA frame");
        if (direct_) {
            if (recording_) {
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
                direct_->start(stream,local()+base,bytes,{order_.header().round,sequence_++,count,0});
                direct_->finish(stream,remote()+base);
            }
            return;
        }
        auto& request=requests_.try_emplace(count,Request{this,count}).first->second;
        device::native::check(hipLaunchHostFunc(stream,exchange,&request),"enqueue UMA exchange");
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
