#pragma once
#include <hip/hip_runtime.h>
#include "strix/moe/ready_subsets.hpp"
#include <cstdlib>
#include <span>

namespace strix::hip::core {

// The two spans of a publication never share a page. A consumer may
// launch gate/up after the first future, but must join down before use.
class PrefillBanks {
    struct Bank {
        hipEvent_t consumed{};
        std::future<void> gate;
        std::shared_future<void> down;
        ~Bank() {
            if (down.valid()) down.wait();
            if (consumed) (void)hipEventDestroy(consumed);
        }
    } banks_[3];
    unsigned char* host_ = nullptr;
    unsigned char* device_ = nullptr;
    std::size_t matrix_;
    static void check(hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
    }
public:
    static constexpr unsigned width = 16;
    explicit PrefillBanks(std::size_t matrix) : matrix_(matrix) {
        if (!matrix || matrix % 4096) throw std::invalid_argument("unaligned expert matrix");
        for (auto& b : banks_) check(hipEventCreateWithFlags(&b.consumed, hipEventDisableTiming));
        const auto bytes = std::size(banks_) * width * 3 * matrix;
        host_ = static_cast<unsigned char*>(std::aligned_alloc(4096, bytes));
        if (!host_) throw std::bad_alloc();
        const auto status = hipHostRegister(host_, bytes, hipHostRegisterMapped | hipExtHostRegisterCoarseGrained);
        if (status != hipSuccess) { std::free(host_); check(status); }
        const auto mapped = hipHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0);
        if (mapped != hipSuccess) { (void)hipHostUnregister(host_); std::free(host_); check(mapped); }
    }
    ~PrefillBanks() {
        for (auto& b : banks_) {
            if (b.down.valid()) b.down.wait();
            (void)hipEventSynchronize(b.consumed);
        }
        (void)hipHostUnregister(host_);
        std::free(host_);
    }
    PrefillBanks(const PrefillBanks&) = delete;
    PrefillBanks& operator=(const PrefillBanks&) = delete;

    void start(unsigned i, const moe::SubsetSource& source, std::span<const unsigned> local) {
        auto& b = banks_[i];
        if (local.empty() || local.size() > width) throw std::invalid_argument("invalid expert bank");
        check(hipEventSynchronize(b.consumed));
        std::promise<void> gate;
        b.gate = gate.get_future();
        auto* dst = host_ + i * width * 3 * matrix_;
        b.down = std::async(std::launch::async, [source, dst, size = matrix_, gate = std::move(gate),
                                                ids = std::vector<unsigned>(local.begin(), local.end())]() mutable {
            const auto read = [&](bool first) {
                std::vector<ts_mfile_io> reads;
                for (std::size_t j = 0; j < ids.size(); ++j) {
                    const auto off = source.offset + source.stride * ids[j];
                    for (unsigned part = first ? 0U : 1U; part < 3; part += 2)
                        reads.push_back({dst + (3 * j + part) * size, off + part * size, size});
                }
                if (ts_mfile_preadv(source.file.get(), reads.data(), static_cast<unsigned>(reads.size())) != TS_OK)
                    throw std::runtime_error(ts_last_error());
            };
            try { read(true); } catch (...) { gate.set_exception(std::current_exception()); throw; }
            gate.set_value();
            read(false);
        }).share();
    }
    template<class Submit>
    void consume(unsigned i, hipStream_t stream, Submit submit) {
        auto& b = banks_[i];
        b.gate.get();
        try {
            submit(device_ + i * width * 3 * matrix_, b.down);
            b.down.get();
            check(hipEventRecord(b.consumed, stream));
        } catch (...) {
            (void)hipStreamSynchronize(stream);
            throw;
        }
    }
};

} // namespace strix::hip::core
