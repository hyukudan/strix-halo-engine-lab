// Execute the copy kernels one lane at a time on CPU memory. The launch,
// device atomics and block barrier are modelled. This is a bounds, terminal
// flag and wire-layout test, not a device coherency test.
#include "strix/dist/gpu_direct_copy.hpp"
#include "xport/channel_wait.hpp"
#include "xport/hip_channel_runtime.hpp"
#include "xport/tp_gather_traits.hpp"
#include "xport/wire.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("transport copy invariant");
}
struct Index { unsigned x; };
Index gridDim{2}, blockIdx{}, threadIdx{};
unsigned publications = 0;
struct Trap {};
} // namespace

namespace strix::xport {
void publish(const ProducerTarget&, unsigned) { ++publications; }
void wait_view(const RxView& v) {
    struct Poll {
        RxView view;
        std::uint64_t load_rx() const { return *view.flag; }
        bool aborted() const { return *view.abort != 0; }
        bool expired() const { return true; }
        void record_abort(std::uint64_t seq) { *view.abort = seq; }
        void pause_rx() {}
        void pause_gate() {}
        std::uint64_t load_gate() const { throw std::logic_error("copy used stale gate"); }
        void release_gate(std::uint64_t) { throw std::logic_error("copy wrote gate"); }
    } poll{v};
    require(v.gate == nullptr);
    if (!wait_rx_lane(v.sequence, false, false, poll)) throw Trap{};
}
} // namespace strix::xport

#define __global__
#define __launch_bounds__(...)
#include "xport/channel_publish_hip.hpp"
#undef __launch_bounds__
#undef __global__

namespace strix::xport {
template<>
void Channel<tp_gather::Traits>::acquire_view(RxView view, hipStream_t, void* dst, std::size_t bytes) {
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < hip::kCopyThreads; ++threadIdx.x)
            hip::acquire_copy_kernel(view, static_cast<std::byte*>(dst), bytes);
}
} // namespace strix::xport

namespace {
void headers() {
    using namespace strix::dist;
    alignas(16) std::array<unsigned, 64> words{};
    const GpuDirectHeader expected{gpu_direct_header_magic, 77, 89, 11, 42, 0x1234567887654321ULL, 2, 5, 0};
    for (std::size_t base = 0; base < 4; ++base) {
        for (std::size_t bytes = 1; bytes <= 129; ++bytes) {
            words.fill(0xababababU);
            auto* p = gpu_direct_header_words(words.data() + base, bytes);
            require(p == words.data() + base + (bytes + 3U) / 4U);
            gpu_direct_store_header(p, expected);
            require(p[-1] == 0xababababU && p[16] == 0xababababU);
            require(!std::memcmp(p, &expected, sizeof(expected)));
            const auto actual = gpu_direct_load_header(p);
            require(!std::memcmp(&actual, &expected, sizeof(expected)));
        }
    }
    GpuDirectParts parts{};
    parts.count = 2;
    parts.slot[0] = words.data();
    for (std::size_t base = 0; base < 4; ++base)
        for (std::size_t offset = 0; offset < 4; ++offset)
            for (std::size_t message = 0; message < 4; ++message) {
                parts.slot[1] = words.data() + base;
                parts.offset[1] = 4U * offset;
                require(gpu_direct_vector_copy(parts, words.data() + message) == !(base | offset | message));
            }
}

void copies() {
    using namespace strix::xport;
    using Runtime = HipChannelRuntime<tp_gather::Traits>;
    alignas(16) std::array<std::byte, 8256> src{}, dst{}, expected{};
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<std::byte>(i % 251U);
    std::uint64_t rx = 7, gate = 7, abort = 0;
    RxView view{src.data(), &rx, 7, &gate, &abort, 1};
    for (const auto bytes : {1U, 15U, 16U, 31U, 4097U, 8195U})
        for (unsigned from = 0; from < 16; ++from)
            for (unsigned to = 0; to < 16; ++to) {
                expected.fill(std::byte{0xff});
                dst = expected;
                std::memcpy(expected.data() + to, src.data() + from, bytes);
                for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
                    for (threadIdx.x = 0; threadIdx.x < hip::kCopyThreads; ++threadIdx.x)
                        hip::copy_publish_kernel(dst.data() + to, src.data() + from, bytes, {});
                require(dst == expected && publications == gridDim.x * hip::kCopyThreads);
                publications = 0;
                dst.fill(std::byte{0xff});
                view.payload = src.data() + from;
                Runtime::copy(dst.data() + to, view, bytes, nullptr);
                require(dst == expected);
            }
    for (auto flag : {kTerminalRx, std::uint64_t{7}, std::uint64_t{6}}) {
        rx = flag;
        abort = flag == 7 ? 1 : 0;
        dst.fill(std::byte{0xff});
        expected = dst;
        bool trapped = false;
        try { Runtime::copy(dst.data(), view, 256, nullptr); } catch (Trap&) { trapped = true; }
        require(trapped && expected == dst);
        if (flag == 6) require(abort == 7);
        trapped = false;
        try { Runtime::acquire(view, nullptr); } catch (Trap&) { trapped = true; }
        require(trapped);
    }
    constexpr auto plan = tp_gather::Traits::kPlan;
    static_assert(channel_crc_plan(plan, true, true) == plan);
    static_assert(channel_crc_plan(plan, false, false) != channel_crc_plan(plan, true, false));
    static_assert(channel_crc_plan(plan, true, false) != channel_crc_plan(plan, true, true));
}
} // namespace

int main() {
    headers();
    copies();
}
