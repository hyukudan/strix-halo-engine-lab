#include <hip/hip_runtime.h>
#include "strix/hip_ds41_formats.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
template<class T>
T* alloc(unsigned count) {
    T* p = nullptr;
    check(hipMalloc(&p, sizeof(T) * count));
    return p;
}
}

int main() {
    using namespace strix;
    tier::StackRouteSet<48> routes;
    for (unsigned i = 0; i < 48; ++i)
        if (!routes.insert(i) || !routes.insert(i)) return 1;
    if (routes.insert(48)) return 2;
    std::array<int, 48> slots{};
    for (unsigned i = 0; i < 48; ++i) slots[i] = static_cast<int>(47 - i);
    const tier::RouteDirectory host{slots.data()};
    if (host.lookup(47) != 0) return 3;
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    auto* directory = alloc<int>(48);
    auto* frozen = alloc<int>(48);
    auto* ids = alloc<unsigned>(48);
    auto* base = alloc<unsigned>(2);
    auto* n = alloc<unsigned>(1);
    auto* landed = alloc<int>(48);
    tier::BailoutMailbox* box = nullptr;
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&box), sizeof(*box), hipDeviceMallocUncached));
    check(hipMemcpy(ids, routes.ids.data(), sizeof(routes.ids), hipMemcpyHostToDevice));
    check(hipMemcpy(n, &routes.size, sizeof(unsigned), hipMemcpyHostToDevice));
    check(hipMemset(base, 0, 2 * sizeof(unsigned)));
    check(hipMemcpy(landed, slots.data(), sizeof(slots), hipMemcpyHostToDevice));
    ds41::ResidentRoutesView view{};
    view.unit_base = base;
    view.slot_of = directory;
    view.layer = 1;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    check(hipMemsetAsync(box, 0, sizeof(*box), stream));
    ds41::enqueue_route_probe(view, 48, ids, 48, n, nullptr, frozen, box, false, stream);
    check(hipMemcpyAsync(directory, landed, sizeof(slots), hipMemcpyDeviceToDevice, stream));
    ds41::enqueue_route_probe(view, 48, ids, 48, n, nullptr, frozen, box, true, stream);
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (bool cold : {false, true, false}) {
        auto initial = slots;
        if (cold) initial[3] = initial[47] = -1;
        check(hipMemcpy(directory, initial.data(), sizeof(slots), hipMemcpyHostToDevice));
        check(hipGraphLaunch(exec, stream));
        check(hipStreamSynchronize(stream));
        tier::BailoutMailbox reply{};
        check(hipMemcpy(&reply, box, sizeof(reply), hipMemcpyDeviceToHost));
        check(hipMemcpy(initial.data(), frozen, sizeof(slots), hipMemcpyDeviceToHost));
        if (initial != slots || reply.miss_mask != (cold ? (1ULL << 47) | 8ULL : 0ULL) ||
            reply.misses[1] != (cold ? 2 : 0) || (cold && reply.layer != 1)) return 4;
    }
    check(hipGraphExecDestroy(exec));
    check(hipGraphDestroy(graph));
    check(hipStreamDestroy(stream));
    for (void* p : std::array<void*, 7>{directory, frozen, ids, base, n, landed, box}) check(hipFree(p));
}
