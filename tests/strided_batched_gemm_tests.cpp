#include "strix/core/strided_batched_gemm.hpp"

#include <climits>

using Plan = strix::core::StridedBatchedGemmPlan;
using Call = Plan::Call;

constexpr Plan chunks{256, 2048, 2048, 4, 2048, 2048, 256, 0, 4194304, 524288};
static_assert(chunks.classify(2, 4, 16) == Call::folded);
static_assert(chunks.n * chunks.batch == 8192);
static_assert(Plan{2,2,2,2,2,2,2,4,4,4}.classify() == Call::strided);
static_assert(Plan{2,2,2,1,2,2,2,0,0,0}.classify() == Call::single);
static_assert(Plan{2,2,2,0,2,2,2,4,4,4}.classify() == Call::invalid);
static_assert(Plan{2,2,2,2,2,2,2,0,0,4}.classify() == Call::loop);
static_assert(Plan{2,2,2,2,2,2,2,0,5,4}.classify() == Call::loop);
static_assert(Plan{2,2,2,2,2,2,2,4,4,0}.classify() == Call::invalid);
static_assert(Plan{2,2,2,2,2,2,3,4,4,4}.classify() == Call::invalid);
static_assert(Plan{2,2,2,2,1,2,2,4,4,4}.classify() == Call::invalid);
static_assert(Plan{2,2,2,2,2,2,2,-1,4,4}.classify() == Call::invalid);
static_assert(Plan{2,2,2,2,2,2,2,5,4,4}.classify(2,4,8) == Call::invalid);
static_assert(chunks.classify(2,4,3) == Call::invalid);
static_assert(chunks.classify(2,4,0) == Call::invalid);
static_assert(Plan{2,2,2,4,2,2,2,INT64_MAX/2,4,4}.classify() == Call::invalid);
static_assert(Plan{2,2,2,2,2,2,2,4,4,INT64_MAX/4}.classify() == Call::invalid);
static_assert(Plan{INT_MAX,2,INT_MAX,1,INT_MAX,INT_MAX,INT_MAX,0,0,0}.classify(4,4) == Call::invalid);
static_assert(sizeof(void*) < 8 ||
    Plan{1,1<<30,1,4,1,1,1,0,1<<30,1<<30}.classify() == Call::loop);

int main() {
    alignas(16) std::uint16_t a[16]{}, b[16]{};
    alignas(16) float c[16]{};
    int calls = 0;
    auto run = [&](Plan p, int offset = 0) {
        calls = 0;
        return strix::core::bind_strided_batched_gemm(p, a + offset, b, c, 8, 0, -1,
            [&](int n, auto x, auto y, auto z) {
                const int i = calls++;
                if (x != a + i * p.strideA || y != b + i * p.strideB || z != c + i * p.strideC)
                    return -2;
                if (n != (p.strideA ? 2 : 8)) return -3;
                return i == 1 ? 7 : 0;
            },
            [&](const Plan& q, auto, auto, auto) {
                ++calls;
                return q.batch == 4 && q.strideA && q.strideB ? 9 : -4;
            });
    };
    Plan p{2,2,2,4,2,2,2,0,4,4};
    if (run(p) != 0 || calls != 1) return 1;
    if (run(p, 1) != -1 || calls) return 2;
    p.strideA = 4;
    if (run(p) != 9 || calls != 1) return 3;
    p.strideB = 0;
    if (run(p) != 7 || calls != 2) return 4;
    p.batch = 0;
    if (run(p) != -1 || calls) return 5;
}
