// Host contract of one screened-head enqueue (core/screened_head_plan.hpp): the launch record a resident screen binds for
// the INT8 packed head and the BF16 head at K 2304 is valid for every lane count up to kMaxLanes, each broken argument is
// named by launch_fault, and pass 2 of a packed head launches the rescore kernels' own block (kRescoreWaves warps).
#include "core/screened_head.hpp"
#include "core/screened_head_candidates.hpp"
#include "core/screened_head_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace {

namespace plan = strix::core::screened_head_plan;
namespace sh = strix::core::screened_head;
namespace packed = strix::core::screened_head_candidates;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0U) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s (%u)\n", what, a);
}

// Fake device addresses: only their values are checked by the contract (no dereference).
template <class T>
T* at(std::uintptr_t address) {
    return reinterpret_cast<T*>(address);
}

constexpr unsigned kRows = 200058U;  // the --packed-head-bench head
constexpr unsigned kWidth = 2304U;
constexpr std::size_t kOptinShared = 99U * 1024U;  // sm_120 opt-in limit per block

enum class Head { int8_packed, bf16 };

plan::Launch make(Head head, unsigned lanes) {
    const auto layout = sh::plane_layout(kWidth, plan::kPackedPlaneBits);
    plan::HeadSpec spec{};
    spec.rows = kRows;
    spec.width = kWidth;
    spec.softcap = 30.0F;
    if (head == Head::int8_packed)
        spec.candidates = {at<const std::uint8_t>(0x20000000U), at<const float>(0x20000000U + std::uintptr_t{kRows} * kWidth),
                           packed::Format::int8_row, false};
    else
        spec.weights = at<const std::uint16_t>(0x20000000U);
    plan::PlaneView view{at<const std::uint8_t>(0x40000000U), at<const float>(0x48000000U), at<const float>(0x49000000U),
                         layout.row_bytes, layout.scales_offset, 1.0F, kRows, kWidth, plan::kPackedPlaneBits};
    plan::Launch a{view, sh::make_bound(kWidth), spec, at<const float>(0x50000000U), at<std::uint8_t>(0x60000000U),
                   plan::kCapacity, lanes, kWidth, plan::Grids{188U * 8U, 188U * 2U, 188U * 4U}};
    a.pass1_lanes = plan::pass1_lanes(kWidth, lanes, kOptinShared);
    return a;
}

void lane_limits(Head head) {
    for (unsigned lanes = 1U; lanes <= plan::kMaxLanes; ++lanes) {
        const auto a = make(head, lanes);
        expect(plan::launch_fault(a) == plan::LaunchFault::none, "lanes 1..kMaxLanes valid", lanes);
        expect(plan::launch_valid(a), "launch_valid agrees with launch_fault", lanes);
        expect(a.pass1_lanes == (lanes >= 8U ? 8U : std::bit_ceil(lanes)), "pass-1 lanes at K 2304 (opt-in shared)", lanes);
        expect(plan::pass1_grid(a).shared_bytes <= kOptinShared, "pass-1 staging fits", lanes);
        const auto pass2 = plan::pass2_grid(a);
        const unsigned threads = pass2.threads[0];
        expect(threads == (head == Head::int8_packed ? plan::kPackedPass2Threads : 256U), "pass-2 block", threads);
        expect(pass2.blocks[1] == lanes, "pass-2 one grid row per lane", lanes);
    }
    // The 48 KiB default limit halves the group at K 2304 (8 lanes stage 72 KiB).
    expect(plan::pass1_lanes(kWidth, 8U, 48U * 1024U) == 4U, "48 KiB stages four lanes");
    auto a = make(head, plan::kMaxLanes + 1U);
    expect(plan::launch_fault(a) == plan::LaunchFault::lanes, "lanes over kMaxLanes");
    a = make(head, 1U);
    a.lanes = 0U;
    expect(plan::launch_fault(a) == plan::LaunchFault::lanes, "lanes 0");
}

void invalid_values(Head head) {
    const auto base = make(head, 8U);
    auto a = base;
    a.pass1_lanes = 3U;
    expect(plan::launch_fault(a) == plan::LaunchFault::pass1_lanes, "pass-1 lanes not a power of two");
    a = base;
    a.pass1_lanes = 0U;
    expect(plan::launch_fault(a) == plan::LaunchFault::pass1_lanes, "pass-1 lanes 0 (width does not fit)");
    a = base;
    a.x_stride = kWidth - 4U;
    expect(plan::launch_fault(a) == plan::LaunchFault::x_stride, "x stride below width");
    a = base;
    a.x_stride = kWidth + 2U;
    expect(plan::launch_fault(a) == plan::LaunchFault::x_stride, "x stride not 4-aligned");
    a = make(head, 1U);
    a.x_stride = 0U;
    expect(plan::launch_fault(a) == plan::LaunchFault::none, "one lane ignores x stride");
    a = base;
    a.x = nullptr;
    expect(plan::launch_fault(a) == plan::LaunchFault::missing_x, "missing x");
    a = base;
    a.x = at<const float>(0x50000008U);
    expect(plan::launch_fault(a) == plan::LaunchFault::x_alignment, "x alignment");
    a = base;
    a.scratch = at<std::uint8_t>(0x60000080U);
    expect(plan::launch_fault(a) == plan::LaunchFault::scratch_alignment, "scratch alignment");
    a = base;
    a.plane.rows = kRows - 1U;
    expect(plan::launch_fault(a) == plan::LaunchFault::plane_rows, "plane rows");
    a = base;
    a.bound.width = 2048U;
    expect(plan::launch_fault(a) == plan::LaunchFault::bound_width, "bound width");
    a = base;
    a.grids.pass2 = 0U;
    expect(plan::launch_fault(a) == plan::LaunchFault::grids, "zero pass-2 grid");
    a = base;
    a.capacity = 0U;
    expect(plan::launch_fault(a) == plan::LaunchFault::capacity, "capacity 0");
    a = base;
    a.plane.row_bytes += 8U;
    expect(plan::launch_fault(a) == plan::LaunchFault::plane_layout, "plane row bytes");
    a = base;
    if (head == Head::int8_packed) {
        a.head.candidates.scales = nullptr;
        expect(plan::launch_fault(a) == plan::LaunchFault::candidates, "INT8 candidates without scales");
        a = base;
        a.head.candidates.data = at<const std::uint8_t>(0x20000004U);
        expect(plan::launch_fault(a) == plan::LaunchFault::weights_alignment, "INT8 candidate rows alignment");
    } else {
        a.head.weights = nullptr;
        expect(plan::launch_fault(a) == plan::LaunchFault::missing_weights, "BF16 weights missing");
    }
    for (unsigned f = 0U; f < plan::kLaunchFaultNames.size(); ++f)
        expect(!plan::launch_fault_name(static_cast<plan::LaunchFault>(f)).empty(), "every fault is named", f);
    expect(plan::launch_fault_name(static_cast<plan::LaunchFault>(200U)) == "unknown", "out-of-range fault name");
}

void env_switches_not_frozen() {
    const auto set_env = [](const char* key, const char* value) {
#ifdef _WIN32
        return _putenv_s(key, value ? value : "") == 0;
#else
        return (value ? ::setenv(key, value, 1) : ::unsetenv(key)) == 0;
#endif
    };
    const char* key_bits = "STRIX_QWEN_CLI_SCREENED_LM_HEAD_BITS";
    const char* prior = strix::envcfg::lookup_unrecorded(key_bits);
    const std::string saved_bits = prior ? prior : "";
    const bool was_set = prior != nullptr;
    expect(set_env(key_bits, nullptr) && plan::qwen_cli_q8_plane_bits() == 4U, "CLI default width");
    for (unsigned bits : {4U, 6U}) {
        expect(set_env(key_bits, std::to_string(bits).c_str()) && plan::qwen_cli_q8_plane_bits() == bits,
               "CLI plane width", bits);
        expect(sh::dispatch_plane_bits(bits, []<unsigned Bits> { return Bits; }) == bits, "dispatch", bits);
    }
    for (const char* bad : {"2", "5", "8", "06", "6x", " 4"}) {
        expect(set_env(key_bits, bad), "set invalid width");
        try {
            (void)plan::qwen_cli_q8_plane_bits();
            expect(false, "invalid CLI width accepted");
        } catch (const std::invalid_argument& e) {
            expect(std::string_view(e.what()).find(key_bits) != std::string_view::npos, "names invalid switch");
        }
    }
    expect(set_env(key_bits, was_set ? saved_bits.c_str() : nullptr), "restore CLI width");
    const auto check_toggle = [&](const char* key, bool (*reader)(), const char* label) {
        const char* prev = strix::envcfg::lookup_unrecorded(key);
        const bool had_prev = prev != nullptr;
        const std::string saved = had_prev ? std::string(prev) : std::string();
        expect(set_env(key, "1"), label, 1U);
        expect(reader(), label, 2U);
        expect(set_env(key, "0"), label, 3U);
        expect(!reader(), label, 4U);
        expect(set_env(key, nullptr), label, 5U);
        expect(reader(), label, 6U);
        expect(set_env(key, had_prev ? saved.c_str() : nullptr), label, 7U);
    };
    check_toggle("STRIX_SCREENED_HEAD", &plan::enabled, "STRIX_SCREENED_HEAD runtime mutation");
    check_toggle("STRIX_HEAD_RESCORE", &plan::rescore_enabled, "STRIX_HEAD_RESCORE runtime mutation");
}

}  // namespace

static void q6k_plane() {
    constexpr unsigned width = 512U, rows = 3U, stride = 424U;
    std::array<std::uint8_t, rows * stride> bytes{};
    std::array<float, rows * width> reference{};
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned g = 0; g < 2U; ++g) {
            auto* b = bytes.data() + r * stride + g * 210U;
            // Low nibbles 1,2,3,4 and upper pairs 0,1,2,3 across the four quarters.
            for (unsigned half = 0; half < 2U; ++half) {
                std::fill_n(b + half * 64U, 32U, std::uint8_t{0x31});
                std::fill_n(b + half * 64U + 32U, 32U, std::uint8_t{0x42});
            }
            std::fill_n(b + 128U, 64U, std::uint8_t{0xe4});
            b[209] = g ? 0x38 : 0x3c; // half 0.5 or 1
            constexpr int codes[] = {-31, -14, 3, 20};
            for (unsigned j = 0; j < 16U; ++j) {
                const int scale = static_cast<int>(j + r) - 8;
                b[192U + j] = static_cast<std::uint8_t>(scale);
                for (unsigned l = 0; l < 16U; ++l) {
                    reference[r * width + g * 256U + j * 16U + l] =
                        static_cast<float>(scale * codes[j / 2U % 4U]) * (g ? 0.5F : 1.0F);
                }
            }
        }
    }
    const auto expected = sh::build_plane_rows(width, rows, 6U, 1U, [&](unsigned r, std::span<float> out) {
        std::copy_n(reference.data() + r * width, width, out.begin());
    });
    const auto actual = plan::plan_resident_q6k(bytes.data(), stride, rows, width, 6U);
    expect(actual.usable && expected.usable && actual.plane.data == expected.data &&
           actual.plane.amplitude == expected.amplitude && actual.plane.residual == expected.residual,
           "Q6_K six-bit plane and bounds");
    expect(!plan::plan_resident_q6k(bytes.data(), 419U, rows, width, 6U).usable &&
           !plan::plan_resident_q6k(bytes.data(), stride, rows, 384U, 6U).usable, "Q6_K geometry");
    bytes[209] = 0x7c;
    expect(!plan::plan_resident_q6k(bytes.data(), stride, rows, width, 6U).usable, "Q6_K infinite scale");
}

int main() {
    q6k_plane();
    plan::CandidateStats stats;
    stats.add({0.F, 1U, plan::kAllRows, 0U}, plan::kCapacity);
    expect(stats.samples == 0 && stats.average() == 0.0 && stats.overflows == 0, "guard has no count");
    stats.add({0.F, 0U, plan::kCapacity, 0U}, plan::kCapacity);
    stats.add({0.F, 0U, plan::kCapacity + 1U, 0U}, plan::kCapacity);
    expect(stats.steps == 3 && stats.fallbacks == 2 && stats.overflows == 1, "strict capacity overflow");
    expect(stats.samples == 2 && stats.minimum == plan::kCapacity && stats.maximum == plan::kCapacity + 1U &&
           stats.average() == plan::kCapacity + 0.5, "include real overflow counts");
    static_assert(plan::Q8Window::admits(129280, 5120, 1));
    static_assert(plan::Q8Window::admits(129280, 5120, 8));
    static_assert(!plan::Q8Window::admits(129280, 5120, 0));
    static_assert(!plan::Q8Window::admits(129280, 5120, 9));
    static_assert(!plan::Q8Window::admits(129281, 5120, 2));
    static_assert(!plan::Q8Window::admits(129280, 5136, 2));
    static_assert(!plan::Q8Window::admits(129280, 8224, 2));
    static_assert(plan::kPackedPass2Threads == packed::kRescoreWaves * 32U, "pass-2 block is the rescore block");
    static_assert(plan::kPackedPass2Threads <= 1024U, "packed pass-2 block fits a launch");
    for (const auto head : {Head::int8_packed, Head::bf16}) {
        lane_limits(head);
        invalid_values(head);
    }
    env_switches_not_frozen();
    if (failures != 0) {
        std::fprintf(stderr, "screened head launch plan: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("SCREENED_HEAD_LAUNCH_PLAN PASS");
    return 0;
}
