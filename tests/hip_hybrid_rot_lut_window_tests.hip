// Hybrid overlay head window (strix/hip_hybrid_rot_lut_overlay.hpp, GPU): a tensor-parallel rank that uploads only
// its vocabulary rows of the pack head (HybridDevice::load with a RowWindow) computes, for every pass and row count,
// the same bits as the previous load that uploaded the whole head and launched the rank's window of it.
//   window   rank r of 2 uploads rows [r * V / 2, +V / 2) only; device bytes == rot_lut::resident_bytes of the window;
//            whole bytes - window bytes == trimmed_bytes(); the two ranks' windows are disjoint and cover the head
//   bits     decode M = 1..4 and prefill M = 17 / 64 (integer route): window load == whole load, bit for bit
//   bounds   a window outside the head declines the load; a slice outside the resident rows declines head_window
//   drafter  a drafter-labelled head keeps the incumbent on target passes (the family must keep its own head)
// The synthetic pack is coded on the host (rot_lut_family_fixture.cpp); this unit sees the written file only.
#include "glm/load/glm_hybrid_rot_lut.hpp"
#include "rot_lut_family_fixture.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_hybrid_rot_lut_overlay.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace hy = strix::weight::hybrid_rot_lut;
namespace rl = strix::weight::rot_lut;
namespace dev = strix::hip_rot_lut;
namespace fixture = strix::test::rot_lut_family;
using strix::hip_check;

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

template <class T> struct Mirror {
    T* device = nullptr;
    std::vector<T> host;
    explicit Mirror(std::size_t n) : host(n) {
        hip_check(hipMalloc(&device, std::max<std::size_t>(1U, n) * sizeof(T)), "hipMalloc");
    }
    Mirror(const Mirror&) = delete;
    Mirror& operator=(const Mirror&) = delete;
    ~Mirror() { static_cast<void>(hipFree(device)); }
    void up() { hip_check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload"); }
    void down() { hip_check(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost), "download"); }
};

constexpr std::uint32_t kVocab = 256U, kHidden = 512U, kWorld = 2U;

hy::Overlay open_overlay(const std::string& path, const strix::weight::Digest256& checkpoint, std::ostream& log) {
    hy::Request request;
    request.pack = path;
    request.checkpoint = checkpoint;
    request.tier = hy::Tier::turbo;
    return hy::Overlay::open(strix::glm::hybrid_rot_lut::kFamily, request, "phase=load", log);
}

// Same inputs through both heads' windows: every byte of the outputs must match.
bool same_bits(const dev::HybridDevice& a, const dev::HybridDevice::HeadWindow& wa, const dev::HybridDevice& b,
               const dev::HybridDevice::HeadWindow& wb, hy::Pass pass, unsigned rows) {
    Mirror<float> input(std::size_t{rows} * kHidden), out_a(std::size_t{rows} * wa.view.rows), out_b(std::size_t{rows} * wb.view.rows);
    std::mt19937 rng(rows * 977U + static_cast<unsigned>(pass));
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& x : input.host) x = dist(rng);
    input.up();
    std::fill(out_a.host.begin(), out_a.host.end(), -1.0F);
    std::fill(out_b.host.begin(), out_b.host.end(), -2.0F);
    out_a.up();
    out_b.up();
    const bool la = a.launch(wa.view, wa.role, pass, input.device, rows, out_a.device, nullptr);
    const bool lb = b.launch(wb.view, wb.role, pass, input.device, rows, out_b.device, nullptr);
    hip_check(hipDeviceSynchronize(), "synchronize");
    out_a.down();
    out_b.down();
    return la && lb && out_a.host.size() == out_b.host.size() &&
           std::memcmp(out_a.host.data(), out_b.host.data(), out_a.host.size() * sizeof(float)) == 0;
}

bool run_bits(const std::filesystem::path& dir, unsigned bits) {
    const std::string path = (dir / ("glm-head-" + std::to_string(bits) + ".rotlut-pack")).string();
    const auto checkpoint = fixture::write_single_pack(path, "lm_head.weight", "head", bits, kVocab, kHidden);
    std::ostringstream log;
    const hy::Overlay overlay = open_overlay(path, checkpoint, log);
    check(overlay.on() && overlay.head() && overlay.head()->bound, "the GLM head pack is admitted: " + log.str());
    if (!overlay.on()) return false;
    const auto whole = dev::HybridDevice::load(overlay, hy::kIntegerRows, log);
    if (!whole.on()) {
        std::printf("SKIP hybrid window lut%u: the overlay does not load on this device (%s)\n", bits, log.str().c_str());
        return false;
    }
    check(whole.trimmed_bytes() == 0U, "a whole upload trims nothing");
    check(whole.head()->device.device_bytes() == rl::resident_bytes(bits, kHidden, kVocab), "whole head bytes == resident_bytes");
    std::vector<int> owner(kVocab, -1);
    for (unsigned rank = 0; rank < kWorld; ++rank) {
        const hy::RowWindow rows = hy::even_rows(kVocab, rank, kWorld);
        const std::string who = "lut" + std::to_string(bits) + " rank " + std::to_string(rank);
        for (std::uint32_t r = rows.first; r < rows.first + rows.count; ++r) {
            check(owner[r] == -1, who + ": a vocabulary row is owned by one rank only");
            owner[r] = static_cast<int>(rank);
        }
        const auto part = dev::HybridDevice::load(overlay, hy::kIntegerRows, log, rows);
        check(part.on() && part.head(), who + ": the window loads");
        if (!part.on()) continue;
        const std::uint64_t window_bytes = rl::resident_bytes(bits, kHidden, rows.count);
        check(part.head()->device.device_bytes() == window_bytes && part.head()->device.view().rows == rows.count,
              who + ": only the rank's rows are resident");
        check(part.trimmed_bytes() == rl::resident_bytes(bits, kHidden, kVocab) - window_bytes &&
                  whole.device_bytes() - part.device_bytes() == part.trimmed_bytes() && part.trimmed_bytes() > 0U,
              who + ": trimmed bytes are the other rank's rows");
        const auto wa = whole.head_window(kVocab, kHidden, rows.first, rows.count, log);
        const auto wb = part.head_window(kVocab, kHidden, rows.first, rows.count, log);
        check(wa && wb && wa.view.rows == wb.view.rows && wa.role == wb.role, who + ": both loads serve the slice");
        if (!wa || !wb) continue;
        for (const unsigned m : {1U, 2U, 3U, 4U})
            check(same_bits(whole, wa, part, wb, hy::Pass::decode, m), who + ": decode M=" + std::to_string(m) + " window == whole");
        for (const unsigned m : {4U, 17U, 64U})
            check(same_bits(whole, wa, part, wb, hy::Pass::prefill, m), who + ": prefill M=" + std::to_string(m) + " window == whole");
        // A sub-slice inside the window is served; the other rank's rows are not resident here.
        check(static_cast<bool>(part.head_window(kVocab, kHidden, rows.first + 16U, 32U, log)), who + ": a slice inside the window");
        const hy::RowWindow other = hy::even_rows(kVocab, kWorld - 1U - rank, kWorld);
        check(!part.head_window(kVocab, kHidden, other.first, other.count, log), who + ": the other rank's slice is refused");
        check(!part.head_window(kVocab, kHidden, 0U, kVocab, log), who + ": the whole vocabulary is refused on a window");
    }
    check(std::count(owner.begin(), owner.end(), -1) == 0, "lut" + std::to_string(bits) + ": the windows cover the head");
    check(!dev::HybridDevice::load(overlay, hy::kIntegerRows, log, hy::RowWindow{200U, 100U}).on(),
          "lut" + std::to_string(bits) + ": a window outside the head declines the load");
    return true;
}

void run_drafter(const std::filesystem::path& dir) {
    const std::string path = (dir / "glm-draft-head.rotlut-pack").string();
    const auto checkpoint = fixture::write_single_pack(path, "lm_head.weight", "drafter", 4U, kVocab, kHidden);
    std::ostringstream log;
    const hy::Overlay overlay = open_overlay(path, checkpoint, log);
    const auto part = dev::HybridDevice::load(overlay, hy::kIntegerRows, log, hy::even_rows(kVocab, 1U, kWorld));
    check(part.on(), "the drafter head window loads");
    if (!part.on()) return;
    const auto w = part.head_window(kVocab, kHidden, kVocab / 2U, kVocab / 2U, log);
    check(w && w.role == hy::Role::drafter && !hy::supersedes(w.role), "a drafter head does not supersede the incumbent");
    Mirror<float> input(kHidden), out(kVocab / 2U);
    input.up();
    check(!part.launch(w.view, w.role, hy::Pass::decode, input.device, 1U, out.device, nullptr),
          "a drafter head leaves the target decode to the incumbent");
    check(part.launch(w.view, w.role, hy::Pass::draft, input.device, 1U, out.device, nullptr), "a drafter head serves the draft pass");
    hip_check(hipDeviceSynchronize(), "synchronize");
}

}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP hybrid rot-lut window: no HIP device\n");
        return 0;
    }
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("strix-hybrid-window-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    bool ran = false;
    try {
        ran = run_bits(dir, 4U);
        ran = run_bits(dir, 6U) && ran;
        if (ran) run_drafter(dir);
    } catch (const std::exception& e) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf(ran ? "hybrid rot-lut head window: PASS (window load == whole load bitwise, lut4 + lut6, TP2)\n"
                    : "hybrid rot-lut head window: SKIP\n");
    return 0;
}
