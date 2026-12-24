#include "cuda/models/glm/producer/disk_queue.hpp"
#include <tierstream/ts.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using strix::glm::rtxpf::producer::auto_disk_queue_bound;

void check(bool cond, const std::string &msg) {
    if (!cond)
        throw std::runtime_error("FAIL: " + msg);
}

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        if (ch == '\\' || ch == '"')
            out.push_back('\\');
        out.push_back(ch);
    }
    return out;
}

} // namespace

int main() try {
    // Pure formula checks: clamp(6 * L, 8, 24), capped by staging when staging > 0.
    // 1 disk (L=1 -> 8), 2 disks (L=2 -> 12), 3 disks (L=3 -> 18), 4+ disks (L>=4 -> 24).
    check(auto_disk_queue_bound("", 24) == 8, "1 disk, staging=24 -> 8");
    check(auto_disk_queue_bound("d2", 24) == 12, "2 disks, staging=24 -> 12");
    check(auto_disk_queue_bound("d2;d3", 24) == 18, "3 disks, staging=24 -> 18");
    check(auto_disk_queue_bound("d2;d3;d4", 24) == 24, "4 disks, staging=24 -> 24");
    check(auto_disk_queue_bound("d2;d3;d4;d5", 32) == 24, "5 disks, staging=32 -> 24 (clamped)");

    // staging == 0 leaves the unclamped library auto queue (8, 12, 18, 24).
    check(auto_disk_queue_bound("", 0) == 8, "1 disk, staging=0 -> 8");
    check(auto_disk_queue_bound("d2", 0) == 12, "2 disks, staging=0 -> 12");
    check(auto_disk_queue_bound("d2;d3", 0) == 18, "3 disks, staging=0 -> 18");
    check(auto_disk_queue_bound("d2;d3;d4", 0) == 24, "4 disks, staging=0 -> 24");

    // Staging cap enforcement.
    check(auto_disk_queue_bound("", 8) == 8, "1 disk, staging=8 -> 8");
    check(auto_disk_queue_bound("d2", 8) == 8, "2 disks, staging=8 -> 8");
    check(auto_disk_queue_bound("d2;d3", 16) == 16, "3 disks, staging=16 -> 16");
    check(auto_disk_queue_bound("d2", 3) == 3, "2 disks, staging=3 -> 3");
    check(auto_disk_queue_bound("", 1) == 1, "1 disk, staging=1 -> 1");

    // Cross-check against TierStream's real ts_budget_in_dg_library for 1, 2, and 3 disks.
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / ("strix_glm_dq_auto_test_" + std::to_string(stamp));
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{tmp};

    const auto d1 = tmp / "disk1";
    const auto d2 = tmp / "disk2";
    const auto d3 = tmp / "disk3";
    std::filesystem::create_directories(d1);
    std::filesystem::create_directories(d2);
    std::filesystem::create_directories(d3);

    const auto primary = d1 / "glm-units.bin";
    {
        std::ofstream f(primary, std::ios::binary);
        f << "x";
    }
    for (const auto &sec : {d2, d3}) {
        std::ofstream f(sec / "glm-units.bin.stripe.json", std::ios::binary);
        f << "{}";
    }

    const std::string desc_json =
        std::string("{\"schema\":\"strix-stream/desc-v1\",\"engine\":\"glm\",\"unit_align\":256,") +
        "\"sources\":[{\"path\":\"" + json_escape(primary.generic_string()) + "\",\"align\":4096}]," +
        "\"layers\":[{\"index\":0,\"kind\":\"moe\",\"n_units\":288,\"top_k\":8," +
        "\"parts\":[{\"name\":\"expert\",\"source\":0,\"format\":\"x-glm-unit\",\"offset\":0,\"stride\":4096,\"bytes\":4096}]}]}";
    ts_desc *desc = nullptr;
        check(ts_desc_from_json(desc_json.data(), desc_json.size(), &desc) == TS_OK && desc != nullptr,
              std::string("ts_desc_from_json: ") + ts_last_error());
    struct DescGuard {
        ts_desc *d;
        ~DescGuard() { ts_desc_free(d); }
    } desc_guard{desc};

    const std::string dirs_1 = "";
    const std::string dirs_2 = d2.generic_string();
    const std::string dirs_3 = d2.generic_string() + ";" + d3.generic_string();

    struct Case {
        unsigned disks;
        const std::string *weight_dirs;
        unsigned staging;
        unsigned expected;
    };
    const Case cases[] = {
        {1, &dirs_1, 0, 8},
        {2, &dirs_2, 0, 12},
        {3, &dirs_3, 0, 18},
        {1, &dirs_1, 24, 8},
        {2, &dirs_2, 24, 12},
        {3, &dirs_3, 24, 18},
        {1, &dirs_1, 8, 8},
        {2, &dirs_2, 8, 8},
        {3, &dirs_3, 8, 8},
        {3, &dirs_3, 16, 16},
    };
    for (const auto &c : cases) {
        ts_options opt{};
        ts_options_defaults(&opt);
        opt.dg_disk_tier = 1;
        opt.dg_disk_queue = TS_DG_DISK_QUEUE_AUTO;
        opt.dg_disk_staging = c.staging;
        opt.weight_dirs = c.weight_dirs->empty() ? nullptr : c.weight_dirs->c_str();

        ts_budget_in in{};
        ts_budget_in_defaults(&in);
        check(ts_budget_in_dg_library(&in, desc, &opt) == TS_OK, "ts_budget_in_dg_library");

        const unsigned glm_bound = auto_disk_queue_bound(*c.weight_dirs, c.staging);
        check(in.dg_disk_queue == c.expected,
              "library auto queue for " + std::to_string(c.disks) + " disk(s), staging=" +
                  std::to_string(c.staging) + ": expected " + std::to_string(c.expected) + ", got " +
                  std::to_string(in.dg_disk_queue));
        check(glm_bound == in.dg_disk_queue,
              "GLM auto_disk_queue_bound (" + std::to_string(glm_bound) + ") != library (" +
                  std::to_string(in.dg_disk_queue) + ") for " + std::to_string(c.disks) + " disk(s), staging=" +
                  std::to_string(c.staging));
    }

    std::cout << "glm_disk_queue_auto_tests passed (1/2/3 disks match TierStream library: 8/12/18)\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
