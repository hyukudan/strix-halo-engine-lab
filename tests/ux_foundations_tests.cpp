#include "strix/cli/nvme_probe.hpp"
#include "strix/deploy/pair_recovery.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

constexpr std::uint64_t GiB(std::uint64_t n) {
    return n * 1024ULL * 1024ULL * 1024ULL;
}

void test_normalize_physical_device_id() {
    using strix::cli::normalize_physical_device_id;
    check(normalize_physical_device_id("/dev/nvme0n1p1") == "/dev/nvme0n1",
          "nvme partition p1 strips to base device");
    check(normalize_physical_device_id("/dev/nvme0n1p2") == "/dev/nvme0n1",
          "nvme partition p2 strips to same base device");
    check(normalize_physical_device_id("/dev/nvme1n1p1") == "/dev/nvme1n1",
          "second nvme device keeps distinct id");
    check(normalize_physical_device_id("/dev/sda1") == "/dev/sda",
          "sata partition strips digits");
    check(normalize_physical_device_id("/dev/sda2") == "/dev/sda",
          "sata partition 2 strips to same base device");
    check(normalize_physical_device_id(R"(\\.\PhysicalDrive0)") == "PhysicalDrive0",
          "windows PhysicalDrive0 normalized");
    check(normalize_physical_device_id(R"(\\.\physicaldrive0)") == "PhysicalDrive0",
          "windows PhysicalDrive0 case-insensitive normalized");
    check(normalize_physical_device_id(R"(\\.\PhysicalDrive1)") == "PhysicalDrive1",
          "windows PhysicalDrive1 distinct");
    check(normalize_physical_device_id("   ").empty(),
          "whitespace-only id normalizes to empty");
}

void test_striping_same_drive_rejected() {
    using namespace strix::cli;
    const std::vector<StorageVolume> volumes = {
        {"/mnt/nvme0_part1", "/dev/nvme0n1p1", "NVMe A", StorageKind::nvme, GiB(500), GiB(120), 6.0},
        {"/mnt/nvme0_part2", "/dev/nvme0n1p2", "NVMe A", StorageKind::nvme, GiB(500), GiB(300), 6.0},
    };
    const auto advice = advise_weight_striping(volumes);
    check(!advice.should_stripe, "never stripe two partitions on same physical NVMe");
    check(advice.selected.size() == 1, "only one partition selected per physical device");
    check(advice.weight_dirs.size() == 1 && advice.weight_dirs[0] == "/mnt/nvme0_part2",
          "chooses partition with largest free space on duplicate physical device");
    check(approx_eq(advice.estimated_throughput_factor, 1.0),
          "single physical device throughput factor is 1.0");
    check(advice.skipped.size() == 1, "duplicate partition recorded in skipped diagnostics");
}

void test_striping_distinct_drives() {
    using namespace strix::cli;
    const std::vector<StorageVolume> volumes = {
        {"/mnt/nvme0", "/dev/nvme0n1p1", "Gen5 NVMe", StorageKind::nvme, GiB(2000), GiB(1200), 7.0},
        {"/mnt/nvme1", "/dev/nvme1n1p1", "Gen4 NVMe", StorageKind::nvme, GiB(1000), GiB(800), 3.5},
        {"/mnt/nvme0_extra", "/dev/nvme0n1p2", "Gen5 NVMe", StorageKind::nvme, GiB(500), GiB(200), 7.0},
    };
    const auto advice = advise_weight_striping(volumes);
    check(advice.should_stripe, "stripes across two distinct physical NVMe devices");
    check(advice.selected.size() == 2, "selects exactly two distinct devices");
    check(advice.weight_dirs[0] == "/mnt/nvme0" && advice.weight_dirs[1] == "/mnt/nvme1",
          "orders distinct devices by descending sequential read speed");
    check(approx_eq(advice.estimated_aggregate_gb_ps, 10.5),
          "aggregate sequential read sums distinct devices");
    check(approx_eq(advice.estimated_throughput_factor, 1.5),
          "throughput factor is aggregate / best single device (10.5 / 7.0 = 1.5)");
    check(advice.total_free_bytes == GiB(2000),
          "total free bytes sums selected distinct partitions");
    check(format_weight_dirs_flag(advice) == "--weight-dirs /mnt/nvme0,/mnt/nvme1",
          "formats --weight-dirs flag cleanly");
}

void test_striping_low_free_space_and_ineligible() {
    using namespace strix::cli;
    StripingPolicy policy;
    policy.min_free_bytes = GiB(50);
    const std::vector<StorageVolume> volumes = {
        {"/mnt/nvme_full", "/dev/nvme0n1", "NVMe Full", StorageKind::nvme, GiB(500), GiB(20), 6.0},
        {"/mnt/hdd", "/dev/sda1", "HDD", StorageKind::hdd, GiB(4000), GiB(3000), 0.2},
        {"/tmp", "", "tmpfs", StorageKind::virtual_fs, GiB(64), GiB(60), 0.0},
        {"/mnt/unknown_id", "", "NVMe ?", StorageKind::nvme, GiB(500), GiB(400), 5.0},
        {"/mnt/nvme_ok", "/dev/nvme1n1", "NVMe OK", StorageKind::nvme, GiB(1000), GiB(500), 5.0},
    };
    const auto advice = advise_weight_striping(volumes, policy);
    check(!advice.should_stripe, "single eligible NVMe does not stripe");
    check(advice.selected.size() == 1 && advice.selected[0].mount_point == "/mnt/nvme_ok",
          "low-free-space, HDD, virtual_fs, and unknown-id volumes are excluded");
    check(advice.skipped.size() == 4, "all four excluded volumes have diagnostics");

    // SATA SSD fallback when no NVMe qualifies
    const std::vector<StorageVolume> sata_only = {
        {"D:\\", R"(\\.\PhysicalDrive0)", "SATA A", StorageKind::sata_ssd, GiB(500), GiB(200), 0.55},
        {"E:\\", R"(\\.\PhysicalDrive1)", "SATA B", StorageKind::sata_ssd, GiB(500), GiB(200), 0.55},
    };
    const auto no_fallback = advise_weight_striping(sata_only, policy);
    check(no_fallback.selected.empty(), "SATA SSD rejected when allow_sata_ssd is false");
    policy.allow_sata_ssd = true;
    const auto with_fallback = advise_weight_striping(sata_only, policy);
    check(with_fallback.should_stripe && with_fallback.selected.size() == 2,
          "SATA SSD fallback stripes across distinct PhysicalDrive devices when enabled");
}

void test_pair_recovery_local_fallback() {
    using namespace strix::deploy;
    PairRecoveryConfig cfg;
    cfg.fits_locally = true;
    cfg.expected_execution_identity = "strix-worker-v1|qwen|q4|fast";
    cfg.expected_model_id = "qwen3.8-flash";
    cfg.local_instance_id = "node-a-1";
    PairRecoveryStateMachine sm(cfg);

    check(sm.state() == PairState::healthy && sm.can_serve_requests(), "starts Healthy");

    const auto t1 = sm.on_event({PairEvent::Kind::peer_lost, 1000, std::nullopt, "link down"});
    check(t1.to == PairState::local_fallback, "fits_locally transitions to LocalFallback");
    check(t1.http_status == 200 && t1.action == PairActionKind::serve_local_only,
          "LocalFallback keeps serving HTTP 200 locally without switching models");
    check(sm.can_serve_requests() && !sm.should_return_503(), "can serve requests in LocalFallback");

    const auto t2 = sm.on_event({PairEvent::Kind::reconnect_transport_up, 2000});
    check(t2.to == PairState::verifying_identity, "returning peer requires identity verification");

    PairIdentity good{"strix-worker-v1|qwen|q4|fast", "qwen3.8-flash", "node-b-1", 2, 1};
    const auto t3 = sm.on_event({PairEvent::Kind::identity_received, 2100, good});
    check(t3.to == PairState::healthy && t3.http_status == 200,
          "verified peer restores Healthy sharded state");
}

void test_pair_recovery_503_backoff_and_caps() {
    using namespace strix::deploy;
    PairRecoveryConfig cfg;
    cfg.fits_locally = false;
    cfg.initial_backoff_ms = 200;
    cfg.max_backoff_ms = 500;
    cfg.backoff_multiplier = 2.0;
    cfg.max_retries = 3;
    cfg.expected_execution_identity = "strix-worker-v1|ds|q4|fast";
    cfg.expected_model_id = "deepseek-v4.1-flash";
    cfg.local_instance_id = "node-a-1";
    PairRecoveryStateMachine sm(cfg);

    check(sm.compute_backoff_ms(0) == 200, "backoff attempt 0 = initial");
    check(sm.compute_backoff_ms(1) == 400, "backoff attempt 1 = 2x initial");
    check(sm.compute_backoff_ms(2) == 500, "backoff attempt 2 capped at max_backoff_ms");
    check(sm.compute_backoff_ms(10) == 500, "backoff attempt 10 remains capped");

    const auto t0 = sm.on_event({PairEvent::Kind::peer_lost, 1000});
    check(t0.to == PairState::returning_503 && t0.http_status == 503 && t0.backoff_ms == 200,
          "non-local-fit enters Returning503 with initial backoff");
    check(!sm.can_serve_requests() && sm.should_return_503(), "returns 503 while disconnected");

    // Tick too early stays in Returning503
    const auto early = sm.on_event({PairEvent::Kind::tick, 1100});
    check(early.to == PairState::returning_503, "early tick does not start reconnect");

    // Retry 1 -> fail (backoff 400)
    const auto r1 = sm.on_event({PairEvent::Kind::tick, 1200});
    check(r1.to == PairState::reconnecting && r1.attempt == 1, "retry 1 enters Reconnecting");
    const auto f1 = sm.on_event({PairEvent::Kind::reconnect_transport_failed, 1250});
    check(f1.to == PairState::returning_503 && f1.backoff_ms == 400 && f1.next_retry_at_ms == 1650,
          "retry 1 failure doubles backoff to 400ms");

    // Retry 2 -> fail (backoff capped at 500)
    const auto r2 = sm.on_event({PairEvent::Kind::tick, 1650});
    check(r2.to == PairState::reconnecting && r2.attempt == 2, "retry 2 enters Reconnecting");
    const auto f2 = sm.on_event({PairEvent::Kind::reconnect_transport_failed, 1700});
    check(f2.to == PairState::returning_503 && f2.backoff_ms == 500 && f2.next_retry_at_ms == 2200,
          "retry 2 failure caps backoff at 500ms");

    // Retry 3 -> fail -> Failed (bounded retries)
    const auto r3 = sm.on_event({PairEvent::Kind::tick, 2200});
    check(r3.to == PairState::reconnecting && r3.attempt == 3, "retry 3 enters Reconnecting");
    const auto f3 = sm.on_event({PairEvent::Kind::reconnect_transport_failed, 2250});
    check(f3.to == PairState::failed && f3.http_status == 503 &&
              f3.action == PairActionKind::escalate_failed,
          "exhausted retries escalate to Failed returning 503");

    // Manual reset allows fresh retry cycle
    const auto reset = sm.on_event({PairEvent::Kind::manual_reset, 3000});
    check(reset.to == PairState::returning_503 && sm.retry_count() == 0,
          "manual_reset returns Failed state to retryable Returning503");
}

void test_pair_recovery_identity_mismatch_aborts() {
    using namespace strix::deploy;
    auto run_case = [](const PairIdentity& peer, const std::string& label) {
        PairRecoveryConfig cfg;
        cfg.fits_locally = false;
        cfg.expected_execution_identity = "strix-worker-v1|ds|q4|fast";
        cfg.expected_model_id = "deepseek-v4.1-flash";
        cfg.local_instance_id = "node-a-1";
        cfg.expected_world_size = 2;
        PairRecoveryStateMachine sm(cfg);

        (void)sm.on_event({PairEvent::Kind::peer_lost, 100});
        (void)sm.on_event({PairEvent::Kind::tick, 500});
        (void)sm.on_event({PairEvent::Kind::reconnect_transport_up, 550});
        check(sm.state() == PairState::verifying_identity, label + ": in VerifyingIdentity");

        const auto res = sm.on_event({PairEvent::Kind::identity_received, 600, peer});
        check(res.to == PairState::failed && res.http_status == 503 &&
                  res.action == PairActionKind::escalate_failed,
              label + ": mismatch aborts reconnect into Failed (503)");
    };

    run_case({"strix-worker-v1|ds|q4|turbo", "deepseek-v4.1-flash", "node-b-1", 2, 1},
             "execution_identity mismatch");
    run_case({"strix-worker-v1|ds|q4|fast", "qwen3.8-flash", "node-b-1", 2, 1},
             "model_id mismatch");
    run_case({"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-a-1", 2, 1},
             "duplicate local worker_instance_id");
    run_case({"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "", 2, 1},
             "empty worker_instance_id");
    run_case({"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 4, 1},
             "world_size mismatch");
}

} // namespace

int main() {
    test_normalize_physical_device_id();
    test_striping_same_drive_rejected();
    test_striping_distinct_drives();
    test_striping_low_free_space_and_ineligible();
    test_pair_recovery_local_fallback();
    test_pair_recovery_503_backoff_and_caps();
    test_pair_recovery_identity_mismatch_aborts();

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ux_foundations_tests: all checks passed\n";
    return 0;
}
