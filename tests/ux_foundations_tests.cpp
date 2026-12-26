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
    check(normalize_physical_device_id("/dev/nvme0n1p1") == "/dev/nvme0",
          "nvme partition p1 groups by controller nvme0");
    check(normalize_physical_device_id("/dev/nvme0n1p2") == "/dev/nvme0",
          "nvme partition p2 groups by controller nvme0");
    check(normalize_physical_device_id("/dev/nvme0n2") == "/dev/nvme0",
          "nvme second namespace groups by controller nvme0");
    check(normalize_physical_device_id("/dev/nvme1n1p1") == "/dev/nvme1",
          "second nvme controller keeps distinct id");
    check(normalize_physical_device_id("/dev/sda1") == "/dev/sda",
          "sata partition strips digits");
    check(normalize_physical_device_id("/dev/sda2") == "/dev/sda",
          "sata partition 2 strips to same base device");
    check(normalize_physical_device_id(R"(\\.\PhysicalDrive0)") == "physicaldrive0",
          "windows PhysicalDrive0 normalized lowercase without prefix");
    check(normalize_physical_device_id(R"(\\.\physicaldrive0)") == "physicaldrive0",
          "windows PhysicalDrive0 case-insensitive normalized");
    check(normalize_physical_device_id("PhysicalDrive0") == "physicaldrive0",
          "bare PhysicalDrive0 matches \\\\.\\PhysicalDrive0");
    check(normalize_physical_device_id(R"(\\.\PhysicalDrive1)") == "physicaldrive1",
          "windows PhysicalDrive1 distinct");
    check(normalize_physical_device_id("   ").empty(),
          "whitespace-only id normalizes to empty");
}

void test_striping_same_drive_and_namespace_rejected() {
    using namespace strix::cli;
    const std::vector<StorageVolume> volumes = {
        {"/mnt/nvme0_part1", "/dev/nvme0n1p1", "NVMe A", StorageKind::nvme, GiB(500), GiB(120), 6.0},
        {"/mnt/nvme0_part2", "/dev/nvme0n1p2", "NVMe A", StorageKind::nvme, GiB(500), GiB(300), 6.0},
        {"/mnt/nvme0_ns2", "/dev/nvme0n2", "NVMe A NS2", StorageKind::nvme, GiB(500), GiB(200), 6.0},
    };
    const auto advice = advise_weight_striping(volumes);
    check(!advice.should_stripe, "never stripe partitions or namespaces on same NVMe controller");
    check(advice.selected.size() == 1, "only one mount selected per physical controller");
    check(advice.weight_dirs.size() == 1 && advice.weight_dirs[0] == "/mnt/nvme0_part2",
          "chooses mount with largest free space on duplicate controller");
    check(approx_eq(advice.estimated_throughput_factor, 1.0),
          "single physical controller throughput factor is 1.0");
    check(advice.skipped.size() == 2, "duplicate partition and namespace recorded in skipped");
}

void test_striping_distinct_drives_conservative_and_required_total() {
    using namespace strix::cli;
    const std::vector<StorageVolume> volumes = {
        {"/mnt/nvme0", "/dev/nvme0n1p1", "Gen5 NVMe", StorageKind::nvme, GiB(2000), GiB(1200), 7.0},
        {"/mnt/nvme1", "/dev/nvme1n1p1", "Gen4 NVMe", StorageKind::nvme, GiB(1000), GiB(800), 3.5},
        {"/mnt/nvme0_extra", "/dev/nvme0n1p2", "Gen5 NVMe", StorageKind::nvme, GiB(500), GiB(200), 7.0},
    };
    const auto advice = advise_weight_striping(volumes);
    check(advice.should_stripe, "stripes across two distinct physical NVMe controllers");
    check(advice.selected.size() == 2, "selects exactly two distinct controllers");
    check(advice.weight_dirs[0] == "/mnt/nvme0" && advice.weight_dirs[1] == "/mnt/nvme1",
          "orders distinct devices by descending sequential read speed");
    // Conservative equal-stripe estimate: n * min(rate) = 2 * 3.5 = 7.0 GB/s (factor = 7.0 / 7.0 = 1.0)
    check(approx_eq(advice.estimated_aggregate_gb_ps, 7.0),
          "conservative equal-stripe aggregate is n * min(rate) = 7.0 GB/s");
    check(approx_eq(advice.estimated_throughput_factor, 1.0),
          "conservative throughput factor is 7.0 / 7.0 = 1.0");
    check(advice.total_free_bytes == GiB(2000),
          "total free bytes sums selected distinct partitions");
    check(format_weight_dirs_flag(advice) == "--weight-dirs /mnt/nvme0,/mnt/nvme1",
          "formats --weight-dirs flag cleanly");

    // Equal-speed distinct drives yield 2.0x conservative estimate
    const std::vector<StorageVolume> equal_drives = {
        {"/mnt/a", "/dev/nvme0n1", "A", StorageKind::nvme, GiB(1000), GiB(500), 5.0},
        {"/mnt/b", "/dev/nvme1n1", "B", StorageKind::nvme, GiB(1000), GiB(500), 5.0},
    };
    const auto eq_advice = advise_weight_striping(equal_drives);
    check(approx_eq(eq_advice.estimated_aggregate_gb_ps, 10.0),
          "equal drives aggregate is 2 * 5.0 = 10.0 GB/s");
    check(approx_eq(eq_advice.estimated_throughput_factor, 2.0),
          "equal drives factor is 2.0x");

    // required_total_bytes not met -> should_stripe = false
    StripingPolicy req_policy;
    req_policy.required_total_bytes = GiB(3000);
    const auto short_advice = advise_weight_striping(volumes, req_policy);
    check(!short_advice.should_stripe,
          "should_stripe is false when combined free space < required_total_bytes");
}

void test_striping_low_free_space_and_sata_policy() {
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

    // SATA SSD policy must be respected even when require_nvme == false
    const std::vector<StorageVolume> sata_only = {
        {"D:\\", R"(\\.\PhysicalDrive0)", "SATA A", StorageKind::sata_ssd, GiB(500), GiB(200), 0.55},
        {"E:\\", "PhysicalDrive1", "SATA B", StorageKind::sata_ssd, GiB(500), GiB(200), 0.55},
    };
    StripingPolicy sata_disallowed;
    sata_disallowed.require_nvme = false;
    sata_disallowed.allow_sata_ssd = false;
    check(advise_weight_striping(sata_only, sata_disallowed).selected.empty(),
          "allow_sata_ssd == false excludes SATA SSD even when require_nvme == false");

    StripingPolicy sata_allowed;
    sata_allowed.require_nvme = true;
    sata_allowed.allow_sata_ssd = true;
    const auto with_fallback = advise_weight_striping(sata_only, sata_allowed);
    check(with_fallback.should_stripe && with_fallback.selected.size() == 2,
          "SATA SSD fallback stripes across distinct PhysicalDrive devices when enabled");
}

void test_pair_recovery_local_fallback_stays_200() {
    using namespace strix::deploy;
    PairRecoveryConfig cfg;
    cfg.fits_locally = true;
    cfg.expected_execution_identity = "strix-worker-v1|qwen|q4|fast";
    cfg.expected_model_id = "qwen3.8-flash";
    cfg.local_instance_id = "node-a-1";
    cfg.reconnect_timeout_ms = 1000;
    cfg.verify_timeout_ms = 500;
    PairRecoveryStateMachine sm(cfg);

    check(sm.state() == PairState::healthy && sm.can_serve_requests(), "starts Healthy");

    const auto t1 = sm.on_event({PairEvent::Kind::peer_lost, 1000, std::nullopt, "link down"});
    check(t1.to == PairState::local_fallback, "fits_locally transitions to LocalFallback");
    check(t1.http_status == 200 && t1.action == PairActionKind::serve_local_only,
          "LocalFallback keeps serving HTTP 200 locally without switching models");

    // Manual reset from LocalFallback must NOT skip straight to Healthy; goes through Reconnecting at HTTP 200.
    const auto mr = sm.on_event({PairEvent::Kind::manual_reset, 1500});
    check(mr.to == PairState::reconnecting && mr.http_status == 200 &&
              sm.can_serve_requests() && !sm.should_return_503(),
          "manual_reset from LocalFallback enters Reconnecting while still serving HTTP 200");

    // Reconnect timeout returns to LocalFallback at HTTP 200.
    const auto rto = sm.on_event({PairEvent::Kind::tick, 2600});
    check(rto.to == PairState::local_fallback && rto.http_status == 200,
          "Reconnecting timeout with fits_locally returns to LocalFallback (200)");

    // Returning peer enters VerifyingIdentity while still serving HTTP 200.
    const auto t2 = sm.on_event({PairEvent::Kind::reconnect_transport_up, 3000});
    check(t2.to == PairState::verifying_identity && t2.http_status == 200 &&
              sm.can_serve_requests() && !sm.should_return_503(),
          "VerifyingIdentity with fits_locally keeps serving HTTP 200");

    // Identity mismatch returns to LocalFallback (200), NOT 503 Failed!
    PairIdentity bad{"strix-worker-v1|qwen|q4|turbo", "qwen3.8-flash", "node-b-1", 2, 1};
    const auto mm = sm.on_event({PairEvent::Kind::identity_received, 3100, bad});
    check(mm.to == PairState::local_fallback && mm.http_status == 200,
          "identity mismatch with fits_locally returns to LocalFallback (200)");

    // Verify timeout returns to LocalFallback (200).
    (void)sm.on_event({PairEvent::Kind::reconnect_transport_up, 4000});
    const auto vto = sm.on_event({PairEvent::Kind::tick, 4600});
    check(vto.to == PairState::local_fallback && vto.http_status == 200,
          "VerifyingIdentity timeout with fits_locally returns to LocalFallback (200)");

    // Valid peer restores Healthy sharded state.
    (void)sm.on_event({PairEvent::Kind::reconnect_transport_up, 5000});
    PairIdentity good{"strix-worker-v1|qwen|q4|fast", "qwen3.8-flash", "node-b-1", 2, 1};
    const auto t3 = sm.on_event({PairEvent::Kind::identity_received, 5100, good});
    check(t3.to == PairState::healthy && t3.http_status == 200,
          "verified peer restores Healthy sharded state");
}

void test_pair_recovery_503_backoff_timeouts_and_caps() {
    using namespace strix::deploy;
    PairRecoveryConfig cfg;
    cfg.fits_locally = false;
    cfg.initial_backoff_ms = 200;
    cfg.max_backoff_ms = 500;
    cfg.backoff_multiplier = 2.0;
    cfg.max_retries = 3;
    cfg.reconnect_timeout_ms = 300;
    cfg.verify_timeout_ms = 250;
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

    // Retry 1 -> Reconnecting timeout on tick (deadline = 1200 + 300 = 1500)
    const auto r1 = sm.on_event({PairEvent::Kind::tick, 1200});
    check(r1.to == PairState::reconnecting && r1.attempt == 1, "retry 1 enters Reconnecting");
    const auto r1_wait = sm.on_event({PairEvent::Kind::tick, 1400});
    check(r1_wait.to == PairState::reconnecting, "Reconnecting before deadline stays Reconnecting");
    const auto r1_to = sm.on_event({PairEvent::Kind::tick, 1500});
    check(r1_to.to == PairState::returning_503 && r1_to.backoff_ms == 400 &&
              r1_to.next_retry_at_ms == 1900,
          "Reconnecting timeout backs off to Returning503 (400ms)");

    // Retry 2 -> transport up -> VerifyingIdentity timeout (deadline = 1950 + 250 = 2200)
    const auto r2 = sm.on_event({PairEvent::Kind::tick, 1900});
    check(r2.to == PairState::reconnecting && r2.attempt == 2, "retry 2 enters Reconnecting");
    (void)sm.on_event({PairEvent::Kind::reconnect_transport_up, 1950});
    const auto v2_to = sm.on_event({PairEvent::Kind::tick, 2200});
    check(v2_to.to == PairState::returning_503 && v2_to.backoff_ms == 500 &&
              v2_to.next_retry_at_ms == 2700,
          "VerifyingIdentity timeout backs off to Returning503 (capped 500ms)");

    // Retry 3 -> transport up -> peer_lost during VerifyingIdentity -> Failed (retries exhausted)
    const auto r3 = sm.on_event({PairEvent::Kind::tick, 2700});
    check(r3.to == PairState::reconnecting && r3.attempt == 3, "retry 3 enters Reconnecting");
    (void)sm.on_event({PairEvent::Kind::reconnect_transport_up, 2750});
    const auto v3_lost = sm.on_event({PairEvent::Kind::peer_lost, 2800});
    check(v3_lost.to == PairState::failed && v3_lost.http_status == 503 &&
              v3_lost.action == PairActionKind::escalate_failed,
          "peer_lost during VerifyingIdentity at max_retries escalates to Failed (503)");

    // Manual reset allows fresh retry cycle
    const auto reset = sm.on_event({PairEvent::Kind::manual_reset, 3000});
    check(reset.to == PairState::returning_503 && sm.retry_count() == 0,
          "manual_reset returns Failed state to retryable Returning503");
}

void test_pair_recovery_identity_mismatch_and_rank_checks() {
    using namespace strix::deploy;
    auto run_case = [](PairRecoveryConfig cfg, const PairIdentity& peer, const std::string& label) {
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

    PairRecoveryConfig base;
    base.fits_locally = false;
    base.expected_execution_identity = "strix-worker-v1|ds|q4|fast";
    base.expected_model_id = "deepseek-v4.1-flash";
    base.local_instance_id = "node-a-1";
    base.expected_world_size = 2;
    base.local_rank = 0;

    run_case(base, {"strix-worker-v1|ds|q4|turbo", "deepseek-v4.1-flash", "node-b-1", 2, 1},
             "execution_identity mismatch");
    run_case(base, {"strix-worker-v1|ds|q4|fast", "qwen3.8-flash", "node-b-1", 2, 1},
             "model_id mismatch");
    run_case(base, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-a-1", 2, 1},
             "duplicate local worker_instance_id");
    run_case(base, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "", 2, 1},
             "empty worker_instance_id");
    run_case(base, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 4, 1},
             "world_size mismatch");
    run_case(base, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 2, 0},
             "duplicate local rank");
    run_case(base, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 2, 2},
             "out-of-range peer rank");

    PairRecoveryConfig with_expected_rank = base;
    with_expected_rank.expected_peer_rank = 1;
    with_expected_rank.expected_world_size = 4;
    run_case(with_expected_rank, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 4, 2},
             "expected_peer_rank mismatch");

    PairRecoveryConfig missing_expected = base;
    missing_expected.expected_execution_identity.clear();
    run_case(missing_expected, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 2, 1},
             "empty expected_execution_identity refused");

    PairRecoveryConfig missing_model = base;
    missing_model.expected_model_id.clear();
    run_case(missing_model, {"strix-worker-v1|ds|q4|fast", "deepseek-v4.1-flash", "node-b-1", 2, 1},
             "empty expected_model_id refused");
}

} // namespace

int main() {
    test_normalize_physical_device_id();
    test_striping_same_drive_and_namespace_rejected();
    test_striping_distinct_drives_conservative_and_required_total();
    test_striping_low_free_space_and_sata_policy();
    test_pair_recovery_local_fallback_stays_200();
    test_pair_recovery_503_backoff_timeouts_and_caps();
    test_pair_recovery_identity_mismatch_and_rank_checks();

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ux_foundations_tests: all checks passed\n";
    return 0;
}
