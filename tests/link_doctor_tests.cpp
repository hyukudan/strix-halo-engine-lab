#include "strix/cli/adapter_caps.hpp"
#include "strix/cli/link_doctor.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace strix::cli;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void test_healthy_link() {
    LinkSnapshot snap;
    snap.usb4_links.push_back({"0-1", "node-b", 20.0, 20.0, 2, 2});
    snap.stream_device_count = 2;
    snap.gpu_direct_total = 2;
    snap.gpu_direct_exposed = 2;
    snap.gpu_direct_enabled = 2;
    snap.prev_netdevs.push_back({"thunderbolt0", true, 10000, 0, 0, 0, 10000, 0});
    snap.netdevs.push_back({"thunderbolt0", true, 20000, 5, 0, 0, 20000, 0}); // 0.05% <= 0.1%
    snap.clx_policy = "0";
    snap.gpu_poll = GpuPollState::on;
    snap.rdma_links.push_back({"mlx5_0", "1", true, 100.0, 4, 16});

    const auto report = evaluate_links(snap);
    require(report.overall == LinkHealth::ok, "expected healthy overall status");
    require(report.advisories.empty(), "healthy link should emit no advisories");
    require(report.summary_line.find("usb4 1 link(s) OK") != std::string::npos, "missing usb4 OK summary");
    require(report.summary_line.find("RX errors OK") != std::string::npos, "missing RX OK summary");

    const auto json = format_link_report_json(report);
    require(json.find("\"overall\":\"ok\"") != std::string::npos, "JSON overall should be ok");
    require(json.find("\"advisories\":[]") != std::string::npos, "JSON advisories should be empty");
    require(!suggests_disabling_iommu(format_link_report_text(report)), "text must never suggest disabling IOMMU");
}

void test_rx_error_degradation() {
    LinkSnapshot snap;
    snap.usb4_links.push_back({"0-1", "node-b", 10.0, 10.0, 2, 2}); // Gen2 degraded
    // Historical baseline had a huge error count, then delta is healthy -> should be OK.
    snap.prev_netdevs.push_back({"thunderbolt0", true, 100000, 5000, 0, 0, 100000, 0});
    snap.netdevs.push_back({"thunderbolt0", true, 110000, 5002, 0, 0, 110000, 0}); // 2/10000 = 0.02%
    // Active error burst in delta -> should WARN.
    snap.prev_netdevs.push_back({"thunderbolt1", true, 10000, 0, 0, 0, 10000, 0});
    snap.netdevs.push_back({"thunderbolt1", true, 20000, 50, 3, 1, 20000, 0}); // 50/10000 = 0.5% > 0.1%

    const auto report = evaluate_links(snap);
    require(report.overall == LinkHealth::warn, "expected warn overall status for degraded link and RX errors");

    bool saw_tb0_ok = false;
    bool saw_tb1_warn = false;
    for (const auto& check : report.checks) {
        if (check.name == "netdev-thunderbolt0") saw_tb0_ok = (check.status == LinkHealth::ok);
        if (check.name == "netdev-thunderbolt1") {
            saw_tb1_warn = (check.status == LinkHealth::warn) &&
                check.detail.find("50 new rx_errors in 10000 frames") != std::string::npos;
        }
    }
    require(saw_tb0_ok, "thunderbolt0 delta should be OK");
    require(saw_tb1_warn, "thunderbolt1 delta should WARN");
    require(report.summary_line.find("RX errors WARN") != std::string::npos, "summary must flag RX errors WARN");
    require(!report.advisories.empty(), "expected advisory ethtool command");
    require(report.advisories[0] == "sudo ethtool -S thunderbolt1", "unexpected advisory command");
}

void test_gpu_poll_and_clx_advisory() {
    LinkSnapshot snap;
    snap.usb4_links.push_back({"0-1", "node-b", 20.0, 20.0, 2, 2});
    snap.clx_policy = "Y";
    snap.gpu_poll = GpuPollState::off;

    const auto report = evaluate_links(snap);
    require(report.overall == LinkHealth::warn, "gpu_poll off / clx on should yield advisory warn");
    require(report.summary_line.find("gpu_poll off (advisory)") != std::string::npos,
            "summary should mention gpu_poll off (advisory)");
    require(report.summary_line.find("clx enabled (advisory)") != std::string::npos,
            "summary should mention clx enabled (advisory)");
    require(report.advisories.size() == 2, "expected two advisory commands (clx + gpu_poll)");

    const auto text = format_link_report_text(report);
    const auto json = format_link_report_json(report);
    require(text.find("never applied automatically") != std::string::npos, "text must state advisory-only");
    require(json.find("gpu_poll") != std::string::npos, "JSON must include gpu_poll advisory");
}

void test_iommu_never_suggested_guard() {
    require(suggests_disabling_iommu("add amd_iommu=off to GRUB"), "must catch amd_iommu=off");
    require(suggests_disabling_iommu("set intel_iommu=off"), "must catch intel_iommu=off");
    require(suggests_disabling_iommu("kernel arg iommu=pt"), "must catch iommu=pt");
    require(suggests_disabling_iommu("kernel arg iommu=off"), "must catch iommu=off");
    require(suggests_disabling_iommu("set iommu.passthrough=1"), "must catch iommu.passthrough=1");
    require(suggests_disabling_iommu("Disable the IOMMU in BIOS"), "must catch disable the iommu");
    require(!suggests_disabling_iommu("sudo ethtool -S thunderbolt0"), "must allow benign ethtool command");

    // Verify no emitted check or advisory ever suggests disabling IOMMU across all states.
    LinkSnapshot snap;
    snap.usb4_links.push_back({"0-1", "peer", 10.0, 20.0, 1, 2});
    snap.netdevs.push_back({"thunderbolt0", true, 1000, 100, 5, 2, 1000, 0});
    snap.clx_policy = "1";
    snap.gpu_poll = GpuPollState::off;
    const auto report = evaluate_links(snap);
    require(!suggests_disabling_iommu(format_link_report_text(report)), "report text must never suggest disabling IOMMU");
    require(!suggests_disabling_iommu(format_link_report_json(report)), "report JSON must never suggest disabling IOMMU");
    for (const auto& cmd : report.advisories) {
        require(!suggests_disabling_iommu(cmd), "advisory command must never suggest disabling IOMMU");
    }
}

void test_adapter_capability_refusal() {
    // Host-only strix-serve binary exists on disk, but has no GPU backend or family adapter compiled in.
    CompiledBackendFlags host_only;
    const auto no_backend = probe_adapter_capability("strix-serve", "minimax", "hip", true, host_only);
    require(!no_backend.ok, "must refuse when backend is not compiled in even if binary exists");
    require(format_adapter_refusal(no_backend).find("not compiled") != std::string::npos,
            "refusal should explain missing backend compilation");

    // Backend exists, binary exists, but strix-serve lacks the requested family adapter.
    CompiledBackendFlags hip_without_minimax;
    hip_without_minimax.hip = true;
    hip_without_minimax.serve_adapters = {"gemma4"};
    const auto no_adapter = probe_adapter_capability("strix-serve", "minimax", "hip", true, hip_without_minimax);
    require(!no_adapter.ok, "must refuse strix-serve when family adapter is missing");
    require(no_adapter.reason.find("minimax") != std::string::npos, "refusal must name missing family");

    // Manifest parser checks tierstream/trellis requirements honestly.
    const auto parsed = parse_adapter_manifest(
        "# build capability manifest\n"
        "hip=1\n"
        "tierstream=0\n"
        "trellis=0\n"
        "serve_adapters=minimax,gemma4\n");
    require(parsed.has_value(), "expected manifest to parse");
    const auto ok_gemma = probe_adapter_capability("strix-serve", "gemma4", "hip", true, *parsed, false, false, "manifest");
    require(ok_gemma.ok, "gemma4 on hip with compiled adapter should pass");
    const auto no_trellis = probe_adapter_capability("strix-deepseek41-rank", "deepseek41", "hip", true, *parsed,
                                                     true, true, "manifest");
    require(!no_trellis.ok, "deepseek41 requiring tierstream must refuse when tierstream=0");
    require(no_trellis.reason.find("TierStream") != std::string::npos, "refusal must mention TierStream");

    const auto missing_bin = probe_adapter_capability("strix-deepseek41-rank", "deepseek41", "hip", false, *parsed);
    require(!missing_bin.ok, "missing binary must be refused");
}

} // namespace

int main() {
    try {
        test_healthy_link();
        test_rx_error_degradation();
        test_gpu_poll_and_clx_advisory();
        test_iommu_never_suggested_guard();
        test_adapter_capability_refusal();
        std::cout << "link_doctor_tests: all 5 test groups PASSED\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "link_doctor_tests FAILED: " << error.what() << '\n';
        return 1;
    }
}
