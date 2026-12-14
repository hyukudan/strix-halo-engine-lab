#pragma once

// Synthetic observations and link rates for shared host planners only.
namespace halo_fixture {
inline constexpr char pair[] = R"(schema = "strix-topology-v1"
[nodes.strix]
rank = 0
profile = "strix-halo-128"
[nodes.gorgon]
rank = 1
profile = "gorgon-halo-192"
memory_gib = 160
bandwidth_gbytes_ps = 486
[links.first]
between = ["strix", "gorgon"]
class = "usb4"
port = "a"
gbps_measured = 16
rtt_us_measured = 20
[links.second]
between = ["gorgon", "strix"]
class = "usb4"
port = "b"
gbps_measured = 24
rtt_us_measured = 60
)";
} // namespace halo_fixture
