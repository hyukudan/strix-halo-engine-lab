#pragma once

#include "strix/device/budget.hpp"
#include "strix/device/declaration.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The start gate: one function every GPU binary calls before its first allocation.
//
// A device does work only if it is declared, not excluded and has a role. Undeclared = excluded. Deny wins: an
// `excluded` entry or a matching policy beats any role, and an ambiguous identity excludes. The enumeration index is
// never an identity: a card is matched by UUID and/or PCI address, so a reorder cannot move work to another card.
namespace strix::device {

// One device as the vendor runtime reports it. Enumeration reads properties only; it creates no context.
struct Visible {
    int ordinal = -1; // runtime index, valid for this process only
    Vendor vendor = Vendor::amd;
    std::string name;
    std::string uuid; // normalised, may be empty
    std::string pci;  // normalised, may be empty
    std::string arch; // "sm_120", "gfx1151"
    std::uint64_t memory_bytes = 0;
    bool integrated = false;
    unsigned compute_units = 0; // physical CU count; 0 = not reported
    unsigned wave_size = 0;     // native lane count; 0 = not reported
};

// Identity text from what the vendor runtimes report (16 raw UUID bytes; PCI domain/bus/device, function 0).
[[nodiscard]] std::string uuid_from_bytes(const unsigned char* bytes16);
[[nodiscard]] std::string pci_from_parts(unsigned domain, unsigned bus, unsigned device, unsigned function = 0);

class Enumerator {
public:
    virtual ~Enumerator() = default;
    [[nodiscard]] virtual Vendor vendor() const noexcept = 0;
    [[nodiscard]] virtual std::vector<Visible> enumerate() = 0;
};

// NVIDIA cards as `nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.total,name --format=csv,noheader,nounits`
// prints them. This listing does not start the CUDA runtime, so the process can still be restricted to one card
// afterwards. `ordinal` is the nvidia-smi index. parse throws std::invalid_argument; query returns nullopt when the
// tool is missing, fails or prints something unexpected.
[[nodiscard]] std::vector<Visible> parse_nvidia_smi(std::string_view csv);
[[nodiscard]] std::vector<Visible> parse_nvidia_smi_with_arch(std::string_view csv);
[[nodiscard]] std::optional<std::vector<Visible>> query_nvidia_smi();
[[nodiscard]] std::optional<std::vector<Visible>> query_nvidia_smi_with_arch();
// Sets a variable in this process's environment (used to restrict the vendor runtime before it starts). Throws Refusal.
void set_process_environment(const char* name, const std::string& value);

class FakeEnumerator final : public Enumerator {
public:
    FakeEnumerator(Vendor vendor, std::vector<Visible> devices) : vendor_(vendor), devices_(std::move(devices)) {}
    [[nodiscard]] Vendor vendor() const noexcept override { return vendor_; }
    [[nodiscard]] std::vector<Visible> enumerate() override { return devices_; }

private:
    Vendor vendor_;
    std::vector<Visible> devices_;
};

struct Request {
    Vendor vendor = Vendor::amd;
    std::string select; // declared device id; empty = the single eligible device
    int ordinal = -1;   // an operator-given runtime index: it must name an eligible device, it is never an identity
    std::string role;   // optional: the device must carry this role
    std::string profile; // optional: --device-profile / STRIX_DEVICE_PROFILE, selects a profile independently of memory_gib
};

struct Bound {
    Descriptor device;
    Visible visible;
    std::string source; // declaration path, or "implicit" for the undeclared single integrated device
    // The declared NPU and CPU units (not excluded), for the lanes that give them work. Empty without a declaration:
    // a unit that is not a GPU is never implicit.
    std::vector<Descriptor> units;
    // The memory every route plans for on this binding (budget.hpp), resolved once from the entry's profile /
    // memory_gib and the cpu unit's memory_gib. Routes apply their own flags through resolve_budget's overrides.
    MemoryBudget budget;
    // The declaration's measured R1 rows tile plans (empty without a declaration). start_gate only resolves them; the
    // backend binder publishes them for the runtime device it bound, after it owns it (publish_bound_plans).
    std::vector<r1_rows_tiles::DeviceTable> r1_rows_tiles;
};

// Qualification requires a bound, observed target and its actual wave layout. A planning profile,
// generic family match or memory emulation cannot certify a native operation.
[[nodiscard]] bool qualified_hip_uma(const Bound* bound, std::string_view observed_arch, int ordinal) noexcept;

// Thrown for every refusal; what() is the one line to show the operator.
struct Refusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Why one enumerated device may or may not do work. `declared` is null for an undeclared device.
struct Verdict {
    const Descriptor* declared = nullptr;
    bool eligible = false;
    std::string reason; // empty when eligible
};
[[nodiscard]] Verdict classify(const Declaration& declaration, const Visible& visible);

// Pure decision. `declaration` is null when no file was found: every device is then undeclared, except that a lone
// integrated AMD device keeps working. With an explicit generic-hip profile a lone supported HIP device can
// also bind without a declaration. The opt-in does not replace a declaration's identity or denial policies.
[[nodiscard]] Bound resolve(const Declaration* declaration, const std::vector<Visible>& visible, const Request& request);

// Where the declaration and the selection come from, outside the command line.
struct Environment {
    std::string devices_path; // STRIX_DEVICES, else the per-user default file when it exists, else empty
    std::string select;       // STRIX_DEVICE
    std::string profile;      // STRIX_DEVICE_PROFILE
};
[[nodiscard]] Environment read_environment();
[[nodiscard]] std::string default_devices_path(); // may not exist; empty when no home directory is known

// Loads the declaration (explicit path > STRIX_DEVICES > per-user default), enumerates and resolves.
// `request.select` empty falls back to STRIX_DEVICE. Throws Refusal.
[[nodiscard]] Bound start_gate(Enumerator& enumerator, Request request, const std::string& devices_path = {});
// Replace a preliminary management listing with the confirmed runtime identity and capacity before publication.
// Throws Refusal without changing the existing binding if the runtime mapping or budget is invalid.
void confirm_runtime_device(Bound& bound, const Visible& runtime);

// The binding's budget and measured plan data, published for the runtime device the backend binder now owns (HIP / CUDA gate,
// after the device is set): that device's launches read these tables and no other start's.
void publish_bound_plans(const Bound& bound, r1_rows_tiles::Runtime runtime, int runtime_ordinal);

// "device: id=main vendor=nvidia uuid=GPU-... pci=0000:01:00.0 name="..." arch=sm_120 ordinal=0 attach=pcie gen4 x16
//  roles=replica,prefill declared=/path/devices.toml"
// With declared NPU or CPU units the line continues: ` units=npu:npu[aux],cpu:host[host,aux cores=2-15 byte_cap=10GB/s]`
// (a role the unit may not take yet is printed as `aux(refused)`); the JSON form gains a "units" array.
[[nodiscard]] std::string receipt_line(const Bound& bound);
// "npu:npu[aux],cpu:host[host,aux cores=2-15 byte_cap=10GB/s]"; "-" when there is none.
[[nodiscard]] std::string units_text(const std::vector<Descriptor>& units);
// {"id":"main","vendor":"nvidia","uuid":"GPU-...","pci":"...","name":"...","attach":"pcie gen4 x16",...}
[[nodiscard]] std::string receipt_json(const Bound& bound);

// Removes `--devices FILE` and `--device-id ID` from an argument vector (in place) and returns them, so every binary
// accepts the two flags without touching its own parser. Throws std::invalid_argument for a flag without a value.
// Does not interpret engine options: a kept token may be another option's value.
struct CommandLine {
    std::string devices_path;
    std::string select;
    std::string profile; // --device-profile NAME
};
[[nodiscard]] CommandLine take_command_line(int& argc, char** argv);
// The budget a route plans for: the binding's resolved budget with the route's own flags applied over it.
[[nodiscard]] MemoryBudget route_budget(const Bound& bound, const BudgetOverrides& overrides);

// True when the command line asks for help (`--help` or `-h`). A main that prints its usage and exits before its
// gate call answers on a machine without a visible GPU (package smoke tests, containers). The gate itself never
// skips the bind: a main that goes on past it would bind lazily later.
[[nodiscard]] inline bool wants_help(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--help" || a == "-h") return true;
    }
    return false;
}

} // namespace strix::device
