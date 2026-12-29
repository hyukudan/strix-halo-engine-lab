#include "strix/xport/irq_cpu_avoid.hpp"

#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;
using strix::xport::WorkerPlacement;

static void check(WorkerPlacement actual, WorkerPlacement expected, const char* scenario) {
    if (actual.progress != expected.progress || actual.crc != expected.crc ||
        actual.receive_crc != expected.receive_crc)
        throw std::runtime_error(scenario);
}

static void write_file(const fs::path& path, const char* contents) {
    fs::create_directories(path.parent_path());
    if (!(std::ofstream(path) << contents << std::endl)) throw std::runtime_error("fixture write");
}

int main() {
    namespace irq = strix::xport::irq_detail;
    char pattern[] = "irq-test-XXXXXX";
    if (!mkdtemp(pattern)) return 1;
    const fs::path root(pattern);
    const irq::Cpus allowed{0, 1, 2, 3, 4, 5, 6, 7};
    check(irq::select(root, allowed), {}, "missing sysfs");
    const auto msi = root / "sys/bus/pci/drivers/thunderbolt/0000:01:00.0/msi_irqs";
    write_file(msi / "41", "msi");
    write_file(root / "proc/irq/41/effective_affinity_list", "0");
    check(irq::select(root, allowed), {}, "missing topology");
    const auto cpu = root / "sys/devices/system/cpu";
    write_file(cpu / "cpu0/topology/thread_siblings_list", "0,1");
    check(irq::select(root, allowed), {2, 3, 4}, "single IRQ and SMT");
    check(irq::select(root, {4, 6}), {4, 6, -1}, "restricted mask");
    check(irq::select(root, allowed, 0, 1), {0, 1, 2}, "explicit overrides");
    check(irq::select(root, allowed, {}, 2), {3, 2, 4}, "reserve explicit CRC");
    check(irq::select(root, allowed, -1), {-1, 2, 3}, "explicit unpinned");
    write_file(msi / "42", "msix");
    check(irq::select(root, allowed), {}, "partial IRQ data");
    write_file(root / "proc/irq/42/effective_affinity_list", "2-3,5");
    write_file(cpu / "cpu2/topology/thread_siblings_list", "2-3");
    write_file(cpu / "cpu3/topology/thread_siblings_list", "2-3");
    write_file(cpu / "cpu5/topology/thread_siblings_list", "4,5");
    check(irq::select(root, allowed), {6, 7, -1}, "multiple IRQs and ranges");
    check(irq::select(root, {0, 1, 2, 3, 4, 5}), {}, "all excluded");
    write_file(root / "proc/irq/42/effective_affinity_list", "3-1");
    check(irq::select(root, allowed), {}, "invalid range");
    fs::remove_all(root);
}
