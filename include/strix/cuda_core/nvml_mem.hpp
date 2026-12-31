#pragma once
// Best-effort runtime NVML physical VRAM query (by PCI bus ID), zero link or SDK dependency.
// Needed on Windows WDDM where cudaMemGetInfo clamps its soft budget near ~80% of physical GDDR.

#include <cstdint>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strix::cuda_core {

struct NvmlMemInfo {
    std::uint64_t total = 0;
    std::uint64_t free = 0;
    std::uint64_t used = 0;
};

class RuntimeNvml {
public:
    explicit RuntimeNvml(const std::string& pci_bus_id) noexcept {
        if (pci_bus_id.empty()) return;
#if defined(_WIN32)
        lib_ = ::LoadLibraryA("nvml.dll");
        if (!lib_) return;
        auto sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(::GetProcAddress(lib_, name)); };
#else
        lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) return;
        auto sym = [&](const char* name) -> void* { return ::dlsym(lib_, name); };
#endif
        using InitFn = int (*)();
        using ShutdownFn = int (*)();
        using HandleByPciFn = int (*)(const char*, void**);
        using MemInfoFn = int (*)(void*, NvmlMemInfo*);

        const auto init_fn = reinterpret_cast<InitFn>(sym("nvmlInit_v2"));
        shutdown_fn_ = reinterpret_cast<ShutdownFn>(sym("nvmlShutdown"));
        const auto by_pci_fn = reinterpret_cast<HandleByPciFn>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
        mem_info_fn_ = reinterpret_cast<MemInfoFn>(sym("nvmlDeviceGetMemoryInfo"));
        if (!init_fn || !shutdown_fn_ || !by_pci_fn || !mem_info_fn_) {
            close_lib();
            return;
        }
        if (init_fn() != 0) {
            close_lib();
            return;
        }
        inited_ = true;
        if (by_pci_fn(pci_bus_id.c_str(), &device_) != 0 || device_ == nullptr) {
            cleanup();
        }
    }

    ~RuntimeNvml() { cleanup(); }
    RuntimeNvml(const RuntimeNvml&) = delete;
    RuntimeNvml& operator=(const RuntimeNvml&) = delete;

    [[nodiscard]] bool available() const noexcept { return inited_ && device_ != nullptr && mem_info_fn_ != nullptr; }

    [[nodiscard]] bool query(NvmlMemInfo& out) const noexcept {
        if (!available()) return false;
        return mem_info_fn_(device_, &out) == 0;
    }

private:
    void close_lib() noexcept {
        if (!lib_) return;
#if defined(_WIN32)
        ::FreeLibrary(lib_);
#else
        ::dlclose(lib_);
#endif
        lib_ = nullptr;
    }

    void cleanup() noexcept {
        if (inited_ && shutdown_fn_) (void)shutdown_fn_();
        inited_ = false;
        device_ = nullptr;
        shutdown_fn_ = nullptr;
        mem_info_fn_ = nullptr;
        close_lib();
    }

#if defined(_WIN32)
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    bool inited_ = false;
    void* device_ = nullptr;
    int (*shutdown_fn_)() = nullptr;
    int (*mem_info_fn_)(void*, NvmlMemInfo*) = nullptr;
};

} // namespace strix::cuda_core
