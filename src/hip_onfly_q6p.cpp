#include "strix/hip_check.hpp"
#include "strix/hip_onfly_q6p.hpp"
#include "strix/q6p_registry.hpp"
#include "core/q6p_onfly.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strix {

HipOnflyQ6p::~HipOnflyQ6p() {
    for (const auto& c : copies) {
        q6p::unregister_tensor(c.original, static_cast<const unsigned char*>(c.device));
        (void)hipFree(c.device);
    }
}

UmaOwnerInventory HipOnflyQ6p::owner_inventory(std::shared_ptr<const HipOnflyQ6p> owner) const {
    if (owner.get() != this) throw std::invalid_argument("onfly Q6P32 inventory requires its actual owner");
    std::vector<UmaOwnerView> views;
    for (const auto& c : copies) {
        UmaOwnerView view;
        view.view_identity = next_uma_owner_view_identity();
        view.backing = {0x51364f4e464c5936ULL, c.lease, 1U};
        view.category = "onfly_q6p32";
        view.allocation_bytes = view.view_bytes = c.bytes;
        view.allocation_pin = owner;
        view.address_space = UmaAddressSpace::device;
        view.address = reinterpret_cast<std::uintptr_t>(c.device);
        views.push_back(std::move(view));
    }
    return build_uma_owner_inventory(views);
}

std::string HipOnflyQ6p::receipt_json() const {
    const auto method = core::onfly::q6_method(rule == OnflyQ6pRule::mse_v2 ? core::onfly::Q6Weight::uniform
                                                                           : core::onfly::Q6Weight::magnitude2);
    return "  \"onfly_q6p32\":{\"method\":\"" + std::string(method) + "\",\"tensors\":" +
        std::to_string(copies.size()) + ",\"source_q8_bytes\":" + std::to_string(source_bytes) + ",\"copy_bytes\":" +
        std::to_string(copy_bytes) + ",\"blocks\":" + std::to_string(blocks) + ",\"verbatim_blocks\":" +
        std::to_string(verbatim_blocks) + ",\"skipped\":" + std::to_string(skipped) + ",\"convert_seconds\":" +
        std::to_string(convert_seconds) + ",\"scope\":\"" +
        (rule == OnflyQ6pRule::mse_v2 ? "decode rows<=8 dense, head q8_0" : "decode rows<=8 dense + head") +
        "; prefill q8_0\"},\n";
}

std::shared_ptr<const HipOnflyQ6p> load_hip_onfly_q6p(const MappedModelFile& mapped, const ModelManifest& manifest,
    const ModelRuntimeBinding& binding, OnflyQ6pSelect select, OnflyQ6pRule rule) {
    auto owner = std::make_shared<HipOnflyQ6p>();
    owner->rule = rule;
    const auto weight = rule == OnflyQ6pRule::mse_v2 ? core::onfly::Q6Weight::uniform : core::onfly::Q6Weight::magnitude2;
    if (!select) return owner;
    if (!q6p::kernels_enabled()) throw std::invalid_argument("onfly Q6P32 copies requested with STRIX_Q6P=0");
    if (binding.tensors.size() != manifest.tensors.size() || binding.manifest_layout_identity != manifest.layout_identity)
        throw std::invalid_argument("onfly Q6P32 binding differs from manifest");
    mapped.validate_unchanged();
    const auto begin = std::chrono::steady_clock::now();
    const unsigned threads = std::max(1U, std::min(32U, std::thread::hardware_concurrency()));  // host conversion: ~10 MB/s per thread
    std::vector<std::uint8_t> rows_q6;
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& t = manifest.tensors[i];
        if (!select(t) || !onfly_q6p_shape(t)) continue;
        if (t.absolute_offset > mapped.bytes() || t.byte_size > mapped.bytes() - t.absolute_offset)
            throw std::invalid_argument("onfly Q6P32 source exceeds mapping");
        const auto* runtime = find_runtime_tensor_binding(binding, static_cast<std::uint32_t>(i));
        if (!runtime || !runtime->address || runtime->bytes < t.byte_size)
            throw std::invalid_argument("onfly Q6P32 source binding is incomplete");
        const auto* original = reinterpret_cast<const void*>(runtime->address);
        if (q6p::find(original)) { ++owner->skipped; continue; }  // a pack or another owner already serves it
        const std::uint64_t cols = t.dimensions[0], rows = t.dimensions[1];
        const auto matrix = q8_decode::Matrix::from_shape(static_cast<std::uint32_t>(cols),
                                                          static_cast<std::uint32_t>(rows));
        const auto bytes = q6p::q6p32_bytes(rows, cols);
        const auto* source = reinterpret_cast<const std::uint8_t*>(mapped.base_address() + t.absolute_offset);
        const std::span<const std::uint8_t> input(source, matrix.bytes());
        rows_q6.resize(bytes);
        std::atomic<std::uint64_t> verbatim{0};
        std::atomic<bool> ok{true};
        std::vector<std::jthread> workers;
        const std::uint64_t per = (rows + threads - 1U) / threads;
        for (unsigned w = 0; w < threads; ++w) {
            const std::uint64_t first = std::min<std::uint64_t>(rows, per * w), last = std::min<std::uint64_t>(rows, first + per);
            if (first >= last) break;
            workers.emplace_back([&, first, last] {
                std::uint64_t copied = 0;
                if (!core::onfly::pack_q6p32_rows(matrix, t.source_q8_layout, input, rows_q6, first, last, weight, copied))
                    ok = false;
                verbatim += copied;
            });
        }
        for (auto& w : workers) w.join();
        if (!ok) throw std::logic_error("onfly Q6P32 requantisation left a code outside [-32, 31]: " + t.name);
        void* device = nullptr;
        hip_check(hipMalloc(&device, bytes), "onfly Q6P32 allocation");
        owner->copies.push_back({original, device, bytes, next_uma_owner_view_identity()});
        hip_check(hipMemcpy(device, rows_q6.data(), bytes, hipMemcpyHostToDevice), "onfly Q6P32 upload");
        // Lossy unless every block was already 6-bit (then the copy equals the original and stays visible to the golden).
        q6p::register_tensor(original, {static_cast<const unsigned char*>(device), static_cast<std::uint32_t>(rows),
            static_cast<std::uint32_t>(cols), q6p::Kind::q6p32, verbatim.load() != rows * (cols / 32U)});
        owner->source_bytes += t.byte_size;
        owner->copy_bytes += bytes;
        owner->blocks += rows * (cols / 32U);
        owner->verbatim_blocks += verbatim.load();
    }
    mapped.validate_unchanged();
    owner->convert_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return owner;
}

}  // namespace strix
