#include "backend.hpp"
#include "runtime.hpp"
#include "strix_metal_rms_shader.hpp"
#include "strix_metal_dense_shader.hpp"
#if defined(STRIX_HAVE_METALLIB)
#include "strix_metal_library.hpp"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

namespace strix::metal {
namespace {

using core::gpu_port::refuse;
using detail::Kernel;

std::string utf8(NSString* value) {
    const char* text = value.UTF8String;
    return text ? text : "";
}

[[noreturn]] void fail(std::string_view action, NSError* error) {
    const auto description = utf8(error.localizedDescription);
    throw std::runtime_error("Metal: " + std::string(action) +
                             (description.empty() ? "" : " (" + description + ")"));
}

DeviceInfo observe(id<MTLDevice> device) {
    DeviceInfo info;
    info.name = utf8(device.name);
    info.registry_id = device.registryID;
    info.max_threads = device.maxThreadsPerThreadgroup.width;
    info.max_buffer_bytes = device.maxBufferLength;
    info.recommended_working_set = device.recommendedMaxWorkingSetSize;
    info.allocated_bytes = device.currentAllocatedSize;
    if (@available(macOS 10.15, *)) info.unified_memory = device.hasUnifiedMemory;
    if (@available(macOS 11.0, *)) {
        if ([device supportsFamily:MTLGPUFamilyApple7]) info.apple_family = 7;
    }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 120000
    if (@available(macOS 12.0, *)) {
        if ([device supportsFamily:MTLGPUFamilyApple8]) info.apple_family = 8;
    }
#endif
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
        if ([device supportsFamily:MTLGPUFamilyApple9]) info.apple_family = 9;
    }
#endif
    return info;
}

id<MTLLibrary> load_library(id<MTLDevice> device, bool precompiled) {
    NSError* error = nil;
    if (precompiled) {
#if defined(STRIX_HAVE_METALLIB)
        dispatch_data_t data = dispatch_data_create(library_bytes, sizeof(library_bytes), nullptr,
                                                    DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (!data) fail("create library data", nil);
        id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
        if (!library) fail("load bundled metallib", error);
        return library;
#else
        refuse("Metal", "precompiled library unavailable in this build");
#endif
    }

    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    if (@available(macOS 11.0, *)) options.languageVersion = MTLLanguageVersion2_3;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSString* source = [NSString stringWithFormat:@"%s\n%s", rms_norm_msl, dense_msl];
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    if (!library) fail("compile operator library", error);
    return library;
}

// Inspect the compiled binding in addition to the portable source contract.
// The older reflection surface is also available on macOS 11 and 12.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
void check_rms_abi(MTLComputePipelineReflection* reflection) {
    unsigned seen = 0;
    for (MTLArgument* arg in reflection.arguments) {
        if (arg.type != MTLArgumentTypeBuffer) continue;
        const NSUInteger slot = arg.index;
        if (slot > 3 || (seen & (1U << slot))) fail("unexpected RMSNorm binding", nil);
        seen |= 1U << slot;
        const bool read_only = arg.access == MTLArgumentAccessReadOnly;
        if (read_only != (slot != 2)) fail("RMSNorm buffer access mismatch", nil);
        if (slot != 3) {
            const auto type = arg.bufferDataType == MTLDataTypePointer ?
                arg.bufferPointerType.elementType : arg.bufferDataType;
            if (type != MTLDataTypeFloat) fail("RMSNorm buffer type mismatch", nil);
            continue;
        }
        if (arg.bufferDataType != MTLDataTypeStruct || arg.bufferDataSize != sizeof(detail::RmsNormParameters))
            fail("RMSNorm parameter size mismatch", nil);
        MTLStructType* layout = arg.bufferStructType;
        NSString* const names[] = {@"width", @"rows", @"use_scale", @"epsilon"};
        for (NSUInteger i = 0; i < std::size(names); ++i) {
            MTLStructMember* member = [layout memberByName:names[i]];
            if (!member || member.offset != i * 4 || member.dataType != (i == 3 ? MTLDataTypeFloat : MTLDataTypeUInt))
                fail("RMSNorm parameter layout mismatch", nil);
        }
    }
    if (seen != 15U) fail("missing RMSNorm binding", nil);
}
#pragma clang diagnostic pop

class MetalDriver final : public detail::Driver {
    struct Shared final : detail::Storage {
        id<MTLBuffer> handle = nil;
    };
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLLibrary> library_;
    id<MTLComputePipelineState> pipelines_[static_cast<std::size_t>(Kernel::count)]{};
    detail::Limits limits_[static_cast<std::size_t>(Kernel::count)]{};

    id<MTLComputePipelineState> pipeline(Kernel kernel) {
        const auto i = static_cast<std::size_t>(kernel);
        if (pipelines_[i]) return pipelines_[i];
        NSString* const names[] = {@"rms_norm", @"rms_norm_columns", @"rms_norm_wave32",
                                   @"gather_row", @"dense_linear", @"rope_pairs"};
        static_assert(std::size(names) == static_cast<std::size_t>(Kernel::count));
        id<MTLFunction> function = [library_ newFunctionWithName:names[i]];
        if (!function) fail("find function " + utf8(names[i]), nil);
        NSError* error = nil;
        MTLComputePipelineReflection* reflection = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        const auto flags = MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo;
#pragma clang diagnostic pop
        id<MTLComputePipelineState> state = [device_ newComputePipelineStateWithFunction:function
            options:flags reflection:&reflection error:&error];
        if (!state) fail("create pipeline " + utf8(names[i]), error);
        if (kernel == Kernel::rms || kernel == Kernel::columns || kernel == Kernel::wave32)
            check_rms_abi(reflection);
        if (state.staticThreadgroupMemoryLength > device_.maxThreadgroupMemoryLength)
            refuse("Metal", "threadgroup memory limit exceeded");
        pipelines_[i] = state;
        return state;
    }

public:
    MetalDriver(id<MTLDevice> device, DeviceInfo selected, const Options& options)
        : device_(device), queue_([device newCommandQueue]) {
        if (!queue_) refuse("Metal", "compute command queue unavailable");
        info = std::move(selected);
        library_ = load_library(device, options.use_metallib);
#if defined(STRIX_HAVE_METALLIB)
        if (options.use_metallib)
            info.program = std::string("metallib-v1:") + library_sha256;
        else
#endif
            info.program = std::string("msl-v1:") + rms_norm_msl_sha256 + ":" + dense_msl_sha256;
    }

    detail::Limits limits(Kernel kernel) override {
        auto& cached = limits_[static_cast<std::size_t>(kernel)];
        if (cached.max_threads) return cached;
        @autoreleasepool {
            id<MTLComputePipelineState> state = pipeline(kernel);
            cached = {state.threadExecutionWidth, std::min(info.max_threads, state.maxTotalThreadsPerThreadgroup)};
            return cached;
        }
    }

    std::size_t allocated_bytes() const override {
        return device_.currentAllocatedSize;
    }

    std::shared_ptr<detail::Storage> allocate(std::size_t bytes) override {
        @autoreleasepool {
            auto storage = std::make_shared<Shared>();
            storage->handle = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!storage->handle) fail("allocate shared buffer", nil);
            storage->data = static_cast<std::byte*>(storage->handle.contents);
            storage->bytes = storage->handle.length;
            storage->identity = (__bridge const void*)storage->handle;
            return storage;
        }
    }

    void submit(std::span<const detail::Dispatch> ops) override {
        @autoreleasepool {
            id<MTLCommandBuffer> command = [queue_ commandBuffer];
            if (!command) fail("create command buffer", nil);
            // Default serial encoder, tracked shared resources. Completion is
            // the publication boundary for the whole ordered sequence.
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) fail("create compute encoder", command.error);
            for (const auto& op : ops) {
                [encoder setComputePipelineState:pipelines_[static_cast<std::size_t>(op.kernel)]];
                for (NSUInteger i = 0; i < op.buffers.size(); ++i) {
                    const auto& view = op.buffers[i];
                    if (!view.storage) continue;
                    const auto& buffer = static_cast<const Shared&>(*view.storage);
                    [encoder setBuffer:buffer.handle offset:view.offset atIndex:i];
                }
                std::visit([encoder](const auto& params) {
                    [encoder setBytes:&params length:sizeof(params) atIndex:3];
                }, op.parameters);
                [encoder dispatchThreadgroups:MTLSizeMake(op.groups_x, op.groups_y, 1)
                        threadsPerThreadgroup:MTLSizeMake(op.threads, 1, 1)];
            }
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) fail("complete command batch", command.error);
        }
    }
};

} // namespace

std::unique_ptr<core::gpu_port::ReferenceBackend> open_native(const Options& options,
    core::gpu_port::Capabilities* caps, DeviceInfo* info) {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        std::vector<DeviceInfo> observations;
        observations.reserve(devices.count);
        for (id<MTLDevice> device in devices) observations.push_back(observe(device));
        const auto index = detail::select_device(observations, options);
        id<MTLDevice> device = devices[index];
        if (device.registryID != observations[index].registry_id) refuse("Metal", "stale registry ID");
        auto driver = std::make_unique<MetalDriver>(device, observations[index], options);
        const auto width = core::gpu_port::subgroup_width(driver->limits(Kernel::rms).simd_width);
        auto selected = driver->info;
        auto backend = std::make_unique<detail::Runtime>(std::move(driver), options);
        if (caps) *caps = {index, selected.name, width, {}};
        if (info) *info = std::move(selected);
        return backend;
    }
}

} // namespace strix::metal
