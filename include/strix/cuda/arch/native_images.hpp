#pragma once

namespace strix::cuda::arch {

// Architecture-specific CUDA images have exact compute-capability matching.
struct NativeNvfp4Images {
    bool sm120 = false;
    bool sm121 = false;

    [[nodiscard]] constexpr bool supports(int major, int minor) const noexcept {
        return major == 12 && ((minor == 0 && sm120) || (minor == 1 && sm121));
    }
};

// A module describes only the images it actually supplies. In particular a generic
// SM12x object cannot stand in for an architecture-specific block-scaled body.
enum class Feature { portable, pdl, native_nvfp4 };

struct ModuleImages {
    bool sm89 = false, sm120 = false, sm121 = false;
    NativeNvfp4Images nvfp4{};
    bool pdl = false;

    [[nodiscard]] constexpr bool supports(int major, int minor, Feature feature) const noexcept {
        const bool ada = major == 8 && minor == 9 && sm89;
        const bool blackwell = major == 12 && ((minor == 0 && sm120) || (minor == 1 && sm121));
        switch (feature) {
            case Feature::portable: return ada || blackwell;
            case Feature::pdl: return blackwell && pdl;
            case Feature::native_nvfp4: return nvfp4.supports(major, minor);
        }
        return false;
    }
};

// Internal linkage is important. Different objects in one binary can have different images.
[[maybe_unused]] static constexpr ModuleImages module_images() noexcept {
    ModuleImages result{};
#if defined(STRIX_CUDA_IMAGE_SM89)
    result.sm89 = true;
#endif
#if defined(STRIX_CUDA_IMAGE_SM120)
    result.sm120 = true;
#endif
#if defined(STRIX_CUDA_IMAGE_SM121)
    result.sm121 = true;
#endif
#if defined(STRIX_CUDA_IMAGE_PDL)
    result.pdl = true;
#endif
#if defined(STRIX_CUDA_LINKED_NVFP4_SM120) || (defined(STRIX_CUDA_NATIVE_NVFP4) && defined(STRIX_CUDA_NVFP4_SM120))
    result.nvfp4.sm120 = true;
#endif
#if defined(STRIX_CUDA_LINKED_NVFP4_SM121) || (defined(STRIX_CUDA_NATIVE_NVFP4) && defined(STRIX_CUDA_NVFP4_SM121))
    result.nvfp4.sm121 = true;
#endif
    return result;
}

}  // namespace strix::cuda::arch
