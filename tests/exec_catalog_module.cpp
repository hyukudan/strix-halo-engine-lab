// Compiled twice with different target-private definitions in the same host test.
#include "strix/cuda/arch/native_images.hpp"

namespace catalog_test {
strix::cuda::arch::ModuleImages STRIX_TEST_MODULE() {
    return strix::cuda::arch::module_images();
}
} // namespace catalog_test
