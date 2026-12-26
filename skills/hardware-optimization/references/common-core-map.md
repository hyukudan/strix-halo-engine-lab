# Follow the operation to its owner

Confirm the checkout with `git ls-files -- models data/catalog include/strix src cmake`. Use `git grep -n` on the operation name to find the binding and tests.

| Decision | Owner | Change here when |
|---|---|---|
| Model glue | `models/registry.toml`, `models/spec/`, family adapter | Declare stages, tensor roles, required arithmetic and drafter assets |
| Operation forms | `include/strix/exec/catalog.hpp`, `data/catalog/`, `src/exec/` | Extend a reusable form or binding |
| Format and instruction eligibility | `src/weight/readers/`, `include/strix/weight/`, `include/strix/lowprec/capability.hpp` | Separate readable weights from admitted operands |
| Execution policy | `include/strix/exec/`, `include/strix/session/`, `include/strix/serve/` | Share graph, state, KV, scheduling and receipts |
| Distribution | `include/strix/pair/`, `include/strix/dist/` | Plan ownership, exchanges and overlap from measured links |
| Service shell | `src/serve/run.cpp` | Select registered families and manage HTTP lifecycle |
| Isolated measurement | `tools/bench/` | Exercise one operation without loading a model |

## Backend entry points

These are inspection points. Verify each operation and route independently on hardware.

| Family and backend | Build and capability inspection | Shared implementation |
|---|---|---|
| AMD RDNA 3/3.5/4, CDNA 3/4 via HIP/ROCm | `cmake/StrixHipArchs.cmake`, `include/strix/hip/arch.hpp`, `include/strix/hip_arch_caps.hpp` | `src/core/`, `src/moe_core/`, `src/attn_core/` |
| NVIDIA Ada, Hopper, Blackwell via CUDA | `cmake/StrixCudaArchs.cmake`, `src/cuda/arch/capability.hpp` | `src/cuda/core/` |
| Intel Arc Xe2 via SYCL | `cmake/StrixIntel.cmake`, `src/intel/core/backend_sycl.hpp` | `src/intel/core/reference_sycl.cpp`, `src/intel/core/xmx_sycl.hpp` |
| Apple Silicon via Metal | `cmake/StrixMetal.cmake`, `src/metal/core/backend_metal.mm` | `src/metal/core/dense.metal`, `src/metal/core/rms_norm.metal` |
| Vulkan compute | `cmake/StrixVulkan.cmake`, `src/vulkan/core/backend_vulkan.cpp` | `src/vulkan/core/rms_norm.comp` |

For a new tile, share shape selection and cost policy. Keep lane mapping and instruction emission inside the selected backend. A shader test or reference submission establishes only the operation it exercises.
