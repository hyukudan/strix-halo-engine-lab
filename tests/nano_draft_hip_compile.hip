// Compile-only graph entry points. Instantiate both GRU shapes and the K4
// schedule without opening a device, loading weights or linking a runtime.
// hipcc -std=c++20 --offload-arch=gfx1151 -Iinclude -Isrc -fsyntax-only tests/nano_draft_hip_compile.hip
// Repeat with -DTEST_MISSING_WAVE_SIZE=1 (legacy missing) or =2 (both missing).
// Older SDK headers themselves need the legacy macro, so hide it only afterwards.
#ifdef TEST_MISSING_WAVE_SIZE
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#undef __AMDGCN_WAVEFRONT_SIZE
#if TEST_MISSING_WAVE_SIZE == 2
#undef __AMDGCN_WAVEFRONT_SIZE__
#endif
#endif
#include "strix/spec/eagle3_gru_draft_hip.cuh"
#include "strix/spec/eagle3_gru_factorized.cuh"
#include "strix/models/nemochonk/nano_dflash_resident.cuh"

// Also parse the wave-local LDS exchanges and aligned dispatch scratch.
#include "models/nemochonk/nano_hip_pf.cuh"
#include "moe_core/grouped_mxfp4_dispatch.hpp"

template<class T> struct DeviceView { T* p; };
namespace gru = strix::spec::eagle3_gru;
using V2 = gru::Factorized<1536, 512>;
void compile_nano_drafts(gru::Weights v1, gru::Workspace* workspace, V2::View v2, V2::State* state,
                         strix::models::nemochonk::nano_dflash::ResidentK4<DeviceView>& block,
                         const float* taps, const int* previous, const int* pending, int* ids,
                         const unsigned* anchor, unsigned* slots, hipStream_t stream) {
    gru::draft_round(v1, workspace, taps, previous, pending, ids, 4, stream);
    V2::draft(v2, state, taps, previous, pending, ids, 4, stream);
    block.propose(taps, anchor, slots, stream);
}
