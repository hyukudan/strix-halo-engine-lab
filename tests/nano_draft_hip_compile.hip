// Compile-only graph entry points. Instantiate both GRU shapes and the K4
// schedule without opening a device, loading weights or linking a runtime.
#include "strix/spec/eagle3_gru_draft_hip.cuh"
#include "strix/spec/eagle3_gru_factorized.cuh"
#include "strix/models/nemochonk/nano_dflash_resident.cuh"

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
