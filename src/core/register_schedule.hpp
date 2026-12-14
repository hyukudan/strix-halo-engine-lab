#pragma once

// Schedules and kernel forms whose register allocation was read in the gfx1151 ISA of one toolchain only. Each one
// issues the same loads and runs the same decode expressions and WMMA chains as the incumbent it replaces: same bits.
// Only the position of a wait, the live ranges and the register allocation differ.
//
// clang 23 and later: 0 spill, 0 scratch on every kernel below. clang 22 (ROCm 7.2.x) already keeps the 16-tile forms
// at the 256-VGPR cap with the registers of the WMMA chains in scratch, and each of these adds live registers there, so
// it keeps the incumbent schedule and does not build the extra forms (a request for one runs the incumbent kernel).
//
// STRIX_STAGE_WAIT_BEHIND_WMMA / kStageWaitBehindWmma: where a staged FP16 kernel waits for the next stage's weight
// loads (f16_dense_tall core split stage, bf16_rows_f16 Columns, lowbit_f16_staging LowBitF16Staging). Behind the
// WMMAs, the stager issues the next stage's loads, runs the stage's WMMAs and reads the loaded words only after them, so
// the load latency hides behind the stage (each owner's comment gives its ISA finding); the loaded words are then live
// across the WMMAs. Otherwise the first use of a loaded word stands where the load is issued (the incumbent).
//
// kCapRegisterForms: kernel forms that fill the 256-VGPR file and stay out of scratch only under the newer allocator:
// the in-register two-row-tile q8a8 form (f16_dense_q8a8.hpp kRows2 without kStageA, 2 x 8 accumulators) and the
// unpinned core2 down of the Q4_K x A8 prefill (STRIX_QPF2K_MOE_UNPIN). clang 22 spills both (CI image: up to 1,044
// and 768 bytes of scratch per lane), more than the incumbent kernel they would replace.
#if defined(__clang_major__) && __clang_major__ >= 23
#define STRIX_STAGE_WAIT_BEHIND_WMMA 1
#define STRIX_CAP_REGISTER_FORMS 1
#else
#define STRIX_STAGE_WAIT_BEHIND_WMMA 0
#define STRIX_CAP_REGISTER_FORMS 0
#endif

namespace strix::core {
inline constexpr bool kStageWaitBehindWmma = STRIX_STAGE_WAIT_BEHIND_WMMA != 0;
inline constexpr bool kCapRegisterForms = STRIX_CAP_REGISTER_FORMS != 0;
}  // namespace strix::core
