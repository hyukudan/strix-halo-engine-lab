# Nemotron-Labs-Cascade-3-30B-A3B (nemotron_cascade3): Phase 1 host foundation/oracle +
# Phase 3 CUDA sm_120a engine (-DSTRIX_FAMILY_NEMOTRON_CASCADE3=ON -DSTRIX_ENABLE_CUDA_RUNTIME=ON -> strix-cuda-nemotron-cascade3) +
# Phase 3 HIP gfx1151 engine (-DSTRIX_FAMILY_NEMOTRON_CASCADE3=ON -DSTRIX_ENABLE_HIP_RUNTIME=ON -> strix-hip-nemotron-cascade3).
strix_register_model_family(KEY nemotron_cascade3 INSPECTION_ONLY nemotron_labs_cascade_3_30b_a3b)
