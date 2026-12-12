# Inkling 2 command line: generation and the gate bind the HIP grouped MoE through ONE shared binder
# (bind_cli_hip_grouped_moe, the same switch + pretile resolver as strix-serve), never through a local copy.
file(READ "${STRIX_ROOT}/apps/inkling2_mini_gpu_main.hpp" text)
string(REGEX MATCHALL "bind_cli_hip_grouped_moe[(]" binds "${text}")
list(LENGTH binds n_binds)
string(REGEX MATCHALL "resolve_hip_grouped_switch[(]" switches "${text}")
list(LENGTH switches n_switches)
string(REGEX MATCHALL "set_wide_expert_batch_decode[(]" images "${text}")
list(LENGTH images n_images)
# Image binds: the binder's grouped bind, its TURBO FP16 trait rebind, the resident route's grouped image (CUDA fixed
# grouped MoE and the shared resolver's row-width bind) and the decode-step plan's grouped image.
string(FIND "${text}" "cli::cli_grouped_moe_request(options.tier, hip_moe_fp16, loaded->scope.device_class," generation)
if(NOT n_binds EQUAL 3 OR NOT n_switches EQUAL 1 OR NOT n_images EQUAL 4 OR generation EQUAL -1)
    message(FATAL_ERROR "inkling2 CLI grouped MoE binder is not shared: binder sites ${n_binds} (want definition + "
        "gate + generation = 3), switch resolutions ${n_switches} (want 1), image binds ${n_images} (want grouped + FP16 trait + resident route + decode step = 4), "
        "generation request found=${generation}")
endif()
message(STATUS "inkling2 CLI grouped MoE: one shared binder for generation and the gate")

# A profile-column decode request may decline. An explicit request must still fail closed.
string(FIND "${text}" "mini_block_scaled_moe_from_column(options.tier)" column)
string(FIND "${text}" "route_ksplit, block_scaled_moe_column)" forward)
if(column EQUAL -1 OR forward EQUAL -1)
    message(SEND_ERROR "Inkling CLI generation lost the source of the block-scaled MoE request")
endif()

# Graph/tape allocation precedes the backend bind. Both must consume the very same admitted split.
file(READ "${STRIX_ROOT}/src/inkling2/inkling2_mini_serve_device.hpp" served)
string(FIND "${served}" "const auto attention = serve::resolve_resident_cuda_decode_attention(" resolved)
string(FIND "${served}" "const bool graph_row_split = attention.row_split" effective)
string(FIND "${served}" "const bool kv_windows = serve::resident_draft_graph_kv_supported(" windows)
string(FIND "${served}" "!kServeHip, graph_row_split)" forwarded)
string(FIND "${served}" "bind_cuda_decode_attention(attention, row_split_kv" bound)
if(resolved LESS 0 OR NOT resolved LESS effective OR NOT effective LESS windows OR
   NOT windows LESS forwarded OR NOT forwarded LESS bound)
    message(SEND_ERROR "Inkling paged graph admission must use the bound CUDA attention split")
endif()
