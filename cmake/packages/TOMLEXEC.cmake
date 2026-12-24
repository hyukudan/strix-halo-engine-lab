# TOML spec execution: models/spec/*.toml lowered onto the backend catalogue (src/exec/lowering.cpp), the HIP stage
# resolver (host) and the HIP executor of compiled spec programs (src/exec/executor_hip.hip).
if(TARGET strix_model_decl AND TARGET strix_exec_catalog)
    add_library(strix_exec_lowering STATIC src/exec/lowering.cpp src/exec/hip_stage_resolver.cpp src/exec/hip_stage_binders.cpp
        src/exec/hip_binders_inkling2.cpp)
    target_include_directories(strix_exec_lowering PUBLIC include PRIVATE src)
    target_link_libraries(strix_exec_lowering PUBLIC strix_exec_catalog strix_model_decl)
    strix_target_warnings(strix_exec_lowering)

    if(BUILD_TESTING)
        add_executable(strix-exec-decl-lowering-tests tests/exec/decl_lowering_tests.cpp)
        target_include_directories(strix-exec-decl-lowering-tests PRIVATE src)
        target_link_libraries(strix-exec-decl-lowering-tests PRIVATE strix_exec_lowering strix_exec)
        strix_target_warnings(strix-exec-decl-lowering-tests)
        add_test(NAME strix-exec-decl-lowering-tests COMMAND strix-exec-decl-lowering-tests "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(strix-exec-decl-lowering-tests PROPERTIES LABELS "host;cpu;plan" TIMEOUT 30)
        add_executable(strix-exec-hip-graph-tests tests/exec_hip_graph_tests.cpp)
        target_include_directories(strix-exec-hip-graph-tests PRIVATE include src)
        target_compile_features(strix-exec-hip-graph-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-exec-hip-graph-tests)
        add_test(NAME strix-exec-hip-graph-tests COMMAND strix-exec-hip-graph-tests)
        set_tests_properties(strix-exec-hip-graph-tests PROPERTIES LABELS "host;cpu;plan" TIMEOUT 30)
        # Node tool (needs a checkpoint, no GPU): admits a spec against the pack's headers. Not a CTest.
        add_executable(strix-exec-spec-pack-check tests/exec/spec_pack_check.cpp)
        target_include_directories(strix-exec-spec-pack-check PRIVATE src)
        target_link_libraries(strix-exec-spec-pack-check PRIVATE strix_exec_lowering strix-weight)
        strix_target_warnings(strix-exec-spec-pack-check)
    endif()

    if(STRIX_ENABLE_HIP_RUNTIME)
        add_library(strix_exec_hip STATIC src/exec/executor_hip.hip)
        target_include_directories(strix_exec_hip PUBLIC include PRIVATE src)
        target_include_directories(strix_exec_hip SYSTEM PUBLIC "${STRIX_HIP_INCLUDE_DIR}")
        set_target_properties(strix_exec_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
                              HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix_exec_hip PUBLIC strix_exec_lowering "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix_exec_hip)
        # hy4-flash binders: the forward's model views and kernels, compiled with the forward's numerics flags.
        if(TARGET strix_hy4_hip)
            add_library(strix_exec_hip_hy4 STATIC src/exec/hip_binders_hy4.hip)
            target_include_directories(strix_exec_hip_hy4 PUBLIC include src)
            set_target_properties(strix_exec_hip_hy4 PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
                                  HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_compile_options(strix_exec_hip_hy4 PRIVATE ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off
                -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee)
            target_link_libraries(strix_exec_hip_hy4 PUBLIC strix_exec_hip strix_hy4_hip)
            strix_target_warnings(strix_exec_hip_hy4)
        endif()
        # inkling2-mini: the walk of production calls the spec binders forward to, with the resident forward's flags.
        if(TARGET strix_inkling2_resident_hip AND TARGET strix-inkling2-mini-hip)
            add_library(strix_exec_hip_inkling2 STATIC src/exec/hip_inkling2_walk.hip)
            get_target_property(_ink_walk_options strix-inkling2-mini-hip COMPILE_OPTIONS)
            set_target_properties(strix_exec_hip_inkling2 PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
                                  HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix_exec_hip_inkling2 PUBLIC include src)
            target_compile_options(strix_exec_hip_inkling2 PRIVATE ${_ink_walk_options})
            target_link_libraries(strix_exec_hip_inkling2 PUBLIC strix_exec_hip strix_inkling2_resident_hip strix_tiled_core
                strix_hip_runtime strix_inkling2_mini_checkpoint strix_core strix_serve strix_device_hip)
            strix_target_warnings(strix_exec_hip_inkling2)
        endif()
        # GPU runner (not a CTest): greedy decode through the spec Program next to the production decode of the same
        # loaded engine, ids + logits bits per step (hy4 and inkling2). Compiled with the resident forward's flags.
        if(BUILD_TESTING AND TARGET strix_exec_hip_hy4 AND TARGET strix_exec_hip_inkling2)
            add_executable(strix-exec-spec-decode tests/exec/spec_decode.hip)
            set_target_properties(strix-exec-spec-decode PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
                                  HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
            target_include_directories(strix-exec-spec-decode PRIVATE include src)
            target_compile_options(strix-exec-spec-decode PRIVATE ${_ink_walk_options})
            target_link_libraries(strix-exec-spec-decode PRIVATE strix_exec_hip_hy4 strix_exec_hip_inkling2 strix_exec)
            strix_target_warnings(strix-exec-spec-decode)
        endif()
    endif()
endif()
