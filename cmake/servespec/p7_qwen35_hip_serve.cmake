if(TARGET strix_cohort_session)
    strix_servespec_host_test(NAME strix-qwen35-hip-serve-policy-tests
        SOURCES tests/qwen35_hip_serve_policy_tests.cpp
        LIBS strix_cohort_session)
endif()

if(TARGET strix_cohort_session AND TARGET strix_qwen35_hip_engine)
    add_executable(strix-hip-qwen35-serve apps/hip_qwen35_serve_main.cpp src/xport/hip_tp_serve_gather.hip)
    set_target_properties(strix-hip-qwen35-serve PROPERTIES
        LINKER_LANGUAGE HIP HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_compile_features(strix-hip-qwen35-serve PRIVATE cxx_std_20)
    target_link_libraries(strix-hip-qwen35-serve PRIVATE strix_qwen35_hip_engine strix_cohort_session strix_device strix_dist strix_tp_xport)
    target_link_libraries(strix-hip-qwen35-serve PRIVATE strix_model_preset strix_weight_archive)  # --loop: [loop] spec, adapter sidecar
    strix_target_warnings(strix-hip-qwen35-serve)

    if(TARGET strix-hip-qwen35-decode)
        strix_servespec_python_test(NAME strix-qwen35-hip-loop-inspection
            SCRIPT tests/qwen35_hip_loop_inspection.py
            ARGS "$<TARGET_FILE:strix-hip-qwen35-decode>" "$<TARGET_FILE:strix-hip-qwen35-serve>"
                 "${CMAKE_SOURCE_DIR}/models/qwen3.8-27b.toml")
    endif()

    # Concurrency A/B and solo-token parity of the same packed cohort (token-id workloads, no tokenizer, no HTTP).
    add_executable(strix-hip-qwen35-cohort apps/hip_qwen35_cohort_main.hip)
    set_target_properties(strix-hip-qwen35-cohort PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix-hip-qwen35-cohort PRIVATE strix_qwen35_hip_engine strix_cohort_session)
endif()
