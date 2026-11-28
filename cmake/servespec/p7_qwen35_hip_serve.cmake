if(TARGET strix_cohort_session AND TARGET strix_qwen35_hip_engine)
    add_executable(strix-hip-qwen35-serve apps/hip_qwen35_serve_main.cpp)
    set_target_properties(strix-hip-qwen35-serve PROPERTIES
        LINKER_LANGUAGE HIP HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_compile_features(strix-hip-qwen35-serve PRIVATE cxx_std_20)
    target_link_libraries(strix-hip-qwen35-serve PRIVATE strix_qwen35_hip_engine strix_cohort_session)
    strix_target_warnings(strix-hip-qwen35-serve)
endif()
