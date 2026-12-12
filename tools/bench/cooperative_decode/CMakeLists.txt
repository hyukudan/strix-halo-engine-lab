# Included by the launch-cost package after the shared runtime targets exist.
set(coop_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(coop_host "${coop_root}/src/dist/cooperative_decode.cpp")
if(BUILD_TESTING)
    add_executable(strix-cooperative-decode-tests "${coop_root}/tests/cooperative_decode_tests.cpp" "${coop_host}")
    target_include_directories(strix-cooperative-decode-tests PRIVATE "${coop_root}/include")
    target_compile_features(strix-cooperative-decode-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-cooperative-decode-tests)
    add_test(NAME strix-cooperative-decode-tests COMMAND strix-cooperative-decode-tests)
    set_tests_properties(strix-cooperative-decode-tests PROPERTIES LABELS "cpu;pair;exactness" TIMEOUT 30)
endif()

if(STRIX_ENABLE_HIP_RUNTIME)
    target_sources(strix_dist PRIVATE "${coop_host}" "${coop_root}/src/dist/cooperative_channel_hip.cpp")
    target_link_libraries(strix_dist PRIVATE strix_device)
    set_target_properties(strix_dist PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
        HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    set_source_files_properties("${coop_root}/src/dist/cooperative_channel_hip.cpp"
        TARGET_DIRECTORY strix_dist PROPERTIES LANGUAGE HIP)
    set_source_files_properties("${coop_root}/src/dist/cooperative_head_hip.cpp"
        TARGET_DIRECTORY strix_hip_runtime PROPERTIES LANGUAGE HIP)
    set_source_files_properties(dist_spaced.cpp PROPERTIES LANGUAGE HIP)
    target_sources(strix_hip_runtime PRIVATE "${coop_root}/src/dist/cooperative_head_hip.cpp")
    add_library(strix_lockstep_link STATIC "${coop_root}/src/dist/lockstep_link_hip.cpp")
    set_source_files_properties("${coop_root}/src/dist/lockstep_link_hip.cpp" PROPERTIES LANGUAGE HIP)
    set_target_properties(strix_lockstep_link PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
        HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix_lockstep_link PUBLIC strix_tp_xport)
    strix_target_warnings(strix_lockstep_link)
    add_executable(strix-dist-spaced-bench dist_spaced.cpp)
    set_target_properties(strix-dist-spaced-bench PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
        HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_link_libraries(strix-dist-spaced-bench PRIVATE strix_dist strix_device_hip strix_lockstep_link)
    strix_target_warnings(strix-dist-spaced-bench)
endif()
