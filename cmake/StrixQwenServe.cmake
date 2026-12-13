# strix::decode_cli::parse_options (apps/hip_decode_options.cpp): the Qwen decode command-line parser, out of the
# header so that an edit to it rebuilds this file instead of every includer of apps/hip_decode_options.hpp.
# Its body reads build capabilities (STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME and its default,
# STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS), so there is one library per capability set and a caller links the one built
# like itself; the header puts the set in the symbol name, so a wrong pairing is a link error, never another parser:
#   strix_qwen_cli_options      host callers without the capabilities
#   strix_qwen_cli_options_a8   host tests that define STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1 by hand
#   strix_qwen_cli_options_hip  callers that take the capabilities from strix_hip_runtime (strix_link_qwen_serve)
# ARGN: the compile definitions of the set. Not in the default build: built when a caller links it.
function(strix_add_qwen_cli_options target)
    add_library(${target} STATIC EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/apps/hip_decode_options.cpp")
    target_compile_definitions(${target} PRIVATE ${ARGN})
    target_link_libraries(${target} PRIVATE strix_core)
    strix_target_warnings(${target})
endfunction()

if(STRIX_ENABLE_HIP_RUNTIME OR BUILD_TESTING)
    strix_add_qwen_cli_options(strix_qwen_cli_options)
    add_library(strix_qwen_serve_options STATIC src/qwen/session_service.cpp)
    target_include_directories(strix_qwen_serve_options PUBLIC src PRIVATE apps)
    target_link_libraries(strix_qwen_serve_options PUBLIC strix_session_runtime
        PRIVATE strix_qwen_model_description strix_device)
    strix_target_warnings(strix_qwen_serve_options)
endif()

if(BUILD_TESTING)
    add_executable(strix-qwen-job-sampling-tests tests/qwen_job_sampling_tests.cpp)
    target_link_libraries(strix-qwen-job-sampling-tests PRIVATE strix_core)
    strix_target_warnings(strix-qwen-job-sampling-tests)
    add_test(NAME strix-qwen-job-sampling-tests COMMAND strix-qwen-job-sampling-tests)
    set_tests_properties(strix-qwen-job-sampling-tests PROPERTIES ENVIRONMENT "STRIX_SAMPLING_REQUEST_IDENTITY=single")
    add_test(NAME strix-qwen-job-sampling-counter-tests COMMAND strix-qwen-job-sampling-tests counter)
    set_tests_properties(strix-qwen-job-sampling-counter-tests PROPERTIES ENVIRONMENT "STRIX_SAMPLING_REQUEST_IDENTITY=counter")

    add_executable(strix-qwen-serve-adapter-link-tests tests/qwen_serve_adapter_link_tests.cpp)
    target_link_libraries(strix-qwen-serve-adapter-link-tests PRIVATE strix_qwen_serve_options)
    strix_target_warnings(strix-qwen-serve-adapter-link-tests)
    add_test(NAME strix-qwen-serve-adapter-link-tests COMMAND strix-qwen-serve-adapter-link-tests)
    set_tests_properties(strix-qwen-serve-adapter-link-tests PROPERTIES TIMEOUT 30 LABELS "cpu;serve;qwen")

    add_executable(strix-qwen-serve-factory-tests tests/qwen_serve_factory_tests.cpp)
    target_include_directories(strix-qwen-serve-factory-tests PRIVATE apps tests)
    target_link_libraries(strix-qwen-serve-factory-tests PRIVATE strix_qwen_serve_options strix_session_shell)
    strix_target_warnings(strix-qwen-serve-factory-tests)
    add_test(NAME strix-qwen-serve-factory-tests COMMAND strix-qwen-serve-factory-tests "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(strix-qwen-serve-factory-tests PROPERTIES TIMEOUT 30 LABELS "cpu;serve;qwen")
    strix_add_qwen_cli_options(strix_qwen_cli_options_a8 STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME=1)
endif()

function(strix_link_qwen_serve)
    # Host tests that call decode_cli::parse_options: a new caller joins the list of the capability set it is built with.
    foreach(t strix-decode-optimization-profile-tests strix-final-generation-state-export-tests
            strix-hip-mtp-decode-options-tests strix-http-slot-capacity-tests strix-onfly-i4-tests
            strix-pair-baseline-tests strix-q8-weight-projection-options-tests strix-qwen-cli-http-parity-tests
            strix-qwen-lever-capability-tests strix-qwen-mtp-bundle-tests strix-qwen-product-profile-tests
            strix-qwen-profile-resolution-tests strix-qwen-startup-policy-tests strix-rotary-descriptor-tests
            strix-serve-config-tests strix-serve-health-tests)
        if(TARGET ${t})
            target_link_libraries(${t} PRIVATE strix_qwen_cli_options)
        endif()
    endforeach()
    foreach(t strix-decode-optimization-profile-a8-cli-tests strix-qwen-effective-config-tests
            strix-qwen-prompt-capability-tests)
        if(TARGET ${t})
            target_link_libraries(${t} PRIVATE strix_qwen_cli_options_a8)
        endif()
    endforeach()
    if(TARGET strix-qwen-prompt-capability-tests)
        if(TARGET strix-hip-decode-token AND STRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME)
            # Compile prompt and graph plans from metadata, without initializing a device.
            target_compile_definitions(strix-qwen-prompt-capability-tests PRIVATE STRIX_TEST_QWEN_HIP_CATALOG=1)
            target_link_libraries(strix-qwen-prompt-capability-tests PRIVATE strix_hip_runtime strix_qwen_cli_options_hip)
        else()
            target_link_libraries(strix-qwen-prompt-capability-tests PRIVATE strix_qwen_cli_options_a8)
        endif()
    endif()
    if(TARGET strix_qwen_serve_options AND NOT TARGET strix-hip-decode-token)
        target_link_libraries(strix_qwen_serve_options PRIVATE strix_qwen_cli_options)  # session_service.cpp parses
    endif()
    if(TARGET strix-hip-decode-token)
        # The decoder, its qualification runner and the serve adapter parse with the capabilities of the HIP runtime.
        strix_add_qwen_cli_options(strix_qwen_cli_options_hip)
        target_link_libraries(strix_qwen_cli_options_hip PRIVATE strix_hip_runtime)
        target_link_libraries(strix_qwen_serve_options PRIVATE strix_qwen_cli_options_hip)
        if(TARGET strix-qwen-yarn-host-compile-tests)
            target_link_libraries(strix-qwen-yarn-host-compile-tests PRIVATE strix_qwen_cli_options_hip)
        endif()
        # Compile the native setup once with the decoder's existing runtime and flags.
        add_library(strix_qwen_hip_decode STATIC apps/hip_decode_token_main.cpp)
        target_include_directories(strix_qwen_hip_decode PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
        target_link_libraries(strix_qwen_hip_decode PRIVATE strix_hip_runtime strix_lockstep strix_serve strix_serve_json
            strix_assets strix_qwen_model_description strix_device_profile strix_native_batch_owner
            strix_qwen_serve_options strix_cohort_session)
        target_compile_options(strix_qwen_hip_decode PRIVATE
            "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/include/strix/hip_runtime_telemetry.hpp\"")
        strix_target_warnings(strix_qwen_hip_decode)
        # --dflash DIR (apps/qwen_dflash_binding.hpp): the shared block drafter behind its host interface.
        # --dflash-rot-lut PACK (include/strix/spec/dflash/rot_lut_projector.hpp) binds the compiled rot-lut unit.
        if(TARGET strix_spec_dflash_post_mix_hip)
            target_link_libraries(strix_qwen_hip_decode PRIVATE strix_spec_dflash_post_mix_hip strix_hip_rot_lut)
        endif()
        strix_heavy_compile_targets(strix_qwen_hip_decode)  # created after the deferred heavy list ran
        target_link_libraries(strix_qwen_serve_options PRIVATE strix_hip_runtime)
        target_link_libraries(strix-hip-decode-token PRIVATE strix_qwen_hip_decode)
        target_link_libraries(strix_session_shell PRIVATE strix_qwen_hip_decode)
        strix_serve_register_engine(qwen strix::qwen)
        if(TARGET strix-qwen-serve-factory-tests)
            target_link_libraries(strix-qwen-serve-factory-tests PRIVATE strix_hip_runtime)
            target_compile_definitions(strix-qwen-serve-factory-tests PRIVATE STRIX_EXPECT_QWEN_SERVICE=1)
        endif()
        # Every target that links the HIP runtime here needs the explicit architecture list (offline builds have no
        # detected default).
        if(DEFINED STRIX_HIP_ARCHS)
            foreach(t strix_qwen_serve_options strix_qwen_hip_decode strix-qwen-serve-adapter-link-tests
                    strix-qwen-serve-factory-tests strix_qwen_cli_options_hip strix-qwen-prompt-capability-tests)
                if(TARGET ${t})
                    set_target_properties(${t} PROPERTIES HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
                endif()
            endforeach()
        endif()
    endif()
    if(TARGET strix-hip-mtp-model-qualification)
        target_link_libraries(strix-hip-mtp-model-qualification PRIVATE strix_qwen_serve_options strix_cohort_session)
    endif()
    if(TARGET strix-http-batch-session-tests)
        target_link_libraries(strix-http-batch-session-tests PRIVATE
            strix_native_batch_owner strix_qwen_serve_options strix_cohort_session)
    endif()
endfunction()
cmake_language(DEFER CALL strix_link_qwen_serve)
