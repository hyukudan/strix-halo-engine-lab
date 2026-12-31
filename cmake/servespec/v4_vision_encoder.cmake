# Shared vision encoder runtime (include/strix/vision, src/vision): host library with the FP32 reference tower, the
# device plan and the embed cache; the HIP runner where the HIP runtime is built.
add_library(strix_vision_encoder STATIC
    "${CMAKE_SOURCE_DIR}/src/vision/reference.cpp"
    "${CMAKE_SOURCE_DIR}/src/vision/projector.cpp"
    "${CMAKE_SOURCE_DIR}/src/vision/embed_cache.cpp")
if(NOT MSVC)
    # Projector activation: no fused multiply-add (rows are cache content; the device kernel keeps the same order).
    set_source_files_properties("${CMAKE_SOURCE_DIR}/src/vision/projector.cpp" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
endif()
target_include_directories(strix_vision_encoder PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_compile_features(strix_vision_encoder PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(strix_vision_encoder PUBLIC Threads::Threads)
if(MSVC)
    target_compile_definitions(strix_vision_encoder PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
strix_target_warnings(strix_vision_encoder)

strix_servespec_host_test(NAME strix-vision-encoder-tests
    SOURCES tests/vision_encoder_tests.cpp
    LIBS strix_vision_encoder)
if(TARGET strix-weight)
    strix_servespec_host_test(NAME strix-vision-lookup-weights-tests
        SOURCES tests/vision_lookup_weights_tests.cpp
        LIBS strix_vision_encoder strix-weight)
    strix_servespec_host_test(NAME strix-nemochonk-vision-tests
        SOURCES tests/nemochonk_vision_tests.cpp
                src/nemochonk/vision_adapter.cpp
                src/serve/json.cpp
                src/model_content_hash.cpp
                src/model_runtime_binding.cpp
                src/vision/resize.cpp
                src/vision/patchify.cpp
        LIBS strix_vision_encoder strix-weight strix_runtime_tier)
    if(TARGET strix-nemochonk-vision-tests)
        target_include_directories(strix-nemochonk-vision-tests PRIVATE "${CMAKE_SOURCE_DIR}/src")
        if(MSVC)
            target_compile_definitions(strix-nemochonk-vision-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
    endif()
endif()
strix_servespec_host_test(NAME strix-dense-fixture-checks-tests
    SOURCES tests/dense_fixture_checks_tests.cpp)
if(MSVC AND TARGET strix-vision-encoder-tests)
    target_compile_definitions(strix-vision-encoder-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(TARGET strix-vision-encoder-tests)
    set(schedule_defaults)
    set(schedule_off)
    foreach(form IN ITEMS HILO MLP_PAIR NORM_WAVE COLUMN_FAST PACK_TILED)
        list(APPEND schedule_defaults "--unset=STRIX_VISION_${form}")
        list(APPEND schedule_off "STRIX_VISION_${form}=0")
    endforeach()
    foreach(form IN ITEMS KEY_RANGE PROJECT_PACKED STAGE_F16)
        list(APPEND schedule_defaults "--unset=STRIX_VISION_${form}")
        list(APPEND schedule_off "--unset=STRIX_VISION_${form}")
    endforeach()
    add_test(NAME vision-schedule-default COMMAND ${CMAKE_COMMAND} -E env ${schedule_defaults}
        $<TARGET_FILE:strix-vision-encoder-tests> --schedule-forms on)
    add_test(NAME vision-schedule-off COMMAND ${CMAKE_COMMAND} -E env ${schedule_off}
        $<TARGET_FILE:strix-vision-encoder-tests> --schedule-forms off)
    foreach(policy IN ITEMS default off on)
        if(policy STREQUAL "default")
            set(projector_env "--unset=STRIX_VISION_PROJECT_DEVICE")
            set(projector_expected on)
        elseif(policy STREQUAL "off")
            set(projector_env "STRIX_VISION_PROJECT_DEVICE=0")
            set(projector_expected off)
        else()
            set(projector_env "STRIX_VISION_PROJECT_DEVICE=1")
            set(projector_expected on)
        endif()
        add_test(NAME vision-projector-policy-${policy} COMMAND ${CMAKE_COMMAND} -E env "${projector_env}"
            $<TARGET_FILE:strix-vision-encoder-tests> --project-device ${projector_expected})
    endforeach()
endif()

if(STRIX_ENABLE_HIP_RUNTIME AND TARGET strix_hip_runtime)
    add_library(strix_vision_encoder_hip STATIC "${CMAKE_SOURCE_DIR}/src/vision/encoder.hip")
    set_target_properties(strix_vision_encoder_hip PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_compile_options(strix_vision_encoder_hip PRIVATE
        ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -Wall -Wextra)
    target_include_directories(strix_vision_encoder_hip PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(strix_vision_encoder_hip PUBLIC strix_vision_encoder strix_hip_runtime)
    if(BUILD_TESTING)
        # Device self-test (synthetic towers against the host reference). Needs a GPU, so it is not a CTest test.
        add_executable(strix-vision-encoder-hip-tests "${CMAKE_SOURCE_DIR}/tests/vision_encoder_hip_tests.cpp")
        target_link_libraries(strix-vision-encoder-hip-tests PRIVATE strix_vision_encoder_hip)
        if(MSVC)
            target_compile_definitions(strix-vision-encoder-hip-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
        strix_target_warnings(strix-vision-encoder-hip-tests)
        # Shared visual projection and attention schedules. No weights or engine required.
        add_executable(strix-vision-schedule-hip-tests "${CMAKE_SOURCE_DIR}/tests/hip_vision_schedule_tests.hip")
        set_target_properties(strix-vision-schedule-hip-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-vision-schedule-hip-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt -Wall -Wextra)
        target_include_directories(strix-vision-schedule-hip-tests PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
        target_link_libraries(strix-vision-schedule-hip-tests PRIVATE strix_hip_runtime)
        # Device self-test of the shared dense FP16 core the GEMM is built on (column widths, idle-wave skip, padding).
        add_executable(strix-f16-dense-tall-hip-tests "${CMAKE_SOURCE_DIR}/tests/hip_f16_dense_tall_tests.hip")
        set_target_properties(strix-f16-dense-tall-hip-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-f16-dense-tall-hip-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -Wall -Wextra)
        target_include_directories(strix-f16-dense-tall-hip-tests PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
        target_link_libraries(strix-f16-dense-tall-hip-tests PRIVATE strix_hip_runtime)
        # Device self-test of the shared hi/lo panel launch (partial K iteration, partial output tile, blocked and unblocked
        # merge, exactly allocated buffers). Needs a GPU, so it is not a CTest test.
        add_executable(strix-f16-hilo-hip-tests "${CMAKE_SOURCE_DIR}/tests/hip_f16_hilo_tests.hip")
        set_target_properties(strix-f16-hilo-hip-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-f16-hilo-hip-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -Wall -Wextra)
        target_include_directories(strix-f16-hilo-hip-tests PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
        target_link_libraries(strix-f16-hilo-hip-tests PRIVATE strix_hip_runtime)
        # Device self-test of the shared dense flash core's one- and two-term operands against the host model of its
        # products and order and against exact attention (small residuals, cancellation, tails; two_term_model.hpp).
        # Run strix-dense-flash-terms-hip-tests explicitly and record its result; host CTest does not run it.
        # Causal single-split evidence only: no cyclic placement, split-K merge, production packing or image fidelity.
        add_executable(strix-dense-flash-terms-hip-tests "${CMAKE_SOURCE_DIR}/tests/hip_dense_flash_terms_tests.hip")
        set_target_properties(strix-dense-flash-terms-hip-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-dense-flash-terms-hip-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -Wall -Wextra)
        target_include_directories(strix-dense-flash-terms-hip-tests PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
        target_link_libraries(strix-dense-flash-terms-hip-tests PRIVATE strix_hip_runtime)
        # Kernel bench of the shared dense flash core on the engine shapes (synthetic data, no model): median ms, TF/s and
        # an output digest per case (two builds of the core with equal digests give equal bits). Run explicitly on a GPU.
        add_executable(strix-dense-flash-bench "${CMAKE_SOURCE_DIR}/tests/hip_dense_flash_bench.hip")
        set_target_properties(strix-dense-flash-bench PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-dense-flash-bench PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -Wall -Wextra)
        target_include_directories(strix-dense-flash-bench PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
        target_link_libraries(strix-dense-flash-bench PRIVATE strix_hip_runtime)
        # Device self-test of the dense flash core's MLA traits (row-major V, shared rope key, sink): traits == classic
        # bitwise, sink vs FP64. Run strix-dense-flash-mla-hip-tests explicitly; host CTest does not run it.
        add_executable(strix-dense-flash-mla-hip-tests "${CMAKE_SOURCE_DIR}/tests/hip_dense_flash_mla_tests.hip")
        set_target_properties(strix-dense-flash-mla-hip-tests PROPERTIES
            HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_compile_options(strix-dense-flash-mla-hip-tests PRIVATE
            ${STRIX_HIP_WAVE32_FLAG} -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -Wall -Wextra)
        target_include_directories(strix-dense-flash-mla-hip-tests PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
        target_link_libraries(strix-dense-flash-mla-hip-tests PRIVATE strix_hip_runtime)
    endif()
endif()

# CUDA device tower (vision::CudaEncoder): FP32 kernels in the shared CUDA core, the shared plan in src/vision. Device
# self-test needs a GPU, so it is not a CTest test; run strix-vision-encoder-cuda-tests explicitly.
if(TARGET strix_cuda_core_kernels OR TARGET strix_ds41_cuda_prefill OR STRIX_ENABLE_CUDA)
    if(NOT TARGET CUDA::cublas)
        find_package(CUDAToolkit REQUIRED)
    endif()
    add_library(strix_vision_encoder_cuda STATIC "${CMAKE_SOURCE_DIR}/src/vision/encoder_cuda.cu")
    target_include_directories(strix_vision_encoder_cuda PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_compile_options(strix_vision_encoder_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
    if(MSVC)
        target_compile_options(strix_vision_encoder_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
    endif()
    set_target_properties(strix_vision_encoder_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(strix_vision_encoder_cuda PUBLIC strix_vision_encoder CUDA::cublas)
    if(TARGET strix_cuda_core_kernels)
        target_link_libraries(strix_vision_encoder_cuda PRIVATE strix_cuda_core_kernels)
    else()
        target_sources(strix_vision_encoder_cuda PRIVATE "${CMAKE_SOURCE_DIR}/src/cuda/core/vision/vision_tower.cu")
    endif()
    if(BUILD_TESTING)
        add_executable(strix-vision-encoder-cuda-tests "${CMAKE_SOURCE_DIR}/tests/vision_encoder_cuda_tests.cpp")
        target_link_libraries(strix-vision-encoder-cuda-tests PRIVATE strix_vision_encoder_cuda)
        if(MSVC)
            target_compile_definitions(strix-vision-encoder-cuda-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
        strix_target_warnings(strix-vision-encoder-cuda-tests)
    endif()
endif()
