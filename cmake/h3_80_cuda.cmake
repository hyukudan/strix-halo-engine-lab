if(BUILD_TESTING)
    add_executable(strix-h3-cuda-sparse-tau-tests tests/h3/cuda/sparse_tau_tests.cpp)
    target_include_directories(strix-h3-cuda-sparse-tau-tests PRIVATE src)
    strix_target_warnings(strix-h3-cuda-sparse-tau-tests)
    add_test(NAME strix-h3-cuda-sparse-tau-tests COMMAND strix-h3-cuda-sparse-tau-tests)
    set_tests_properties(strix-h3-cuda-sparse-tau-tests PROPERTIES LABELS "h3;cpu")

    add_executable(strix-h3-cuda-operator-host-tests tests/h3/cuda/operator_host_tests.cpp)
    target_link_libraries(strix-h3-cuda-operator-host-tests PRIVATE strix_h3_attn_ref strix_h3_vae_host)
    strix_target_warnings(strix-h3-cuda-operator-host-tests)
    add_test(NAME strix-h3-cuda-operator-host-tests COMMAND strix-h3-cuda-operator-host-tests)
    set_tests_properties(strix-h3-cuda-operator-host-tests PROPERTIES LABELS "h3")

    add_executable(strix-h3-cuda-route-tests tests/h3/cuda/image_route_tests.cpp)
    target_include_directories(strix-h3-cuda-route-tests PRIVATE src include)
    strix_target_warnings(strix-h3-cuda-route-tests)
    add_test(NAME strix-h3-cuda-route-off COMMAND strix-h3-cuda-route-tests)
    add_test(NAME strix-h3-cuda-route-on COMMAND strix-h3-cuda-route-tests on)
    set_tests_properties(strix-h3-cuda-route-off PROPERTIES LABELS "h3"
        ENVIRONMENT "STRIX_H3_DEVICE_EULER=0;STRIX_H3_CUDA_VAE_RESIDUAL_RMS=0")
    set_tests_properties(strix-h3-cuda-route-on PROPERTIES LABELS "h3"
        ENVIRONMENT "STRIX_H3_DEVICE_EULER=1;STRIX_H3_CUDA_VAE_RESIDUAL_RMS=1")
endif()

# MiniMax H3 Image native CUDA sm_120a backend (strictly opt-in; HIP builds untouched).
if(STRIX_ENABLE_CUDA_RUNTIME)
    add_library(strix_h3_cuda STATIC
        src/h3/cuda/h3_cuda_gemm.cu
        src/h3/cuda/h3_cuda_attn.cu
        src/h3/cuda/h3_cuda_glue.cu
        src/h3/cuda/h3_cuda_forward.cu
        src/h3/cuda/h3_cuda_vae.cu
    )
    target_include_directories(strix_h3_cuda PUBLIC src include)
    target_link_libraries(strix_h3_cuda PUBLIC strix_h3_block_ref strix_h3_vae_host CUDA::cudart)
    set_target_properties(strix_h3_cuda PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "120a"
    )
    target_compile_options(strix_h3_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-O3>
    )

    add_executable(strix-h3-image-cuda apps/h3_image_cuda_main.cpp)
    target_include_directories(strix-h3-image-cuda PRIVATE src include)
    target_link_libraries(strix-h3-image-cuda PRIVATE strix_h3_cuda)
    find_package(PNG QUIET)
    if(PNG_FOUND)
        target_link_libraries(strix-h3-image-cuda PRIVATE PNG::PNG)
        target_compile_definitions(strix-h3-image-cuda PRIVATE STRIX_H3_IMAGE_PNG=1)
    endif()
    set_target_properties(strix-h3-image-cuda PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "120a"
    )
endif()
