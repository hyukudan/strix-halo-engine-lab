include_guard(GLOBAL)
# Prefix identities resolve the same Trellis mix and safetensors files as the loader.
# Standalone test projects do not build the family library.
if(TARGET strix_ds41_trellis)
    add_library(ds41_prefix_readers ALIAS strix_ds41_trellis)
else()
    include("${CMAKE_CURRENT_LIST_DIR}/../cmake/StrixWeight.cmake")
    add_library(ds41_prefix_readers STATIC
        "${CMAKE_CURRENT_LIST_DIR}/../src/ds41_trellis.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/ds41_k2_experts.cpp")
    target_include_directories(ds41_prefix_readers PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
    target_link_libraries(ds41_prefix_readers PUBLIC strix-weight)
    if(MSVC)
        target_compile_options(ds41_prefix_readers PRIVATE /EHsc /utf-8 /W4 /D_CRT_SECURE_NO_WARNINGS)
    endif()
endif()
