# Included after vise2e_media.cmake (natural sort order), which defines strix_vision_api_media.
strix_servespec_host_test(NAME hy4-serve-vision
    SOURCES tests/hy4_serve_vision_tests.cpp
    LIBS strix_hy4_vision strix_vision_api_media strix_vision_gguf strix_serve
    TIMEOUT 120)
if(TARGET hy4-serve-vision)
    target_include_directories(hy4-serve-vision PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_compile_definitions(hy4-serve-vision PRIVATE "STRIX_VISION_FIXTURE_DIR=\"${CMAKE_SOURCE_DIR}/tests/vision/fixtures\"")
    set_tests_properties(hy4-serve-vision PROPERTIES LABELS "cpu;hy4;vision;session")
endif()
