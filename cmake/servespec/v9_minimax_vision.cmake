# MiniMax-M3.1-Flash image tower on the shared vision stack (strix_minimax_vision).
# Auto-included by cmake/servespec/hook.cmake; zero edits to CMakeLists.txt or the text-only engine.
# The host test lives in vise3_minimax_serve_vision.cmake (included after vise2e_media.cmake defines strix_vision_api_media).
if(TARGET strix_vision_encoder AND TARGET strix_vision_preprocess AND TARGET strix_model_data AND TARGET strix_serve AND TARGET strix-weight)
    add_library(strix_minimax_vision STATIC "${CMAKE_SOURCE_DIR}/src/minimax/vision/minimax_vision.cpp")
    target_include_directories(strix_minimax_vision PUBLIC "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
    target_compile_features(strix_minimax_vision PUBLIC cxx_std_20)
    target_link_libraries(strix_minimax_vision PUBLIC
        strix_vision_encoder strix_vision_preprocess strix_model_data strix_serve strix-weight)
    if(NOT MSVC)
        target_compile_options(strix_minimax_vision PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    strix_target_warnings(strix_minimax_vision)
endif()
