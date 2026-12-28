# Image input of the Qwen servers (--vision MMPROJ.gguf): the Qwen adapter, the shared media bridge and the device
# tower, bound after the fragments that define them (strix_qwen_vision in v9_qwen_vision.cmake, the bridge in
# vise2e_media.cmake). The HIP decode library is created by a deferred call (StrixQwenServe.cmake), so its binding is
# deferred too.
function(strix_bind_qwen_vision_serve)
    if(TARGET strix_qwen_vision AND TARGET strix_vision_api_media)
        foreach(t strix_qwen_hip_decode strix-hip-mtp-model-qualification)
            if(TARGET ${t} AND TARGET strix_vision_encoder_hip)
                target_link_libraries(${t} PUBLIC strix_qwen_vision strix_vision_api_media strix_vision_encoder_hip)
                target_compile_definitions(${t} PRIVATE STRIX_QWEN_VISION_SERVE=1)
            endif()
        endforeach()
        if(TARGET strix-hip-qwen35-serve AND TARGET strix_vision_encoder_hip)
            target_link_libraries(strix-hip-qwen35-serve PRIVATE strix_qwen_vision strix_vision_api_media strix_vision_encoder_hip)
            target_compile_definitions(strix-hip-qwen35-serve PRIVATE STRIX_QWEN_VISION_SERVE=1)
        endif()
        if(TARGET strix-cuda-qwen-serve AND TARGET strix_vision_encoder_cuda)
            target_link_libraries(strix-cuda-qwen-serve PRIVATE strix_qwen_vision strix_vision_api_media strix_vision_encoder_cuda)
            target_compile_definitions(strix-cuda-qwen-serve PRIVATE STRIX_QWEN_VISION_SERVE=1)
        endif()
    endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL strix_bind_qwen_vision_serve)
