# Every host planner uses the same device binding, topology and route sources.
include_guard(GLOBAL)
if(NOT TARGET strix_device)
    include("${CMAKE_CURRENT_LIST_DIR}/StrixDevice.cmake")
endif()

if(NOT TARGET strix_deploy)
    add_library(strix_deploy STATIC
        "${CMAKE_CURRENT_LIST_DIR}/../src/deploy/device.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/deploy/spec.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/deploy/plan.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/deploy/link.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/deploy/route.cpp")
    target_link_libraries(strix_deploy PUBLIC strix_model_description strix_device)
    target_compile_features(strix_deploy PUBLIC cxx_std_20)
    if(MSVC)
        target_compile_definitions(strix_deploy PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    if(COMMAND strix_target_warnings)
        strix_target_warnings(strix_deploy)
    endif()
endif()

# Standalone host fixtures can exercise the planner without loading a model or backend.
function(strix_add_deploy_tests)
    if(NOT BUILD_TESTING OR TARGET strix-deploy-tests)
        return()
    endif()
    set(tests "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests")
    add_executable(strix-deploy-tests "${tests}/deploy_tests.cpp")
    target_link_libraries(strix-deploy-tests PRIVATE strix_deploy strix_serve_json)
    add_executable(strix-route-planner-tests "${tests}/route_planner_tests.cpp")
    target_link_libraries(strix-route-planner-tests PRIVATE strix_deploy)
    foreach(target IN ITEMS strix-deploy-tests strix-route-planner-tests)
        if(COMMAND strix_target_warnings)
            strix_target_warnings(${target})
        endif()
        add_test(NAME ${target} COMMAND ${target})
    endforeach()
endfunction()
