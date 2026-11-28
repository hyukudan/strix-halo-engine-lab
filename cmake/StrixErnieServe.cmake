# ERNIE serve binding (strix-serve --model ernie-5.5-flash-preview): host-only family options, shared-API binding and
# ServiceFactory (src/ernie/serve/session_service.cpp). Included by strix_session_link_services
# (cmake/StrixSession.cmake), which links it into the serve shell. The HIP session (pair protocol over the device rank) is
# linked only when the HIP rank is built (target strix_ernie_hip_session).
if(TARGET strix_serve AND TARGET strix_ernie_serve AND TARGET strix_session_runtime AND NOT TARGET strix_ernie_session_service)
    add_library(strix_ernie_session_service STATIC "${_strix_session_root}/src/ernie/serve/session_service.cpp")
    target_include_directories(strix_ernie_session_service PUBLIC "${_strix_session_root}/src")
    target_link_libraries(strix_ernie_session_service PUBLIC strix_session_runtime strix_serve strix_ernie_serve)
    if(TARGET strix_ernie_hip_session)
        target_compile_definitions(strix_ernie_session_service PUBLIC STRIX_ERNIE_SERVE_HIP=1)
        target_link_libraries(strix_ernie_session_service PRIVATE strix_ernie_hip_session)
    endif()
    strix_session_warnings(strix_ernie_session_service)
    if(BUILD_TESTING)
        add_executable(ernie_serve_tests "${_strix_session_root}/tests/ernie_serve_tests.cpp")
        target_link_libraries(ernie_serve_tests PRIVATE strix_ernie_session_service strix_session_shell)
        strix_session_warnings(ernie_serve_tests)
        add_test(NAME ernie-serve COMMAND ernie_serve_tests "${_strix_session_root}")
        set_tests_properties(ernie-serve PROPERTIES TIMEOUT 120 LABELS "cpu;serve;ernie")
    endif()
endif()
