# Prompt-state hand-off planner shared by every family (include/strix/pair/state_owners.hpp, state_decls.hpp,
# state_relay.hpp): one copy per owner, relay inside the pair, prefix first. Host only, header only.
if(NOT BUILD_TESTING OR TARGET strix-pair-state-owners-tests)
    return()
endif()
add_executable(strix-pair-state-owners-tests ${CMAKE_CURRENT_LIST_DIR}/../tests/pair_state_owners_tests.cpp)
target_include_directories(strix-pair-state-owners-tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
target_compile_features(strix-pair-state-owners-tests PRIVATE cxx_std_20)
if(MSVC)
    target_compile_definitions(strix-pair-state-owners-tests PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix-pair-state-owners-tests)
endif()
add_test(NAME strix-pair-state-owners-tests COMMAND strix-pair-state-owners-tests)
set_tests_properties(strix-pair-state-owners-tests PROPERTIES LABELS "cpu" TIMEOUT 30)

add_executable(strix-pair-prefill-decode-tests ${CMAKE_CURRENT_LIST_DIR}/../tests/pair_prefill_decode_tests.cpp)
target_include_directories(strix-pair-prefill-decode-tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
target_compile_features(strix-pair-prefill-decode-tests PRIVATE cxx_std_20)
target_link_libraries(strix-pair-prefill-decode-tests PRIVATE Threads::Threads)
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix-pair-prefill-decode-tests)
endif()
add_test(NAME strix-pair-prefill-decode-tests COMMAND strix-pair-prefill-decode-tests)
set_tests_properties(strix-pair-prefill-decode-tests PROPERTIES LABELS "cpu" TIMEOUT 30)

# The same hand-off as a state machine: layer-ordered frames, landing lease, cancellation, lost acknowledgement.
add_executable(strix-pair-disaggregate-tests ${CMAKE_CURRENT_LIST_DIR}/../tests/pair_disaggregate_tests.cpp)
target_include_directories(strix-pair-disaggregate-tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
target_compile_features(strix-pair-disaggregate-tests PRIVATE cxx_std_20)
target_link_libraries(strix-pair-disaggregate-tests PRIVATE Threads::Threads)
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix-pair-disaggregate-tests)
endif()
add_test(NAME strix-pair-disaggregate-tests COMMAND strix-pair-disaggregate-tests)
set_tests_properties(strix-pair-disaggregate-tests PROPERTIES LABELS "cpu" TIMEOUT 60)

# Planner data of the pair stage map: per-layer [gdn, qsa, moe] cost vectors, rank-speed balance and calibration.
add_executable(strix-stage-map-policy-tests
    ${CMAKE_CURRENT_LIST_DIR}/../tests/stage_map_policy_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/model_description.cpp)
target_include_directories(strix-stage-map-policy-tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
target_compile_features(strix-stage-map-policy-tests PRIVATE cxx_std_20)
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix-stage-map-policy-tests)
endif()
add_test(NAME strix-stage-map-policy-tests COMMAND strix-stage-map-policy-tests)
set_tests_properties(strix-stage-map-policy-tests PROPERTIES LABELS "cpu" TIMEOUT 60)

# Pin actual serialized traffic, separately from the declaration's tensor capacity estimates.
add_executable(pair_state_serialized_tests
    ${CMAKE_CURRENT_LIST_DIR}/../tests/pair_state_serialized_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/deepseek41_attention_state.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/ds41_attention.cpp)
target_include_directories(pair_state_serialized_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include
                                                               ${CMAKE_CURRENT_LIST_DIR}/../src)
target_compile_features(pair_state_serialized_tests PRIVATE cxx_std_20)
if(MSVC)
    target_compile_definitions(pair_state_serialized_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(COMMAND strix_target_warnings)
    strix_target_warnings(pair_state_serialized_tests)
endif()
add_test(NAME pair-state-ds41-serialized COMMAND pair_state_serialized_tests)
set_tests_properties(pair-state-ds41-serialized PROPERTIES LABELS "cpu" TIMEOUT 30)
strix_find_python_interpreter(QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME pair-state-probe-median COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/../tests/owners_probe_tests.py")
    set_tests_properties(pair-state-probe-median PROPERTIES LABELS "cpu" TIMEOUT 30)
endif()
