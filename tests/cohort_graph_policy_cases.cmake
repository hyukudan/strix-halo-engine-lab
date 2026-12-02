cmake_minimum_required(VERSION 3.24)

# Keep the host contract runnable without the benchmark kit. An optional file
# lets a runner test the exact OFF environment being used for a measurement.
set(record_off
    STRIX_SERVE_ASYNC_DECODE=0
    STRIX_PAGED_ATTN_METADATA=0
    STRIX_INKLING_MIXED_PROGRAM=0
    STRIX_SERVE_WIDE_ROWS=0
    STRIX_SERVE_UNIFIED_TOKEN_BUDGET=0
    STRIX_SERVE_BATCH_SAMPLED_WINDOWS=0
    STRIX_DFLASH_BATCH_PROPOSALS=0
    STRIX_SERVE_DYNAMIC_DRAFT_DEPTH=0
    STRIX_SERVE_RESIDENT_TAIL_OVERLAP=0
    STRIX_SERVE_STREAM_OVERLAP=0
    STRIX_SERVE_ADAPTIVE_PREFILL=0
    STRIX_SERVE_SPECULATIVE_LOOKAHEAD=0
    STRIX_SERVE_KV_PREEMPTION=0
    STRIX_SERVE_RESIDENT_ROUND_INPUTS=0
    STRIX_MOE_GROUPED_DECODE=0
    STRIX_SERVE_MIXED_PROMPT_ADMISSION=0
    STRIX_COHORT_WIDTHS=exact)
if(DEFINED STRIX_RECORD_OFF_FILE)
    file(READ "${STRIX_RECORD_OFF_FILE}" off_contents)
    string(REGEX MATCHALL "STRIX_[A-Z0-9_]+=[a-z0-9]+" record_off "${off_contents}")
    if(NOT record_off)
        message(FATAL_ERROR "No OFF assignments in ${STRIX_RECORD_OFF_FILE}")
    endif()
endif()

set(unset_options)
foreach(assignment IN LISTS record_off)
    string(REGEX REPLACE "=.*$" "" name "${assignment}")
    list(APPEND unset_options "--unset=${name}")
endforeach()
foreach(name STRIX_COHORT_GRAPHS STRIX_COHORT_WIDTHS STRIX_COHORT_GRAPH_OUTPUT STRIX_SERVE_FORWARD_GRAPHS
             STRIX_DFLASH_GRAPH STRIX_HY4_WIDTH_GRAPHS STRIX_INKLING_MIXED_PROGRAM
             STRIX_DECODE_STEP_REPLAY STRIX_DSPARK_GRAPH STRIX_RESIDENT_PAGED_GRAPH STRIX_HIP_FULL_STEP_GRAPH
             STRIX_HIP_RUN_AHEAD STRIX_SERVE_DECODE_ADVANCE)
    list(APPEND unset_options "--unset=${name}")
endforeach()

function(check_policy name width graphs cohort mixed dflash hy4)
    set(output off)
    if("STRIX_COHORT_GRAPH_OUTPUT=1" IN_LIST ARGN)
        set(output on)
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${unset_options} ${ARGN} --
        "${STRIX_COHORT_GRAPH_TEST}" "${width}" "${graphs}" "${cohort}" "${mixed}" "${dflash}" "${hy4}" "${output}"
        RESULT_VARIABLE status ERROR_VARIABLE error)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "${name}: ${error}")
    endif()
endfunction()

check_policy(default auto on on on on on)
check_policy(forward-off exact off on off off off STRIX_SERVE_FORWARD_GRAPHS=0)
check_policy(cohort-off auto on off on on on STRIX_COHORT_GRAPHS=0)
check_policy(capture-output exact on on on on on STRIX_COHORT_GRAPH_OUTPUT=1)
check_policy(explicit-auto auto on on on on on STRIX_COHORT_WIDTHS=auto)
check_policy(explicit-auto-forward-off exact off on off off off
    STRIX_COHORT_WIDTHS=auto STRIX_SERVE_FORWARD_GRAPHS=0)
check_policy(explicit-classes classes on on on on on STRIX_COHORT_WIDTHS=classes)
check_policy(legacy-opt-ins exact off on on on on STRIX_SERVE_FORWARD_GRAPHS=0
    STRIX_INKLING_MIXED_PROGRAM=1 STRIX_DFLASH_GRAPH=1 STRIX_HY4_WIDTH_GRAPHS=1)
check_policy(explicit-width classes off on off off off STRIX_SERVE_FORWARD_GRAPHS=0 STRIX_COHORT_WIDTHS=classes)

foreach(assignment IN LISTS record_off)
    set(graphs on)
    set(mixed on)
    set(dflash on)
    set(hy4 on)
    if(assignment STREQUAL "STRIX_SERVE_FORWARD_GRAPHS=0")
        set(graphs off)
        set(dflash off)
        set(hy4 off)
        set(mixed off)
    elseif(assignment STREQUAL "STRIX_INKLING_MIXED_PROGRAM=0")
        set(mixed off)
    endif()
    check_policy("${assignment}" exact "${graphs}" on "${mixed}" "${dflash}" "${hy4}"
        STRIX_COHORT_WIDTHS=exact "${assignment}")
endforeach()
check_policy(record-off exact on on off on on ${record_off} STRIX_SERVE_FORWARD_GRAPHS=1)
check_policy(record-off-plus-forward-off exact off on off off off ${record_off} STRIX_SERVE_FORWARD_GRAPHS=0)

function(check_hip_resident name step forced unsupported dspark paged advance)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${unset_options} ${ARGN} --
        "${STRIX_COHORT_GRAPH_TEST}" hip-resident "${step}" "${forced}" "${unsupported}" "${dspark}" "${paged}" "${advance}"
        RESULT_VARIABLE status ERROR_VARIABLE error)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "${name}: ${error}")
    endif()
endfunction()

check_hip_resident(hip-default on on off on on on)
check_hip_resident(hip-ahead-on on on off on on on STRIX_HIP_RUN_AHEAD=1)
check_hip_resident(hip-ahead-off on on off on on off STRIX_HIP_RUN_AHEAD=0)
check_hip_resident(hip-advance-off on on off on on off STRIX_HIP_RUN_AHEAD=1 STRIX_SERVE_DECODE_ADVANCE=0)
check_hip_resident(hip-forward-off off on off off off on STRIX_SERVE_FORWARD_GRAPHS=0)
check_hip_resident(hip-step-off off off off on off on STRIX_HIP_RUN_AHEAD=1 STRIX_DECODE_STEP_REPLAY=0)
check_hip_resident(hip-dspark-off on on off off on on STRIX_DSPARK_GRAPH=0)
check_hip_resident(hip-paged-off on on off on off on STRIX_RESIDENT_PAGED_GRAPH=0)
check_hip_resident(hip-legacy-opt-in on on on on on on
    STRIX_SERVE_FORWARD_GRAPHS=0 STRIX_DECODE_STEP_REPLAY=1 STRIX_DSPARK_GRAPH=1)

function(check_hip_full_step name expected)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${unset_options} ${ARGN} --
        "${STRIX_COHORT_GRAPH_TEST}" hip-full-step "${expected}"
        RESULT_VARIABLE status ERROR_VARIABLE error)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "${name}: ${error}")
    endif()
endfunction()

check_hip_full_step(hip-full-step-default off)
check_hip_full_step(hip-full-step-on on STRIX_HIP_FULL_STEP_GRAPH=1)
check_hip_full_step(hip-full-step-off off STRIX_HIP_FULL_STEP_GRAPH=0)
check_hip_full_step(hip-full-step-forward-off off STRIX_SERVE_FORWARD_GRAPHS=0 STRIX_HIP_FULL_STEP_GRAPH=1)
