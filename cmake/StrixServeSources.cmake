include_guard(GLOBAL)

# The HTTP surface common to the main and standalone libraries. Session
# owners, extra dialects and backend handoff dependencies stay with the
# respective targets so neither build inherits the other's compile flags.
function(strix_serve_frontend_sources out)
    get_filename_component(dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/serve" ABSOLUTE)
    set(sources
        json_constraint.cpp constraint_selection.cpp bpe_tokenizer.cpp token_memo.cpp
        chat_template.cpp deepseek_chat.cpp thinking_loop_guard.cpp repetition_guard.cpp http_server.cpp
        engine.cpp skeleton_plan.cpp skeleton_orchestrator.cpp remote_planner.cpp api.cpp ollama.cpp deployment.cpp request_fields.cpp health.cpp media.cpp)
    list(TRANSFORM sources PREPEND "${dir}/")
    set(${out} "${sources}" PARENT_SCOPE)
endfunction()
