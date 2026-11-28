# GLM served through the shared multi-request decoder (strix-glm5-serve --cohort, src/glm/serve/glm_cohort_decoder.hpp):
# the serve binary binds the shared HTTP session owner of the cohort.
if(TARGET strix-glm5-serve AND TARGET strix_cohort_session)
    target_link_libraries(strix-glm5-serve PRIVATE strix_cohort_session)
endif()
