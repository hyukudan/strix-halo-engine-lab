# Static link order of the service adapters. A service target may be absent.
# Entries still describe installed commands and inspection-only builds.
strix_register_model_family(KEY inkling2 DESCRIPTIONS inkling2_mini INSPECTION_ONLY inkling2_small
    SERVICE strix_inkling2_mini_serve_engine ENGINE_KEY inkling2 ADAPTER strix::inkling2::serve_engine)
strix_register_model_family(KEY hy4_flash DESCRIPTIONS hy4_flash hy4_1_flash hy4_1_flash_int4
    SERVICE strix_hy4_session_service ADAPTER strix::hy4::serve)
strix_register_model_family(KEY ernie DESCRIPTIONS ernie_5_5_flash_preview
    SERVICE strix_ernie_session_service ADAPTER strix::ernie::serve_engine HIP_PRODUCTS strix-ernie-rank)
strix_register_model_family(KEY minimax DESCRIPTIONS minimax_m3_1_flash
    SERVICE strix_minimax_session_service ADAPTER strix::minimax::serve EXPECT MINIMAX)
strix_register_model_family(KEY gemma4 DESCRIPTIONS nemotron_3_5_bolt_e4b
    SERVICE strix_gemma4_session_service ADAPTER strix::gemma4::engine EXPECT GEMMA4)
strix_register_model_family(KEY deepseek41 DESCRIPTIONS deepseek_v4_1_flash deepseek_v4_1_flash_1214
    SERVICE strix_ds41_serve_entry ADAPTER strix::deepseek41 EXPECT DS41
    HIP_PRODUCTS strix-deepseek41-rank strix-deepseek41-prefill strix-deepseek41-prefix
        strix-deepseek41-batch strix-deepseek41-pipeline-front strix-deepseek41-dspark-rank strix-ds41-prefill-pair
    CUDA_PRODUCTS strix-cuda-ds41-decode strix-cuda-ds41-prefill strix-cuda-ds41-prefill-service
        strix-cuda-ds41-pipeline-front strix-cuda-ds41-multi-front)
strix_register_model_family(KEY glm5 DESCRIPTIONS glm_5_3_flash
    SERVICE strix_glm5_serve_entry ADAPTER strix::glm::serve EXPECT GLM5)
strix_register_model_family(KEY qwen DESCRIPTIONS qwen3_8_flash_next qwen4_35b_a3b
    SERVICE strix_qwen_hip_decode ADAPTER strix::qwen
    CUDA_PRODUCTS strix-cuda-qwen-prefill-service strix-cuda-qwen-serve-qwen4-35b strix-cuda-qwen-prefill-service-qwen4-35b)
# Description and isolated reference build only. No service or installed launcher.
strix_register_model_family(KEY nemochonk INSPECTION_ONLY nemochonk_flash_422b nemochonk_nano_95b)
strix_register_model_family(KEY muse_glimmer INSPECTION_ONLY muse_glimmer_15_30b)
strix_register_model_family(KEY glm_loop INSPECTION_ONLY glm_5_4)
# Dense serving remains a dedicated binary on each backend.
strix_register_model_family(KEY qwen35 DESCRIPTIONS qwen3_8_27b
    HIP_PRODUCTS strix-hip-qwen35-serve CUDA_PRODUCTS strix-cuda-qwen35-serve)

# Family, backend, support function, registry entry point, installed program.
# First eligible route wins. Serving in the shell forwards the registry ID.
strix_model_launch(qwen hip cli-generate apps/hip_decode_token_main.cpp strix-hip-decode-token)
strix_model_launch(qwen hip serve apps/hip_decode_token_main.cpp strix-hip-decode-token
    SERVE --http-serve HOST --http-bind PORT --http-port)
strix_model_launch(qwen cuda serve apps/cuda_qwen_serve_main.cu strix-cuda-qwen-serve
    MODEL --model HOST --bind PORT --port)
strix_model_launch(deepseek41 hip cli-generate apps/deepseek41_serve_main.cpp strix-deepseek41-serve PAIR ranked)
strix_model_launch(deepseek41 hip serve apps/deepseek41_serve_main.cpp strix-deepseek41-serve
    HOST --http-bind PORT --http-port PAIR ranked LEADER_PORT 8080)
strix_model_launch(deepseek41 cuda decode apps/cuda_ds41_replica.cu strix-cuda-ds41-replica RTX_ASSETS)
strix_model_launch(minimax hip pair/multi-node apps/minimax_rank_main.cpp strix-minimax-rank PAIR positional)
strix_model_launch(minimax hip serve apps/minimax_serve_main.cpp strix-minimax-serve HOST --bind PORT --port PAIR ranked)
strix_model_launch(glm5 hip pair/multi-node apps/glm_rank_main.cpp strix-glm5-rank PAIR world)
strix_model_launch(glm5 hip serve apps/glm_serve_main.cpp strix-glm5-serve HOST --host PORT --port PAIR world)
strix_model_launch(gemma4 hip cli-generate apps/gemma4_decode_main.cpp strix-gemma4-decode TEXT_PROMPT)
strix_model_launch(gemma4 hip serve apps/gemma4_serve_main.cpp strix-gemma4-serve HOST --bind PORT --port)
strix_model_launch(qwen35 hip cli-generate apps/hip_qwen35_decode_main.hip strix-hip-qwen35-decode MODEL --model)
strix_model_launch(qwen35 hip serve apps/hip_qwen35_serve_main.cpp strix-hip-qwen35-serve MODEL --model HOST --bind PORT --port)
strix_model_launch(qwen35 cuda cli-generate apps/cuda_qwen35_decode_main.cu strix-cuda-qwen35-decode MODEL --model)
strix_model_launch(qwen35 cuda serve apps/cuda_qwen35_serve_main.cpp strix-cuda-qwen35-serve MODEL --model HOST --bind PORT --port)
strix_model_launch(hy4_flash hip cli-generate apps/hy4_rank_main.cpp strix-hy4-rank PAIR_PLACEMENT)
strix_model_launch(hy4_flash hip serve apps/strix_serve_main.cpp strix-serve MODEL --asset HOST --bind PORT --port SHELL)
strix_model_launch(inkling2 hip cli-generate apps/inkling2_mini_hip.hip strix-inkling2-mini-hip TEXT_PROMPT)
strix_model_launch(inkling2 hip serve apps/strix_serve_main.cpp strix-serve MODEL --asset HOST --bind PORT --port SHELL)
strix_model_launch(inkling2 cuda cli-generate apps/inkling2_mini_cuda.cu strix-inkling2-mini-cuda TEXT_PROMPT)
strix_model_launch(inkling2 cuda serve apps/strix_serve_main.cpp strix-serve MODEL --asset HOST --bind PORT --port SHELL)
strix_model_launch(ernie hip serve apps/strix_serve_main.cpp strix-serve MODEL --asset HOST --bind PORT --port SHELL)
