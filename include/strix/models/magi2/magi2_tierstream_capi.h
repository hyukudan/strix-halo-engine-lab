#pragma once
#include <stdint.h>
#include <stddef.h>

#ifndef _WIN32
#define MAGI2_API
#elif defined(MAGI2_BUILD_DLL)
#define MAGI2_API __declspec(dllexport)
#else
#define MAGI2_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct magi2_stream magi2_stream;
typedef struct magi2_budget {
    uint64_t free_vram, free_ram, workspace, host_reserve, pinned_limit;
    uint64_t top_k, ssd_misses;
} magi2_budget;

// Windows x64, single caller per handle. All memory quantities are bytes.
// Optional UTF-16 safetensors index path. NULL on allocation or index failure.
MAGI2_API magi2_stream* magi2_create(const wchar_t* index_path);
// Synthetic projection shapes for CPU planning only. Zero means success.
// A failed plan clears previous stats.
MAGI2_API int magi2_plan(magi2_stream* stream, const magi2_budget* budget);
// Borrowed JSON until next plan or destroy. NULL without a valid plan.
MAGI2_API const char* magi2_stats(const magi2_stream* stream);
MAGI2_API void magi2_destroy(magi2_stream* stream);

#ifdef __cplusplus
}
#endif
#undef MAGI2_API
