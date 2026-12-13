#pragma once

#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif

#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
