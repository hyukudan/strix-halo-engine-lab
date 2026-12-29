#pragma once
#include <hip/hip_runtime.h>
#include "attn_core/split_decode.hpp"

namespace strix::hip::core {
namespace attn_splitkv = ::strix::attn_core::split_decode;
}
