#pragma once
#include "strix/head_argmax.hpp"
#include <span>

namespace strix {
// One scored row. Supply one Pick2 per partial block and a device-visible
// compact reply. The caller retains all three views until stream completion.
void enqueue_hip_greedy_top2(std::span<const float> logits, std::span<head_argmax::Pick2> partials,
                             head_argmax::CompactPick2* device_reply, void* stream);
} // namespace strix
