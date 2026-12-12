#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::session {

// Extra identity for a complete prompt. The owning cache also binds model,
// adapters, arithmetic, rotary/KV layout and rank count (Identity). An empty
// scope denotes the owner's unlabelled requests, never a wildcard.
struct PromptLeafKey {
  std::string scope;
  std::string template_id;  // tokenizer and rendering
  std::string topology;     // ordered rank layout
  std::string producer;     // prefill and head plan, including the weight image
  std::uint64_t generation = 0;
  std::uint32_t vocabulary = 0;
  std::uint32_t route = 0;
  [[nodiscard]] bool known() const noexcept {
    return !template_id.empty() && !topology.empty() && !producer.empty() && generation && vocabulary;
  }
  bool operator==(const PromptLeafKey&) const = default;
};

// Only a complete native FP32 row in token-id order is admitted. No pick,
// post-policy scores, device scratch or deferred read can stand in for it.
class PromptLeaf final {
public:
  const PromptLeafKey key;
  const std::uint64_t frontier;
  const std::vector<std::uint32_t> tokens;  // binds the producer row before admission
  const std::vector<float> logits;

  [[nodiscard]] static std::shared_ptr<const PromptLeaf> seal(
      const PromptLeafKey& key, std::span<const std::uint32_t> prompt, std::span<const float> scores) {
    if (prompt.empty() || !key.known() || scores.size() != key.vocabulary ||
        !std::ranges::all_of(scores, [](float x) { return std::isfinite(x); })) return {};
    return std::shared_ptr<const PromptLeaf>(new PromptLeaf(key, prompt, scores));
  }

  [[nodiscard]] bool matches(const PromptLeafKey& expected, std::uint64_t rows) const noexcept {
    return rows == frontier && key == expected;
  }

  [[nodiscard]] std::uint64_t bytes() const noexcept {
    std::uint64_t n = sizeof(PromptLeaf) + 4 * sizeof(void*) + logits.capacity() * sizeof(float) +
                      tokens.capacity() * sizeof(std::uint32_t);
    for (const auto* s : {&key.scope, &key.template_id, &key.topology, &key.producer}) {
      if (s->capacity() >= UINT64_MAX - n) return UINT64_MAX;
      n += s->capacity() + 1U;
    }
    return n;
  }

private:
  PromptLeaf(const PromptLeafKey& k, std::span<const std::uint32_t> prompt, std::span<const float> scores)
      : key(k), frontier(prompt.size()), tokens(prompt.begin(), prompt.end()), logits(scores.begin(), scores.end()) {}
};

} // namespace strix::session
