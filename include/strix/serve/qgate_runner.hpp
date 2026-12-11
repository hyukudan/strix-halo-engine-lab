#pragma once

// In-process multi-prompt runner of the optional-quality Q-gate (tools/strix-gate/q_gate.py), on the shared serial
// runner: the model loads once, every prompt of a JSONL file runs under the four paired arms (Ref, Cand, Null-Rand,
// Null-Pass0) and the runner writes the per-row evidence q_gate consumes. One body for every engine: an engine binds
// only its lever (SerialGenerationFamily::quality_lever) and, optionally, SerialGenerationDecoder::rewind.
//
// Prompts file (one JSON object per line):
//   {"case": "ID", "kind": "task",   ("text": "..." | "messages": {...} | "prompt": [ids]), "generate": N}
//   {"case": "ID", "kind": "window", "context": [ids], "labels": [ids]}
// A task runs free greedy decode (plain serial steps, no speculation) to EOS or `generate` tokens. A window is
// teacher-forced: context, then label i is fed after row i is captured (row i scores label i).
//
// Outputs (DIR/tasks.jsonl, DIR/tokens.jsonl, q_gate's --tasks / --tokens): rows with case, input_sha256 (SHA-256 of
// the little-endian u32 task ids or the v2 window key binding context and labels), setup_sha256 (--qgate-setup), warm, order and
// arms{Ref, Cand, Null-Rand, Null-Pass0}. Task arms: config_sha256, tokens, wall_ms_to_answer, think_end_token (when
// --qgate-think-end is given and seen), ids, text, triggered. `correct` is left to the task scorer. Window arms:
// config_sha256, triggered, logits_sha256, top1, nll.
//
// Null-Rand uses q_gate.random_positions(case, N, K, seed) over Cand's N emitted rows and K triggers of the same case,
// so Cand always runs before Null-Rand (the order rotation keeps that).
//
// MoE routes (--qgate-routes DIR, q_gate --routes): for every window with Cand triggers, one more teacher-forced pass
// probes, at each Cand-triggered row i and for each arm, the arm's emitted id of row i as a one-row scored window
// (discarded: the committed state is the labels'), with the router recorded to DIR/<case>.<arm>.routes
// (strix-route-file/v1). Every arm's file has the same calls (same positions), as gate_v2.route_flips needs. Needs a
// decoder with SerialGenerationDecoder::set_route_tap and scored windows.

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

class SerialGenerationDecoder;

enum class QualityArm : std::uint8_t { ref, cand, null_rand, null_pass0 };
inline constexpr std::array<std::string_view, 4> kQualityArmNames{"Ref", "Cand", "Null-Rand", "Null-Pass0"};
[[nodiscard]] constexpr std::string_view quality_arm_name(QualityArm arm) {
    return kQualityArmNames[static_cast<std::size_t>(arm)];
}

struct QualityStep {
    QualityArm arm{};
    std::string_view case_id;
    std::uint64_t index = 0;      // emitted row of this request (0 = the prefill row)
    std::uint64_t position = 0;   // stream position of the emitted token (prompt tokens + index)
    std::optional<bool> forced;   // Null-Rand: the seeded selection (the lever must act exactly there); else nullopt
    std::uint64_t positions = UINT64_MAX;  // this request's capacity, even when the load serves longer requests
};

struct QualityOutcome {
    bool triggered = false;
    std::optional<std::uint32_t> token;  // required when triggered: the arm's emitted id
};

// The engine's optional quality lever (SCL, looped depth, ...). Ref never calls step (plain serial decode). The lever
// may rewrite `row` (the emitted logit vector) when it triggers; it must leave the decoder's committed state as the
// plain step left it (scratch rows discarded). Null-Pass0 runs the structural pass and reports no trigger.
class QualityLever {
public:
    virtual ~QualityLever() = default;
    // The resolved configuration of `arm` (hashed into config_sha256).
    [[nodiscard]] virtual std::string describe(QualityArm arm) const = 0;
    virtual void begin(QualityArm, std::string_view /*case_id*/) {}
    virtual QualityOutcome step(SerialGenerationDecoder& decoder, const QualityStep& step, std::span<float> row,
                                std::uint32_t pick) = 0;
};

// CLI first, then the environment (STRIX_QGATE, STRIX_QGATE_OUT, STRIX_QGATE_SEED, STRIX_QGATE_SETUP,
// STRIX_QGATE_WARMUP, STRIX_QGATE_THINK_END).
struct QgateOptions {
    std::string prompts, out_dir, setup_sha256;
    bool dry = false;    // --qgate-dry: render and hash the prompts only (DIR/inputs.jsonl), no model load
    std::string routes;  // --qgate-routes DIR: per-arm MoE route probes of the window rows (q_gate --routes)
    std::uint32_t seed = 0, warmup = 1;
    std::optional<std::uint32_t> think_end;
    [[nodiscard]] bool on() const { return !prompts.empty(); }
};
struct QgateCli {
    std::string_view prompts, out_dir, setup_sha256, seed, warmup, think_end, routes, dry;
};
[[nodiscard]] QgateOptions resolve_qgate_options(const QgateCli& cli);

// q_gate.random_positions: the `count` positions of [0, size) with the smallest SHA-256("seed:case:i") (ties by i),
// sorted ascending.
[[nodiscard]] std::vector<std::uint32_t> qgate_random_positions(std::string_view case_id, std::uint32_t size,
                                                                std::uint32_t count, std::uint32_t seed);
[[nodiscard]] std::string qgate_ids_sha256(std::span<const std::uint32_t> ids);
[[nodiscard]] std::string qgate_row_sha256(std::span<const float> row);
// -log softmax(row)[label] in double.
[[nodiscard]] double qgate_row_nll(std::span<const float> row, std::uint32_t label);
// Measurement order of prompt `n` (rotations with Cand before Null-Rand).
[[nodiscard]] std::array<QualityArm, 4> qgate_order(std::size_t n);

}  // namespace strix::serve
