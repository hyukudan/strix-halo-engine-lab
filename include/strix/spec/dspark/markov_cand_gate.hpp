#pragma once
// Admission of the DSpark candidate Markov chain, decided where the payload lives (backend-neutral, host and device).
//
// The candidate chain (src/spec/dspark/device/markov_cand_kernels.hpp) scores, per chained block row k, the payload's
// top-C head logits of both vocabulary halves plus the H members. The selection writes counts[k] = C, or kFallback when
// row k holds a nonfinite logit (or C does not fit the half). The chain is admitted only when every chained row of BOTH
// payloads has count C; otherwise the full Markov chain runs and gives the draft.
//
// Host form (incumbent): the counts are downloaded and the host waits on the stream in the middle of every draft (once
// per lane in a batched pass) before it launches either chain.
// Device form (opt-in): the chain kernels read the counts themselves and do nothing when the chain is not admitted; the
// counts reach the host with the draft's own reply (no extra wait). Only when the host then sees a refused chain does
// it run the full chain over the logits of that draft (still resident) and read the reply again. Admitted or not, the
// draft is the host form's draft bit for bit, so the form never changes a proposal, and the target verifies every
// drafted token as always.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MARKOV_GATE_HD __host__ __device__
#else
#define STRIX_MARKOV_GATE_HD
#endif

namespace strix::spec::dspark::markov_gate {

// Count of a refused row (markov_cand_kernels.hpp kFallback).
inline constexpr std::uint32_t kRefused = 0xffffffffU;

// Byte offset of the counts array in a payload of `rows` rows of C candidates (markov_cand_kernels.hpp Payload: ids
// [rows][C] u32, then counts [rows] u32, then scores, then the H values).
STRIX_MARKOV_GATE_HD constexpr std::uint64_t payload_counts_offset(std::uint32_t C, std::uint32_t rows) {
    return std::uint64_t{rows} * C * 4U;
}

// true when rows 0..chained-1 of both payloads hold exactly C candidates (the chain may run over them).
// own / peer: the payloads' counts arrays (at least `chained` words each). chained == 0 admits nothing to chain.
STRIX_MARKOV_GATE_HD inline bool admitted(const std::uint32_t* own, const std::uint32_t* peer, std::uint32_t chained,
                                          std::uint32_t C) {
    if (C == 0U || C == kRefused) return false;
    bool ok = true;
    for (std::uint32_t k = 0; k < chained; ++k) ok = ok && own[k] == C && peer[k] == C;
    return ok;
}

enum class Form : unsigned char { host, device };

[[nodiscard]] constexpr const char* name(Form f) noexcept { return f == Form::device ? "device" : "host"; }

// Switch value: unset or "" -> off (host form, the incumbent); "0" -> off; "1" -> device form requested.
// Anything else is refused at construction (never switched off silently). `unset` is the binding's default for an
// unset or empty value (a binding whose device receipt made the form its default passes true; "0" stays the off switch).
[[nodiscard]] inline bool parse_switch(const char* raw, std::string_view lever_name, bool unset = false) {
    if (raw == nullptr || raw[0] == '\0') return unset;
    const std::string_view v(raw);
    if (v == "0") return false;
    if (v == "1") return true;
    throw std::invalid_argument(std::string(lever_name) + " must be 0 or 1");
}

struct Resolution {
    Form form = Form::host;
    const char* reason = "off";
};
// The form one chain call takes. The device form needs the candidate chain itself and one rank: with two ranks
// (a cooperative split head) the full fallback exchanges one candidate per step with the peer, and the payload
// exchange already waits on the host, so that route keeps the host form.
[[nodiscard]] constexpr Resolution resolve(bool requested, bool candidate_chain, std::uint32_t world) noexcept {
    if (!requested) return {Form::host, "off"};
    if (!candidate_chain) return {Form::host, "full-chain"};
    if (world != 1U) return {Form::host, "split-head"};
    return {Form::device, "device"};
}

// Host waits the chain admission adds inside one draft call of `lanes` candidate-chain lanes (the reply's own wait at
// the end of the call is common to both forms and not counted).
[[nodiscard]] constexpr std::uint32_t admission_waits(Form f, std::uint32_t lanes) noexcept {
    return f == Form::device ? 0U : lanes;
}

}  // namespace strix::spec::dspark::markov_gate
