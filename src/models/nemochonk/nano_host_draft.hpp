#pragma once

#include "nano_dflash_driver.hpp"
#include "strix/models/nemochonk/nano_draft_v2_forward.hpp"

#include <cstring>
#include <optional>

namespace strix::models::nemochonk {

// The graph consumes the proposal only. Keep host weights and all scratch
// alive across rounds, and rebuild recurrent state from committed taps.
class NanoHostDraft {
    std::optional<nano_dflash::DFlashRuntime> block;
    std::map<std::string, std::vector<float>> weights;
    std::optional<nano_draft_v2::Forward<>> gru;
    std::vector<float> work, state, logits;
    std::array<unsigned, 4> ids{};

public:
    static bool is_v2(const std::filesystem::path& path) {
        char prefix[12]{};
        std::ifstream in(path, std::ios::binary);
        return in.read(prefix, sizeof(prefix)) && std::memcmp(prefix, "NANODRFT\x02\0\0\0", 12) == 0;
    }

    NanoHostDraft(const std::filesystem::path& path, bool dflash, unsigned hidden, unsigned vocab) {
        if (dflash) {
            block.emplace(nano_dflash::DFlashRuntime::open(path));
            const auto v = block->view();
            if (v.k != 4 || v.taps != 3ull * hidden || v.vocab != vocab)
                throw std::invalid_argument("expected Nano K4 DFlash bundle");
            work.resize(nano_dflash::k4_workspace(v));
            return;
        }
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        in.exceptions(std::ios::failbit | std::ios::badbit);
        const auto size = static_cast<std::streamsize>(in.tellg());
        std::vector<char> bytes(static_cast<std::size_t>(size));
        in.seekg(0);
        in.read(bytes.data(), size);
        const auto h = nano_draft_v2::load(bytes);
        if (h.teacher_dim != hidden || h.vocab != vocab || h.format == nano_draft_v2::Format::fp8)
            throw std::invalid_argument("expected Nano FP16 or MXFP4 GRU V2 bundle");
        for (const auto& [name, t] : h.tensors)
            weights.emplace(name, nano_dflash::detail::decode(bytes, t, h.format));
        gru.emplace(nano_draft_v2::bind_weights(h, [&](const std::string& name) {
            return nano_draft_v2::Values(weights.at(name));
        }), hidden, vocab);
        work.resize(gru->scratch_size());
        state.resize(gru->state_size);
        logits.resize(vocab);
    }

    std::span<const unsigned> propose(std::span<const float> taps, unsigned previous,
                                      unsigned pending, unsigned k) {
        if (!k || k > ids.size()) throw std::invalid_argument("expected K in 1..4");
        if (block) {
            const auto v = block->view();
            if (taps.size() != v.taps ||
                !nano_dflash::draft_k4_fast(v, taps.data(), pending, work.data(), work.size(), ids.data()))
                throw std::runtime_error("DFlash proposal failed");
        } else {
            gru->initialize(taps, state, work);
            gru->step(previous, state, work, logits);
            for (unsigned i = 0; i < k; ++i) {
                gru->step(pending, state, work, logits);
                ids[i] = pending = static_cast<unsigned>(nano_draft_v2::argmax(logits));
            }
        }
        return {ids.data(), k};
    }
};

} // namespace strix::models::nemochonk
