#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::magi2 {

// Declaration order is the only legal sequence. T2V visits both reference
// stages as no-ops, retaining just the existing conditioning and workspace.
enum class Stage {
    Uninitialized,
    TextEncode,
    FreeTextEncoder,
    OptionalRefEncode,
    FreeRefEncoders,
    LoadDiT,
    Denoise,
    ReleaseDiTForDecode,
    DecodeVideo,
    DecodeAudio,
    Complete
};

class StagedLifecycle {
public:
    explicit StagedLifecycle(std::uint64_t budget_bytes) : budget_(budget_bytes) {}

    Stage stage() const { return stage_; }
    std::uint64_t committed_bytes() const { return committed_; }
    std::uint64_t peak_committed_bytes() const { return peak_; }

    // Supply all bytes still live after confirmed releases, including host
    // allocations, plus the new stage's allocations and transient workspace.
    // Moving a buffer to CPU memory does not count as a release on UMA.
    void transition(Stage next, std::uint64_t retained_bytes, std::uint64_t additional_bytes) {
        if (stage_ == Stage::Complete || static_cast<int>(next) != static_cast<int>(stage_) + 1)
            throw std::logic_error("Invalid MAGI-2 stage transition");
        if (retained_bytes > budget_ || additional_bytes > budget_ - retained_bytes)
            throw std::runtime_error("MAGI-2 UMA budget exceeded");

        committed_ = retained_bytes + additional_bytes;
        if (committed_ > peak_)
            peak_ = committed_;
        stage_ = next;
    }

private:
    std::uint64_t budget_;
    std::uint64_t committed_{};
    std::uint64_t peak_{};
    Stage stage_{Stage::Uninitialized};
};

} // namespace strix::magi2
