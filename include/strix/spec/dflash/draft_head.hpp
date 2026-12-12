#pragma once
// A vocabulary head the block drafter scores its proposal rows through, owned outside the drafter: the target's own
// head in another resident image (for example the rot-lut matrix bound for output.weight,
// strix/hip_rot_lut_draft_head.hpp). A target adapter that holds one (PostMixDrafterBinding::head) has every proposal
// row scored here instead of the stored head it would read in place.
//
// The head only proposes: the target verifier decides every emitted id, so the image a pass is scored through never
// changes an output id. It does change the drafter's logits (an image is its own numerical identity; identity()
// names it in the binding record).
//
// The interface carries no device type, so the drafter does not depend on the unit that launches an image. Calls
// enqueue on `stream` (a native device stream, nullptr: the default stream) and return without waiting, unless a
// method says otherwise. Pointers are device memory.
//
// Shortlist passes (strix/spec/dflash/shortlist_head.hpp) score a row window [0, static_rows) and a packed tail image
// of single head rows (the control ids, then the hot-rare slots): the head keeps that image, the adapter keeps the
// slot -> id map and places the scores in the logit plane.
// Host only. Home: shared (strix::spec::dflash).
#include <cstdint>
#include <string_view>

namespace strix::spec::dflash {

class DraftHead {
public:
    virtual ~DraftHead() = default;
    // Versioned name of the image and its evaluation, for records.
    [[nodiscard]] virtual std::string_view identity() const noexcept = 0;
    // The head's shape: rows() ids of width() values.
    [[nodiscard]] virtual std::uint32_t rows() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t width() const noexcept = 0;
    // Hidden rows one call scores (a larger pass is split by the caller).
    [[nodiscard]] virtual unsigned max_rows() const noexcept = 0;
    // out[r * rows + i] = logit of hidden row r (hidden[r * width()]) against head row first + i, for r < count and
    // i < rows; [first, first + rows) inside the head.
    virtual void score(const float* hidden, unsigned count, std::uint32_t first, std::uint32_t rows, float* out,
                       void* stream) = 0;
    // The packed tail image of `tail_rows` head rows, every row empty. False: this head keeps no tail image (it
    // serves full passes only). May wait for the stream.
    [[nodiscard]] virtual bool reserve_tail(std::uint32_t tail_rows, void* stream) = 0;
    // Tail row `tail_row` becomes the head row of id `head_row`.
    virtual void set_tail_row(std::uint32_t tail_row, std::uint32_t head_row, void* stream) = 0;
    // out[r * tail_rows + t] = logit of hidden row r against tail row t (an empty row scores an unspecified finite
    // or non-finite value the caller never reads).
    virtual void score_tail(const float* hidden, unsigned count, float* out, void* stream) = 0;
    // Both planes consume the same rows on the same stream. A head with an input transform
    // can keep that transform local to this call. Other images retain their individual calls.
    virtual void score_shortlist(const float* hidden, unsigned count, std::uint32_t static_rows,
                                 float* fixed, float* tail, void* stream) {
        score(hidden, count, 0U, static_rows, fixed, stream);
        score_tail(hidden, count, tail, stream);
    }
};

}  // namespace strix::spec::dflash
