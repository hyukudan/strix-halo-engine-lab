#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::h3::levers::sparse {

class ForwardState {
public:
    template<class Clear>
    void begin_run(Clear clear) {
        clear();
        call_ = 0;
        active_ = false;
    }

    void begin_forward() {
        if (active_) throw std::logic_error("h3 sparse: begin_forward twice");
        active_ = true;
    }

    template<class Validate>
    void end_forward(bool reused, bool has_reports, Validate validate) {
        if (!active_) throw std::logic_error("h3 sparse: end_forward without begin_forward");
        // On failure keep the forward open until begin_run clears the error word.
        if (!reused || has_reports) validate();
        if (!reused) ++call_;
        active_ = false;
    }

    bool active() const { return active_; }
    std::uint32_t model_call() const { return call_; }

private:
    std::uint32_t call_ = 0;
    bool active_ = false;
};

}  // namespace strix::h3::levers::sparse
