#pragma once
#include "strix/serve/json.hpp"
#include <limits>

namespace strix::deepseek41 {
struct NativeExpertSlice {
    unsigned world, rank, first, count;

    void validate() const {
        if ((world != 1 && world != 2) || rank >= world || count != 384 / world || first != rank * count)
            throw std::invalid_argument("invalid native expert partition");
    }

    // The global descriptor has already passed TierStream validation. Keep
    // the original source and physical stride, including any file padding.
    void slice_layer(serve::Json& bank) const {
        if (world == 1) return;
        bank.set("n_units", static_cast<int>(count));
        for (auto& [key, value] : bank.as_object()) {
            if (key == "parts") {
                auto& part = value.as_array().at(0);
                const auto offset = part.find("offset")->as_int();
                const auto stride = part.find("stride") ? part.find("stride")->as_int() : part.find("bytes")->as_int();
                if (offset < 0 || stride <= 0 || first > (std::numeric_limits<std::int64_t>::max() - offset) / stride)
                    throw std::invalid_argument("native expert offset overflow");
                part.set("offset", offset + first * stride);
            } else if ((key == "hash" || key == "benefit") && value.size()) {
                const auto& entries = value.as_array();
                if (entries.size() != 384) throw std::invalid_argument("invalid native expert metadata");
                value = serve::Json::Array(entries.begin() + first, entries.begin() + first + count);
            } else if (key == "router" && value.find("rows") && value.find("rows")->as_int()) {
                value.set("rows", static_cast<int>(count));
            }
        }
    }
};
}

#ifdef STRIX_HAVE_TIERSTREAM_HIP
#include "strix/hip_ds41_prefill.hpp"
#include "strix/spec/expert_window.hpp"
#include <filesystem>
#include <memory>

namespace strix::deepseek41 {
// One context per target. Prefill borrows the target's slot arena.
class HipTierSite {
public:
    HipTierSite(const std::filesystem::path& descriptor, NativeExpertSlice slice);
    ~HipTierSite();
    ds41::PrefillMoeWeights weights(unsigned layer, float limit) const;
    void decode(unsigned layer, const std::uint32_t* ids, unsigned rows,
                ds41::GateUpView gate, ds41::RoutesProductView down, void* stream);
    void hold(unsigned layer);
    void advance(unsigned layer, unsigned end, void* stream);
    spec::ExpertWindow price() const;
    const std::string& identity() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};
}
#endif
