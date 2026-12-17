#pragma once
#ifdef STRIX_HAVE_TIERSTREAM_HIP
#include "strix/hip_ds41_prefill.hpp"
#include "strix/spec/expert_window.hpp"
#include <filesystem>
#include <memory>

namespace strix::deepseek41 {
// One context per target. Prefill borrows the target's slot arena.
class HipTierSite {
public:
    explicit HipTierSite(const std::filesystem::path& descriptor);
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
