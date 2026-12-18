#pragma once
#include "strix/serve/engine.hpp"
#include <filesystem>
#include <algorithm>
#include <vector>
#include "strix/dist/transport.hpp"

namespace strix::dist { class DeviceExchange; }
namespace strix::models::muse_glimmer {
struct ReferenceCache {
    unsigned width = 256;
    std::vector<float> keys,values;
    // Journal overwritten ring slots for a single speculative block.
    std::vector<float> old_keys,old_values;
    void prepare(unsigned window, unsigned end, unsigned rows) {
        keys.resize((window?window:end)*std::size_t{width});
        values.resize(keys.size());
        if (window) {
            old_keys.resize(rows*width);
            old_values.resize(rows*width);
            for (unsigned r=0; r<rows; ++r) {
                unsigned slot = (end-rows+r)%window*width;
                std::copy_n(keys.data()+slot,width,old_keys.data()+r*width);
                std::copy_n(values.data()+slot,width,old_values.data()+r*width);
            }
        }
    }
    void rollback(unsigned window, unsigned start, unsigned kept, unsigned rows) {
        if (!window) {
            keys.resize((start+kept)*std::size_t{width});
            values.resize(keys.size());
        } else for (unsigned r=kept; r<rows; ++r) {
            unsigned slot = (start+r)%window*width;
            std::copy_n(old_keys.data()+r*width,width,keys.data()+slot);
            std::copy_n(old_values.data()+r*width,width,values.data()+slot);
        }
    }
};

std::unique_ptr<serve::GenerationEngine> reference_engine(const std::filesystem::path& target,
                                                         const std::filesystem::path& draft,
                                                         dist::Transport* peer = nullptr, unsigned rank = 0, bool device_target = false,
                                                         dist::DeviceExchange* direct = nullptr);
std::unique_ptr<serve::GenerationEngine> reference_slot(serve::GenerationEngine& engine);
void run_peer(serve::GenerationEngine& engine);
}
