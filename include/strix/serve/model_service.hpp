#pragma once

#include "strix/serve/run.hpp"

#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::serve {

// Bind a family's typed host preparation to the existing shell. Labels and
// option names are literals. Each selection owns its immutable preparation
// through inspection, early exit and construction. No device is opened here.
template<class State>
struct ModelServiceBinding {
    std::string_view label, asset_option;

    [[nodiscard]] const State& prepared(const ServiceSelection& selection) const {
        const auto* p = dynamic_cast<const Record*>(selection.preparation.get());
        if (!p || p->label != label)
            throw std::invalid_argument(std::string(label) + " service has not passed validation");
        return p->state;
    }

    template<class Prepare>
    [[nodiscard]] ServiceFactory factory(Prepare prepare) const {
        ServiceFactory f;
        f.asset_option = asset_option;
        f.validate = [name = label, prepare = std::move(prepare)](const ServiceSelection& selection) {
            selection.preparation.reset();
            auto record = std::make_shared<Record>();
            record->label = name;
            prepare(selection, record->state);
            selection.preparation = std::move(record);
        };
        return f;
    }

    // Standard host-only --help, --print-effective-config and --family-inspect
    // for adapters whose options expose these flags. Other adapters keep
    // their own inspection hooks (for example a scoped native setup).
    template<class Prepare, class Describe>
    [[nodiscard]] ServiceFactory factory(Prepare prepare, const char* (*usage)(), Describe describe) const {
        auto f = factory(std::move(prepare));
        f.early_exit = [binding = *this, usage, describe](const ServiceSelection& s, std::ostream& out)
                -> std::optional<int> {
            const auto& p = binding.prepared(s);
            if (p.options.help) { out << usage(); return 0; }
            if (!p.options.print_effective_config) return std::nullopt;
            out << describe(p).dump() << '\n';
            return 0;
        };
        f.inspect = [binding = *this, describe](const ServiceSelection& s, std::ostream& out) {
            const auto& p = binding.prepared(s);
            out << s.model.id << '\t' << s.model.name << '\t' << s.model.description << '\n'
                << describe(p).dump() << '\n';
        };
        return f;
    }

private:
    struct Record final : ServicePreparation {
        std::string_view label;
        State state{};
    };
};

} // namespace strix::serve
