#pragma once

#include "strix/model_description.hpp"
#include "strix/pair/partition.hpp"

#include <optional>

namespace strix::pair::partition {

// Geometry and numerical traits are model data. Weight sizes come from the selected tensor table.
[[nodiscard]] inline std::optional<Spec> declared_spec(const model_description::ModelDescription& description) {
    const auto* section = description.find("multi_device.partition");
    if (!section) return {};
    const auto* fields = std::get_if<model_description::Value::Table>(&section->data);
    if (!fields) throw std::invalid_argument("multi_device.partition must be a table");
    Spec spec;
    constexpr std::pair<std::string_view, std::uint32_t Spec::*> counts[] = {
        {"layers", &Spec::layers}, {"width", &Spec::width}, {"mixer_units", &Spec::mixer_units},
        {"dense_units", &Spec::dense_units}, {"experts", &Spec::experts}, {"top_k", &Spec::top_k},
        {"vocab_units", &Spec::vocab_units}, {"reduce_reference_world", &Spec::reduce_reference_world},
        {"prefill_chunk_rows", &Spec::prefill_chunk_rows},
    };
    constexpr std::pair<std::string_view, double Spec::*> numbers[] = {
        {"state_bytes_per_context_row", &Spec::state_bytes_per_context_row}, {"state_fixed_bytes", &Spec::state_fixed_bytes},
        {"join_bytes_per_row", &Spec::join_bytes_per_row}, {"seam_bytes_per_row", &Spec::seam_bytes_per_row},
        {"seam_fixed_bytes", &Spec::seam_fixed_bytes},
        {"state_bytes_per_row", &Spec::state_bytes_per_row}, {"mixer_ms_per_row", &Spec::mixer_ms_per_row},
        {"ffn_ms_per_row", &Spec::ffn_ms_per_row}, {"fixed_ms_per_layer", &Spec::fixed_ms_per_layer}, {"draft_ms", &Spec::draft_ms},
    };
    constexpr std::pair<std::string_view, bool Spec::*> flags[] = {
        {"drafter", &Spec::drafter}, {"rows_invariant", &Spec::rows_invariant}, {"keys_state_invariant", &Spec::keys_state_invariant},
        {"native_visits", &Spec::native_visits}, {"resident_experts", &Spec::resident_experts},
    };
    // seam_state_*: parallel columns, one entry per live-in state (split::SeamState); producer and last_reader are
    // required together, the byte columns default to 0
    constexpr std::string_view seam_columns[] = {"seam_state_producer", "seam_state_last_reader", "seam_state_bytes_per_row",
                                                 "seam_state_bytes_per_context_row", "seam_state_fixed_bytes"};
    std::vector<double> seam[std::size(seam_columns)];
    bool seam_given[std::size(seam_columns)] = {};
    for (const auto& [key, field] : *fields) {
        const auto bad = [&](std::string_view reason) {
            throw std::invalid_argument("multi_device.partition." + key + ": " + std::string(reason));
        };
        if (const auto column = std::ranges::find(seam_columns, key); column != std::end(seam_columns)) {
            const auto at = static_cast<std::size_t>(column - std::begin(seam_columns));
            const auto* items = std::get_if<model_description::Value::Array>(&field.data);
            if (!items) bad("expected an array");
            for (const auto& item : *items) {
                double value = -1;
                if (const auto* real = std::get_if<double>(&item.data)) value = *real;
                else if (const auto* integer = std::get_if<std::int64_t>(&item.data)) value = static_cast<double>(*integer);
                if (!std::isfinite(value) || value < 0) bad("expected finite nonnegative numbers");
                if (at < 2U && (value != std::floor(value) || value > std::numeric_limits<std::uint32_t>::max())) bad("expected layer numbers");
                seam[at].push_back(value);
            }
            seam_given[at] = true;
            continue;
        }
        const auto count = std::ranges::find(counts, key, [](const auto& entry) { return entry.first; });
        if (count != std::end(counts)) {
            const auto* value = std::get_if<std::int64_t>(&field.data);
            if (!value || *value < 0 || *value > std::numeric_limits<std::uint32_t>::max()) bad("invalid unsigned integer");
            spec.*(count->second) = static_cast<std::uint32_t>(*value);
            continue;
        }
        const auto number = std::ranges::find(numbers, key, [](const auto& entry) { return entry.first; });
        if (number != std::end(numbers)) {
            double value = -1;
            if (const auto* real = std::get_if<double>(&field.data)) value = *real;
            else if (const auto* integer = std::get_if<std::int64_t>(&field.data)) value = static_cast<double>(*integer);
            if (!std::isfinite(value) || value < 0) bad("expected finite nonnegative number");
            spec.*(number->second) = value;
            continue;
        }
        const auto flag = std::ranges::find(flags, key, [](const auto& entry) { return entry.first; });
        if (flag != std::end(flags)) {
            const auto* value = std::get_if<bool>(&field.data);
            if (!value) bad("expected boolean");
            spec.*(flag->second) = *value;
            continue;
        }
        if (key == "tensor_prefix" || key == "head_prefix") {
            const auto* value = std::get_if<std::string>(&field.data);
            if (!value || value->empty()) bad("expected a nonempty tensor name prefix");
            (key == "tensor_prefix" ? spec.tensor_prefix : spec.head_prefix) = *value;
            continue;
        }
        if (key == "join" || key == "expert_join") {
            const auto* value = std::get_if<std::string>(&field.data);
            if (!value) bad("expected a join name");
            auto& join = key == "join" ? spec.join : spec.expert_join;
            if (*value == "reduce") join = split::Join::reduce;
            else if (key == "join" && *value == "gather") join = split::Join::gather;
            else if (key == "expert_join" && *value == "slots") join = split::Join::slots;
            else bad("unknown join");
            continue;
        }
        bad("unknown field (weight sizes come from the tensor table)");
    }
    if (seam_given[0] != seam_given[1] || seam[0].size() != seam[1].size())
        throw std::invalid_argument("multi_device.partition: seam_state_producer and seam_state_last_reader go together, one entry each");
    for (std::size_t column = 2; column < std::size(seam_columns); ++column) {
        if (seam_given[column] && seam[column].size() != seam[0].size())
            throw std::invalid_argument("multi_device.partition." + std::string(seam_columns[column]) + ": one entry per seam state");
        seam[column].resize(seam[0].size(), 0.0);
    }
    for (std::size_t i = 0; i < seam[0].size(); ++i) {
        split::SeamState state{static_cast<std::uint32_t>(seam[0][i]), static_cast<std::uint32_t>(seam[1][i]), seam[2][i], seam[3][i], seam[4][i]};
        if (state.last_reader < state.producer || state.last_reader >= spec.layers)
            throw std::invalid_argument("multi_device.partition: a seam state needs producer <= last_reader < layers");
        spec.seam_state.push_back(state);
    }
    if (spec.layers == 0 || spec.width == 0 || spec.mixer_units == 0 || spec.dense_units == 0 || spec.vocab_units == 0 ||
        (spec.experts == 0) != (spec.top_k == 0) || spec.top_k > spec.experts || spec.reduce_reference_world == 1 ||
        (spec.reduce_reference_world > 1 && spec.join != split::Join::reduce && spec.expert_join != split::Join::reduce))
        throw std::invalid_argument("multi_device.partition: invalid geometry or reference world");
    return spec;
}

} // namespace strix::pair::partition
