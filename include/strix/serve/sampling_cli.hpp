#pragma once

#include "strix/token_penalties.hpp"
#include "strix/token_sampling.hpp"

#include <charconv>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

// Keep option spelling, validation and omitted-temperature handling shared by generation CLIs.
// --temp is --temperature. The token penalties (--presence-penalty, --frequency-penalty in [-2, 2],
// --repetition-penalty in [0.1, 10]; strix/token_penalties.hpp, the HTTP fields' identity and ranges) are spelled and
// validated here for every command; a command executes them only when it declares so (Penalties::executed) and then
// reads penalties(). Every other command refuses the flag by name instead of accepting a value it would not apply.
class SamplingCli {
public:
    enum class Penalties : bool { refused, executed };
    SamplingCli() = default;
    explicit SamplingCli(Penalties penalties) : executes_penalties_(penalties == Penalties::executed) {}

    [[nodiscard]] static constexpr bool matches(std::string_view flag) noexcept {
        return flag == "--temperature" || flag == "--temp" || flag == "--top-p" || flag == "--min-p" ||
               flag == "--top-k" || flag == "--seed" || penalty(flag);
    }

    template<class Next>
    bool read(std::string_view flag, Next&& value) {
        if (flag == "--temperature" || flag == "--temp") temperature_ = real(value(), flag, 0.0, kMaxSamplingTemperature);
        else if (flag == "--top-p") policy_.top_p = real(value(), flag, 0.0, 1.0, true);
        else if (flag == "--min-p") policy_.min_p = real(value(), flag, 0.0, 1.0, false, true);
        else if (flag == "--top-k") policy_.top_k = number<std::uint32_t>(value(), flag);
        else if (flag == "--seed") policy_.seed = number<std::uint64_t>(value(), flag);
        else if (penalty(flag)) {
            if (!executes_penalties_)
                throw std::invalid_argument(std::string(flag) + " is not executed by this command");
            const auto number_value = number<double>(value(), flag);
            const bool repetition = flag == "--repetition-penalty";
            if (!(repetition ? token_repetition_penalty_valid(number_value) : token_additive_penalty_valid(number_value)))
                throw std::invalid_argument("invalid " + std::string(flag));
            (repetition ? penalties_.repetition : flag == "--presence-penalty" ? penalties_.presence
                                                                             : penalties_.frequency) = number_value;
        }
        else return false;
        return true;
    }

    // Neutral (0, 0, 1) unless a penalty flag was read: inactive penalties keep the command's unpenalized route.
    [[nodiscard]] const TokenPenalties& penalties() const noexcept { return penalties_; }

    [[nodiscard]] TokenSamplingPolicy policy() const {
        auto result = policy_;
        result.temperature = temperature_.value_or(
            omitted_token_sampling_temperature(result.top_k, result.top_p, result.min_p));
        validate_token_sampling_policy(result);
        return result;
    }
    [[nodiscard]] bool temperature_supplied() const noexcept { return temperature_.has_value(); }

private:
    [[nodiscard]] static constexpr bool penalty(std::string_view flag) noexcept {
        return flag == "--presence-penalty" || flag == "--frequency-penalty" || flag == "--repetition-penalty";
    }

    template<class T>
    static T number(std::string_view text, std::string_view flag) {
        T value{};
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::invalid_argument("invalid " + std::string(flag));
        return value;
    }

    static float real(std::string_view text, std::string_view flag, double lower, double upper,
                      bool open_lower = false, bool open_upper = false) {
        const auto value = number<double>(text, flag);
        const auto narrowed = static_cast<float>(value);
        if (!(value >= lower && value <= upper) || (value > 0.0 && narrowed == 0.0F) ||
            (open_lower && narrowed <= lower) || (open_upper && narrowed >= upper))
            throw std::invalid_argument("invalid " + std::string(flag));
        return narrowed;
    }

    TokenSamplingPolicy policy_;
    std::optional<float> temperature_;
    TokenPenalties penalties_;
    bool executes_penalties_ = false;
};

}  // namespace strix::serve
