#pragma once

#include "strix/serve/api.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/serial_session_owner.hpp"

namespace strix::serve {

// Composes the standard API with a serial native engine and its logical owner.
class SerialSessionService final : public SessionService {
public:
    SerialSessionService(ApiConfig config, std::shared_ptr<const ApiTokenizer> tokenizer,
                         std::unique_ptr<GenerationEngine> engine)
        : tokenizer_(std::move(tokenizer)), engine_(std::move(engine)),
          owner_(queue_, *engine_), api_(std::move(config), ApiTokenizerBinding(tokenizer_),
                                         queue_, engine_->context_tokens(), engine_->supports_sampling()) {}

    SessionRuntime& runtime() override { return owner_.runtime(); }
    std::optional<int> startup() override { return startup_; }
    [[nodiscard]] Json generate_tokens(const std::string& prompt, std::uint32_t generate,
                                      std::span<const std::uint32_t> stops) {
        auto receipt = run_token_cli(runtime(), queue_, prompt, generate, stops);
        startup_ = 0;
        return receipt;
    }
    void handle(const HttpRequest& request, HttpResponseWriter& response) override {
        api_.handle(request, response);
    }

private:
    std::shared_ptr<const ApiTokenizer> tokenizer_;
    std::unique_ptr<GenerationEngine> engine_;
    GenerationQueue queue_;
    SerialSessionOwner owner_;
    ApiService api_;
    std::optional<int> startup_;
};

}  // namespace strix::serve
