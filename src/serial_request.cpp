#include "strix/startup_markers.hpp"
#include "strix/serial_request.hpp"
#include "strix/serial_decode_replay.hpp"
#include "strix/power/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strix {

std::uint32_t select_greedy_token(
    std::span<const float> logits,
    std::uint64_t vocab_size) {
    if (vocab_size == 0 ||
        vocab_size >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::uint32_t>::max()) +
                1ULL) {
        throw std::invalid_argument(
            "greedy selection vocabulary size is invalid");
    }
    if (logits.size() !=
        static_cast<std::size_t>(
            vocab_size)) {
        throw std::invalid_argument(
            "greedy selection logits do not match vocabulary size");
    }

    std::uint32_t best = 0;
    float best_value = 0.0F;
    bool initialized = false;
    for (std::size_t index = 0;
         index < logits.size();
         ++index) {
        const float value = logits[index];
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "greedy selection logits must be finite");
        }
        if (!initialized ||
            value > best_value) {
            initialized = true;
            best_value = value;
            best =
                static_cast<std::uint32_t>(
                    index);
        }
    }

    if (!initialized) {
        throw std::invalid_argument(
            "greedy selection requires non-empty logits");
    }
    return best;
}

namespace {

void validate_token_continuation(const SerialTokenContinuationRequest& request) {
    if (!request.vocab_size || request.vocab_size > std::uint64_t{UINT32_MAX} + 1U ||
        request.initial_token >= request.vocab_size ||
        (request.stop_on_eos && request.eos_token_id >= request.vocab_size) ||
        !request.context_capacity || request.start_position > request.context_capacity)
        throw std::invalid_argument("invalid serial token continuation");
    if (request.stop_on_eos)
        for (const auto stop : request.extra_stop_tokens)
            if (stop >= request.vocab_size) throw std::invalid_argument("invalid serial token continuation");
}

std::uint64_t continuation_steps(const SerialTokenContinuationRequest& request) {
    return std::min(request.max_new_tokens - 1U, request.context_capacity - request.start_position);
}

void reserve_continuation(SerialGreedyRequestResult& result, std::uint64_t steps) {
    if (steps >= result.generated_tokens.max_size())
        throw std::length_error("greedy continuation response exceeds host vector capacity");
    result.generated_tokens.reserve(static_cast<std::size_t>(steps) + 1U);
}

void mark_first_token() {
    startup::first_token();
    power::mark_first_token();
}

// Both logit-backed and preselected continuations leave the last output pending.
template <class Select, class Consume>
SerialGreedyRequestResult continue_serial(const SerialTokenContinuationRequest& request,
    Select select, Consume consume, const std::function<void(std::uint32_t)>& emit = {}) {
    SerialGreedyRequestResult result;
    auto& position = result.final_position;
    position = request.start_position;
    if (!request.max_new_tokens) return result;

    reserve_continuation(result, continuation_steps(request));

    for (;;) {
        const auto next = select(result.generated_tokens.size(), position);
        if (next >= request.vocab_size)
            throw std::invalid_argument("greedy emission token is outside vocabulary");
        if (result.generated_tokens.empty()) mark_first_token();
        result.generated_tokens.push_back(next);
        if (emit) emit(next);
        if (request.stops_at(next)) {
            result.stop_reason = SerialRequestStopReason::eos;
            return result;
        }
        if (position >= request.context_capacity) {
            result.stop_reason = SerialRequestStopReason::context_capacity;
            return result;
        }
        if (result.generated_tokens.size() >= request.max_new_tokens) return result;
        consume(next, position);
        ++result.steps_executed;
        ++position;
    }
}

}  // namespace

SerialGreedyRequestResult execute_serial_token_continuation(
    const SerialTokenContinuationRequest& request,
    const std::function<std::uint32_t(std::uint32_t, std::uint64_t)>& decode,
    const std::function<void(std::uint32_t)>& emit) {
    validate_token_continuation(request);
    if (!decode) throw std::invalid_argument("serial token continuation requires a decoder");

    auto pending = request.initial_token;
    return continue_serial(request, [&](std::uint64_t, std::uint64_t) { return pending; },
        [&](std::uint32_t input, std::uint64_t position) { pending = decode(input, position); }, emit);
}

SerialGreedyRequestResult execute_window_token_continuation(
    const SerialTokenContinuationRequest& request, std::uint32_t max_rows, const SerialTokenWindow& window,
    const std::function<void(std::uint32_t)>& emit) {
    if (!window || max_rows == 0U) throw std::invalid_argument("invalid serial token window");
    std::vector<std::uint32_t> ready;
    std::size_t cursor = 0U;
    return execute_serial_token_continuation(request, [&](std::uint32_t anchor, std::uint64_t position) {
        if (cursor == ready.size()) {
            const auto emitted = position - request.start_position + 1U;
            const auto room = static_cast<std::uint32_t>(std::min({request.max_new_tokens - emitted,
                request.context_capacity - position, std::uint64_t{max_rows}}));
            ready.clear();
            cursor = 0U;
            window(anchor, position, room, ready);
            if (ready.empty() || ready.size() > room)
                throw std::logic_error("serial token window produced an invalid reply");
            for (std::size_t i = 0U; i < ready.size(); ++i)
                if (ready[i] >= request.vocab_size || (request.stops_at(ready[i]) && i + 1U != ready.size()))
                    throw std::logic_error("serial token window crossed a stop");
        }
        return ready[cursor++];
    }, emit);
}

SerialGreedyRequestResult execute_resident_decode(
    const SerialTokenContinuationRequest& request, ResidentDecodeQueue& queue,
    const std::function<void(std::span<const std::uint32_t>)>& emit) {
    validate_token_continuation(request);
    if (request.stop_on_eos && !request.extra_stop_tokens.empty())
        throw std::invalid_argument("resident decode stops on one token ID");
    SerialGreedyRequestResult result;
    result.final_position = request.start_position;
    if (!request.max_new_tokens) return result;

    const auto steps = continuation_steps(request);
    reserve_continuation(result, steps);
    const auto publish = [&](std::span<const std::uint32_t> ids) {
        result.generated_tokens.insert(result.generated_tokens.end(), ids.begin(), ids.end());
        if (emit) emit(ids);
    };
    mark_first_token();
    publish(std::span(&request.initial_token, 1U));
    if (request.stop_on_eos && request.initial_token == request.eos_token_id) {
        result.stop_reason = SerialRequestStopReason::eos;
        return result;
    }
    if (steps) {
        const auto width = queue.window_size();
        if (width == 0U) throw std::invalid_argument("resident decode requires a positive window size");
        std::uint64_t remaining = steps;
        const auto enqueue = [&](std::uint32_t slot) {
            const auto count = static_cast<std::uint32_t>(std::min<std::uint64_t>(remaining, width));
            if (count) queue.enqueue(slot, count);
            remaining -= count;
            return count;
        };
        try {
            queue.begin(request);
            std::uint32_t current = 0;
            auto count = enqueue(current);
            while (count) {
                const auto next = (current + 1U) % ResidentDecodeQueue::slots;
                const auto ahead = enqueue(next);
                const auto reply = queue.wait(current);
                if (reply.empty() || reply.size() > count)
                    throw std::runtime_error("invalid resident decode reply");
                const auto is_eos = [&](std::uint32_t id) { return request.stop_on_eos && id == request.eos_token_id; };
                const bool stopped = is_eos(reply.back());
                if (reply.back() >= request.vocab_size || (reply.size() < count && !stopped) ||
                    std::ranges::any_of(reply.first(reply.size() - 1U),
                        [&](auto id) { return id >= request.vocab_size || is_eos(id); }))
                    throw std::runtime_error("invalid resident decode reply");
                if (stopped && ahead && !queue.wait(next).empty())
                    throw std::runtime_error("resident decode advanced after EOS");
                result.steps_executed += reply.size();
                publish(reply);
                if (stopped) {
                    result.stop_reason = SerialRequestStopReason::eos;
                    break;
                }
                current = next;
                count = ahead;
            }
        } catch (...) {
            queue.abort();
            throw;
        }
    }
    result.final_position += result.steps_executed;
    if (result.stop_reason != SerialRequestStopReason::eos && result.final_position == request.context_capacity)
        result.stop_reason = SerialRequestStopReason::context_capacity;
    return result;
}

SerialGreedyRequestResult execute_serial_greedy_continuation(
    const SerialGreedyContinuationRequest& request,
    SerialGreedyStepBackend& backend) {
    if (request.vocab_size == 0 ||
        request.vocab_size >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::uint32_t>::max()) +
                1ULL) {
        throw std::invalid_argument(
            "serial greedy continuation vocabulary size is invalid");
    }
    if (request.initial_logits.size() !=
        static_cast<std::size_t>(
            request.vocab_size)) {
        throw std::invalid_argument(
            "serial greedy continuation logits do not match vocabulary size");
    }
    if (request.context_capacity == 0 ||
        (request.emission_hook && request.start_position == 0) ||
        request.start_position >
            request.context_capacity) {
        throw std::invalid_argument(
            "serial greedy continuation position/capacity is invalid");
    }
    if (static_cast<std::uint64_t>(
            request.eos_token_id) >=
        request.vocab_size) {
        throw std::invalid_argument(
            "serial greedy continuation EOS token is outside vocabulary");
    }

    // Without an emission hook nothing consumes the vocabulary after the first
    // selection: each continuation step goes through the scalar seam, so a
    // device backend selects in place (same first-max, all-finite gate) instead
    // of downloading every row. The default seam keeps the full-logits path.
    if (!request.emission_hook) {
        std::uint32_t selected = 0;
        return continue_serial({0U, request.start_position, request.vocab_size, request.context_capacity,
                                request.max_new_tokens, request.eos_token_id},
            [&](std::uint64_t emitted, std::uint64_t) {
                return emitted ? selected : select_greedy_token(request.initial_logits, request.vocab_size);
            },
            [&](std::uint32_t input, std::uint64_t position) {
                selected = backend.execute_greedy(input, position, request.vocab_size);
            });
    }
    std::vector<float> logits(request.initial_logits.begin(), request.initial_logits.end());
    return continue_serial({0U, request.start_position, request.vocab_size, request.context_capacity,
                            request.max_new_tokens, request.eos_token_id},
        [&](std::uint64_t emitted, std::uint64_t position) {
            const auto argmax = select_greedy_token(logits, request.vocab_size);
            return request.emission_hook ? request.emission_hook(emitted, position - 1U, argmax, logits) : argmax;
        },
        [&](std::uint32_t input, std::uint64_t position) { logits = backend.execute(input, position); });
}

namespace {
void validate_greedy_request(const SerialGreedyRequest& request) {
    if (request.prefix_tokens.empty()) {
        throw std::invalid_argument(
            "serial greedy request requires a non-empty prefix");
    }
    if (request.vocab_size == 0 ||
        request.vocab_size >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::uint32_t>::max()) +
                1ULL) {
        throw std::invalid_argument(
            "serial greedy request vocabulary size is invalid");
    }
    if (request.context_capacity == 0) {
        throw std::invalid_argument(
            "serial greedy request context capacity must be non-zero");
    }
    if (request.prefix_tokens.size() >
        request.context_capacity) {
        throw std::invalid_argument(
            "serial greedy request prefix exceeds context capacity");
    }
    if (static_cast<std::uint64_t>(
            request.eos_token_id) >=
        request.vocab_size) {
        throw std::invalid_argument(
            "serial greedy request EOS token is outside vocabulary");
    }
    for (const auto token :
         request.prefix_tokens) {
        if (static_cast<std::uint64_t>(
                token) >=
            request.vocab_size) {
            throw std::invalid_argument(
                "serial greedy request prefix token is outside vocabulary");
        }
    }

}
}  // namespace

SerialGreedyRequestResult execute_serial_greedy_request(
    const SerialGreedyRequest& request,
    SerialGreedyStepBackend& backend) {
    validate_greedy_request(request);

    SerialGreedyRequestResult result;
    std::vector<float> logits;
    std::uint64_t position = 0;

    for (const auto token :
         request.prefix_tokens) {
        logits =
            backend.execute(
                token,
                position);
        ++result.steps_executed;
        ++position;
    }

    SerialGreedyContinuationRequest continuation;
    continuation.initial_logits =
        logits;
    continuation.start_position =
        position;
    continuation.vocab_size =
        request.vocab_size;
    continuation.context_capacity =
        request.context_capacity;
    continuation.max_new_tokens =
        request.max_new_tokens;
    continuation.eos_token_id =
        request.eos_token_id;
    continuation.emission_hook = request.emission_hook;

    auto generated =
        execute_serial_greedy_continuation(
            continuation,
            backend);
    generated.steps_executed +=
        result.steps_executed;
    return generated;
}

KnownPromptGreedyResult execute_known_prompt_greedy_request(
    const KnownPromptGreedyRequest& request,
    KnownPromptWindowBackend& windows, SerialGreedyStepBackend& serial) {
    // Validate the entire suffix before either backend can consume state.
    validate_greedy_request({request.prompt_tokens, request.vocab_size,
        request.context_capacity, request.max_new_tokens, request.eos_token_id});
    if (request.start_position > request.context_capacity ||
        request.prompt_tokens.size() > request.context_capacity - request.start_position) {
        throw std::invalid_argument("known prompt suffix exceeds remaining context capacity");
    }

    KnownPromptGreedyResult result;
    std::vector<float> logits;
    std::size_t consumed = 0;
    auto position = request.start_position;
    while (request.prompt_tokens.size() - consumed >= 2U) {
        if (consumed != 0 && request.stop_between_windows && request.stop_between_windows(position)) {
            return result;
        }
        logits = windows.execute_window(
            {request.prompt_tokens[consumed], request.prompt_tokens[consumed + 1U]}, position);
        consumed += 2U;
        position += 2U;
        result.consumed_prompt_tokens += 2U;
        ++result.windows_executed;
    }
    if (consumed < request.prompt_tokens.size()) {
        logits = serial.execute(request.prompt_tokens[consumed], position);
        ++position;
        ++result.consumed_prompt_tokens;
        ++result.serial_prompt_steps;
    }

    SerialGreedyContinuationRequest continuation;
    continuation.initial_logits = logits;
    continuation.start_position = position;
    continuation.vocab_size = request.vocab_size;
    continuation.context_capacity = request.context_capacity;
    continuation.max_new_tokens = request.max_new_tokens;
    continuation.eos_token_id = request.eos_token_id;
    result.generation = execute_serial_greedy_continuation(continuation, serial);
    return result;
}

std::uint32_t SerialGreedyStepBackend::execute_greedy(
    std::uint32_t input_token, std::uint64_t position, std::uint64_t vocab_size) {
    return select_greedy_token(execute(input_token, position), vocab_size);
}

std::vector<float> KnownPromptWindowBackend::execute_rows(
    std::span<const std::uint32_t> tokens, std::uint64_t position) {
    if (logical_rows() != 2 || tokens.size() != 2)
        throw std::invalid_argument("known-prompt compatibility backend requires exactly two rows");
    return execute_window({tokens[0], tokens[1]}, position);
}

void SerialGreedyStepBackend::execute_state(std::uint32_t input_token, std::uint64_t position) {
    const auto logits = execute(input_token, position);
    // A generic full-output backend still produced these values. Validate its
    // finite contract even when the caller does not request a token from them.
    validate_serial_decode_engine_logits(logits, logits.size());
}

SerialGreedyRequestResult execute_serial_greedy_token_request(
    const SerialGreedyRequest& request, SerialGreedyStepBackend& backend) {
    SerialGreedyTokenCursor cursor(request);
    while (!cursor.done()) cursor.advance(backend, std::numeric_limits<std::uint64_t>::max());
    return cursor.take_result();
}

SerialGreedyTokenCursor::SerialGreedyTokenCursor(SerialGreedyRequest request) : request_(request) {
    validate_greedy_request(request_);
}

void SerialGreedyTokenCursor::emit_pending() {
    if (result_.generated_tokens.size() >= request_.max_new_tokens) { done_ = true; return; }
    if (result_.generated_tokens.empty()) mark_first_token();
    result_.generated_tokens.push_back(pending_);
    if (pending_ == request_.eos_token_id) {
        result_.stop_reason = SerialRequestStopReason::eos;
        done_ = true;
    } else if (result_.final_position >= request_.context_capacity) {
        result_.stop_reason = SerialRequestStopReason::context_capacity;
        done_ = true;
    } else if (result_.generated_tokens.size() >= request_.max_new_tokens) done_ = true;
}

std::optional<SerialGreedyTargetInput> SerialGreedyTokenCursor::prepare_target(SerialGreedyStepBackend& backend) {
    if(failed_) throw std::logic_error("greedy token cursor cannot resume after backend failure");
    if(prepared_target_) throw std::logic_error("greedy token cursor already has an outstanding target input");
    if(done_) return std::nullopt;
    try {
        if(!started_) {
            const auto emissions=std::min(request_.max_new_tokens,
                request_.context_capacity-request_.prefix_tokens.size()+1U);
            if(emissions>result_.generated_tokens.max_size())
                throw std::length_error("greedy response exceeds host vector capacity");
            result_.generated_tokens.reserve(static_cast<std::size_t>(emissions));
            started_=true;
            if(const auto restored=backend.try_restore_greedy_prefix(request_)) {
                if(!restored->consumed_prefix || restored->consumed_prefix>request_.prefix_tokens.size() ||
                    (restored->consumed_prefix==request_.prefix_tokens.size())!=restored->pending_token.has_value() ||
                    (restored->pending_token && static_cast<std::uint64_t>(*restored->pending_token)>=request_.vocab_size))
                    throw std::invalid_argument("greedy prefix backend returned an invalid consumed/pending frontier");
                prefix_offset_=static_cast<std::size_t>(restored->consumed_prefix);
                result_.restored_prefix_tokens=restored->consumed_prefix;
                result_.final_position=restored->consumed_prefix;
                if(restored->pending_token) pending_=*restored->pending_token;
                if(!prefilling()) {emit_pending();return std::nullopt;}
            }
        }
        if(!next_target_ticket_) throw std::overflow_error("greedy target input ticket exhausted");
        SerialGreedyTargetInput input;
        input.owner_=this;input.backend_=&backend;input.ticket=next_target_ticket_++;
        input.token=prefilling()?request_.prefix_tokens[prefix_offset_]:pending_;
        input.position=result_.final_position;input.vocab_size=request_.vocab_size;
        input.state_only=prefilling() && prefix_offset_+1U<request_.prefix_tokens.size();
        prepared_target_=input;
        return input;
    } catch(...) {failed_=true;throw;}
}

void SerialGreedyTokenCursor::accept_target(SerialGreedyStepBackend& backend,
    const SerialGreedyTargetInput& input,std::optional<std::uint32_t> selected) {
    if(failed_) throw std::logic_error("greedy token cursor cannot accept after backend failure");
    try {
        if(!prepared_target_ || *prepared_target_!=input || input.owner_!=this || input.backend_!=&backend ||
            input.position!=result_.final_position || input.state_only==selected.has_value() ||
            (selected && static_cast<std::uint64_t>(*selected)>=request_.vocab_size))
            throw std::invalid_argument("greedy target completion differs from its outstanding input lease");
        const bool was_prefilling=prefilling();
        prepared_target_.reset();
        if(selected) pending_=*selected;
        if(was_prefilling) ++prefix_offset_;
        ++result_.steps_executed;++result_.final_position;
        // A cancellation observed after target submission still accounts for
        // completed state; it emits/captures nothing and never consumes a bonus.
        if(cancelled_) return;
        if(prefilling()) return;
        if(was_prefilling && request_.max_new_tokens)
            backend.capture_greedy_prefix(request_.prefix_tokens,pending_,request_.vocab_size);
        emit_pending();
    } catch(...) {prepared_target_.reset();failed_=true;throw;}
}

void SerialGreedyTokenCursor::cancel_prepared_target(const SerialGreedyTargetInput& input) {
    if(failed_ || !prepared_target_ || *prepared_target_!=input || input.owner_!=this)
        throw std::invalid_argument("cannot cancel a different outstanding greedy target input");
    prepared_target_.reset();
    cancel();
}

void SerialGreedyTokenCursor::advance(SerialGreedyStepBackend& backend,std::uint64_t prefill_rows) {
    if(failed_) throw std::logic_error("greedy token cursor cannot resume after backend failure");
    if(prepared_target_) throw std::logic_error("greedy token cursor already has an outstanding target input");
    if(done_) return;
    if(!prefill_rows) throw std::invalid_argument("greedy prefill chunk must contain at least one row");
    try {
        for(std::uint64_t row=0;row<prefill_rows;) {
            const auto input=prepare_target(backend);
            if(!input) return;
            const auto width=prefilling()?backend.prefill_chunk_rows():0U;
            if(width && (width<2U || width>2048U))
                throw std::invalid_argument("known-input chunk capability is outside its admitted bounded width");
            if(width && width<=prefill_rows-row && width<=request_.prefix_tokens.size()-prefix_offset_) {
                const bool terminal=width==request_.prefix_tokens.size()-prefix_offset_;
                const auto selected=backend.execute_prefill_chunk(
                    request_.prefix_tokens.subspan(prefix_offset_,width),input->position,input->vocab_size,terminal);
                if(!prepared_target_ || *prepared_target_!=*input || input->owner_!=this || input->backend_!=&backend ||
                    input->position!=result_.final_position || terminal!=selected.has_value() ||
                    (selected && static_cast<std::uint64_t>(*selected)>=request_.vocab_size))
                    throw std::invalid_argument("known-input chunk completion differs from the outstanding prompt frontier");
                prepared_target_.reset();
                prefix_offset_+=width;result_.steps_executed+=width;result_.final_position+=width;row+=width;
                if(selected) pending_=*selected;
                if(cancelled_) return;
                if(terminal) {
                    if(request_.max_new_tokens)
                        backend.capture_greedy_prefix(request_.prefix_tokens,pending_,request_.vocab_size);
                    emit_pending();return;
                }
                continue;
            }
            std::optional<std::uint32_t> selected;
            if(input->state_only) backend.execute_state(input->token,input->position);
            else selected=backend.execute_greedy(input->token,input->position,input->vocab_size);
            accept_target(backend,*input,selected);
            ++row;
            if(done_ || !prefilling()) return;
        }
    } catch(...) {fail_target();throw;}
}

SerialGreedyRequestResult SerialGreedyTokenCursor::take_result() {
    if (!done_ || failed_ || prepared_target_) throw std::logic_error("greedy token cursor result is incomplete or failed");
    return std::move(result_);
}

}  // namespace strix
