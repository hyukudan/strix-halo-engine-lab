#pragma once
// Persistent engine interface for Telegram TinyASR (Zipformer2 Transducer).
//
// Defines the long-lived TinyAsrEngine API (shared immutable weights, batched
// thread-safe submit, and streaming support) plus the thin stateless
// transcribe() wrapper used by strix-tinyasr-run.
//
// Implementation lives in src/tinyasr/engine.cpp; cmake/tinyasr.cmake sets
// STRIX_TINYASR_HAS_CORE=1 only when src/tinyasr/engine.cpp exists.

#include "strix/tinyasr/backend.hpp"

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace strix::tinyasr {

struct TranscribeSegment {
    double start_sec = 0.0;
    double end_sec = 0.0;
    std::string text;
};

struct TranscribeRequest {
    std::string model_path;
    std::string tokens_path;
    const float* samples = nullptr;
    std::size_t num_samples = 0;
    int sample_rate = 16000;
    int beam_size = 4;
    std::string mode = "two-pass";
    std::string backend = "auto";
    std::string language;
    bool use_vad = true;
};

struct TranscribeResult {
    bool ok = false;
    std::string text;
    std::string language;
    std::vector<TranscribeSegment> segments;
    std::string error;
};

struct EngineConfig {
    std::string model_path;
    std::string tokens_path;
    BackendKind backend = BackendKind::Auto;
    int max_batch = 8;
    int max_wait_ms = 5;
};

struct StreamOptions {
    std::string language;
    int sample_rate = 16000;
    int beam_size = 4;
};

class Stream {
public:
    virtual ~Stream() = default;
    virtual void accept_waveform(const float* samples, std::size_t num_samples, int sample_rate) = 0;
    virtual TranscribeResult decode_partial() = 0;
    virtual TranscribeResult finish() = 0;
};

class TinyAsrEngine {
public:
    virtual ~TinyAsrEngine() = default;

    // Load model weights once (immutable and shared across requests/streams).
    static std::unique_ptr<TinyAsrEngine> open(const EngineConfig& config, std::string& error);

    // Thread-safe batched offline transcription.
    virtual std::future<TranscribeResult> submit(TranscribeRequest request) = 0;

    // Open a live streaming session backed by this engine.
    virtual std::unique_ptr<Stream> open_stream(StreamOptions options) = 0;
};

// Thin stateless convenience wrapper (primarily for CLI usage).
TranscribeResult transcribe(const TranscribeRequest& request);

}  // namespace strix::tinyasr
