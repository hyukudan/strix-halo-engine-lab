#pragma once

#include "strix/serve/json.hpp"

#include <charconv>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <utility>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::h3::http {

inline constexpr std::string_view images = "/v1/images/generations";
inline constexpr std::string_view videos = "/v1/videos";

struct Error : std::runtime_error {
    std::string param;
    int status;
    std::string code;

    Error(std::string field, const char* message, int http_status = 400,
          const char* error_code = "invalid_h3_option")
        : std::runtime_error(message), param(std::move(field)), status(http_status), code(error_code) {}
};

// Registry keys only. The worker must look up assets and allocate a fresh
// output directory per job, never interpret a request value as a path.
inline bool valid_id(std::string_view id) {
    return !id.empty() && id.size() <= 128 &&
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
            == std::string_view::npos;
}

struct Options {
    bool video = false, cuda = false;
    std::string model, prompt, output_id, te_cache_id, vae_id;
    int width = 1024, height = 1024;
    std::uint64_t seed = 42;
    bool fast_sparse = false;
    double sparse_tau = 0.75;
    int sparse_dense_calls = 1;

    // HIP
    bool serial_te = false, serial_vae = false;
    bool te_cache = true, eager_prepare = true, vae_parallel = true;
    std::string decoder = "fp16";

    // CUDA image replay
    int warmup = 1;
    bool png = true, save_latent = false, vae = false;

    // HIP clip
    int frames = 17, steps = 8, world = 1;
    std::string sampler = "res_multistep", prepare = "auto", dit = "single", sparse_kv = "full";
    bool fast_vae = false, fbc = false, fbc_observe = false;
    double fbc_threshold = 0.08;
};

// Resolve request policy before worker availability. Asset existence and
// required model inputs are checked by the eventual worker binding.
inline Options resolve(std::string_view path, const serve::Json& body, double cuda_tau = 0.90,
                       bool supports_cuda_video = false) {
    if (path != images && path != videos) throw Error("", "Unknown H3 route");
    if (!body.is_object()) throw Error("", "Expected a JSON object");
    Options o;
    o.video = path == videos;
    if (const auto* backend = body.find("backend")) {
        if (!backend->is_string() || (backend->as_string() != "hip" && backend->as_string() != "cuda"))
            throw Error("backend", "Expected hip or cuda");
        o.cuda = backend->as_string() == "cuda";
    }
    if (o.video && o.cuda && !supports_cuda_video)
        throw Error("backend", "CUDA video generation is unsupported", 501, "unsupported_cuda_video");
    if (o.video) {
        o.width = o.height = 256;
        o.sparse_dense_calls = 3;
    }
    if (o.cuda && !o.video) o.sparse_tau = cuda_tau;

    for (const auto& [key, value] : body.as_object()) {
        const auto flag = [&] {
            if (!value.is_bool()) throw Error(key, "Expected a boolean");
            return value.as_bool();
        };
        const auto integer = [&](int minimum) {
            if (!value.is_number()) throw Error(key, "Expected an integer");
            const auto& s = value.number_source();
            int n = 0;
            const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
            if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || n < minimum)
                throw Error(key, "Invalid integer or out of range");
            return n;
        };
        const auto number = [&] {
            try {
                const double n = value.as_double();
                if (n >= 0) return n;
            } catch (const serve::JsonError&) {}
            throw Error(key, "Expected a nonnegative number");
        };
        const auto str = [&]() -> const std::string& {
            if (!value.is_string()) throw Error(key, "Expected a string");
            return value.as_string();
        };
        const auto id = [&] {
            if (!valid_id(str())) throw Error(key, "Expected an opaque server ID");
            return str();
        };
        const auto choice = [&](std::initializer_list<std::string_view> allowed) {
            for (const auto option : allowed)
                if (str() == option) return str();
            throw Error(key, "Invalid option value");
        };

        if (key == "backend") continue;
        if (key == "model") o.model = id();
        else if (key == "output_id") o.output_id = id();
        else if (key == "width") o.width = integer(1);
        else if (key == "height") o.height = integer(1);
        else if (key == "seed") {
            if (!value.is_number()) throw Error(key, "Expected an unsigned seed");
            const auto& s = value.number_source();
            const auto r = std::from_chars(s.data(), s.data() + s.size(), o.seed);
            if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || (!o.video && o.seed > UINT32_MAX))
                throw Error(key, "Invalid seed");
        }
        else if (key == "fast_sparse") o.fast_sparse = flag();
        else if ((o.cuda || o.video) && key == "sparse_tau") {
            o.sparse_tau = number();
            if (o.sparse_tau > 1) throw Error(key, "Expected a value in [0,1]");
        }
        else if ((o.cuda || o.video) && key == "sparse_dense_calls") o.sparse_dense_calls = integer(0);
        else if ((!o.cuda || o.video) && key == "prompt") o.prompt = str();
        else if (!o.cuda && key == "serial_te") o.serial_te = flag();
        else if (!o.cuda && key == "serial_vae") o.serial_vae = flag();
        else if (o.video) {
            if (key == "frames") o.frames = integer(1);
            else if (key == "steps") o.steps = integer(1);
            else if (key == "sampler") o.sampler = choice({"res_multistep", "euler"});
            else if (key == "prepare") o.prepare = choice({"auto", "eager", "lazy"});
            else if (key == "dit") o.dit = choice({"single", "dist"});
            else if (key == "world") o.world = integer(1);
            else if (key == "fast_vae") o.fast_vae = flag();
            else if (key == "fbc") o.fbc = flag();
            else if (key == "fbc_observe") o.fbc_observe = flag();
            else if (key == "fbc_threshold") o.fbc_threshold = number();
            else if (key == "sparse_kv") o.sparse_kv = choice({"full", "pruned"});
            else throw Error(key, "Unknown or inapplicable video option");
        } else if (o.cuda) {
            if (key == "te_cache_id") o.te_cache_id = id();
            else if (key == "warmup") o.warmup = integer(0);
            else if (key == "vae_id") o.vae_id = id();
            else if (key == "vae") o.vae = flag();
            else if (key == "png") o.png = flag();
            else if (key == "save_latent") o.save_latent = flag();
            else throw Error(key, "Unknown or inapplicable CUDA image option");
        } else {
            if (key == "te_cache") o.te_cache = flag();
            else if (key == "eager_prepare") o.eager_prepare = flag();
            else if (key == "vae_parallel") o.vae_parallel = flag();
            else if (key == "decoder") o.decoder = choice({"fp16", "fp32_gpu", "fp32_host"});
            else throw Error(key, "Unknown or inapplicable HIP image option");
        }
    }
    if (!o.fast_sparse)
        for (const auto* field : {"sparse_tau", "sparse_dense_calls", "sparse_kv"})
            if (body.find(field)) throw Error(field, "Requires fast_sparse");
    if (o.cuda && !o.video) {
        if (!body.find("vae")) o.vae = !o.vae_id.empty();
        if (o.vae && o.vae_id.empty()) throw Error("vae", "Requires vae_id");
        if (!body.find("png")) o.png = o.vae;
        if (o.png && !o.vae) throw Error("png", "Requires VAE decode");
    }
    if (o.video) {
        if (o.world > 2) throw Error("world", "Expected 1 or 2");
        if (o.world == 2) {
            if (body.find("dit") && o.dit != "dist") throw Error("dit", "World 2 requires dist");
            o.dit = "dist";
        }
        if (o.sparse_kv == "pruned" && o.world != 2) throw Error("sparse_kv", "Requires world 2");
        if (o.fbc_observe && !body.find("fbc")) o.fbc = true;
        if (!o.fbc && o.fbc_observe) throw Error("fbc_observe", "Conflicts with disabled fbc");
        if (!o.fbc && body.find("fbc_threshold")) throw Error("fbc_threshold", "Requires fbc");
    }
    return o;
}

// Shared by request threads. Return the response body or throw Error with
// a client-safe message and the desired HTTP status.
struct MediaWorkerHooks {
    std::function<serve::Json(const Options&)> generate;
    bool supports_cuda_video = false;

    serve::Json dispatch(std::string_view path, const serve::Json& body) const {
        const auto options = resolve(path, body, 0.90, generate && supports_cuda_video);
        if (!generate)
            throw Error("", "No H3 generation worker is attached", 501, "h3_worker_unavailable");
        return generate(options);
    }
};

}  // namespace strix::h3::http
