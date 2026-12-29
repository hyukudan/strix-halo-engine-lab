#include "strix/serve/media_http_options.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

using namespace strix::h3::http;

static Options request(std::string_view path, std::string_view body) {
    return resolve(path, strix::serve::parse_json_unique(body));
}

static void rejected(std::string_view path, std::string_view body, std::string_view param,
                     int status = 400) {
    try {
        (void)request(path, body);
        assert(false);
    } catch (const Error& e) {
        assert(e.status == status && e.param == param);
        if (status == 501) assert(e.code == "unsupported_cuda_video");
    }
}

static void worker_dispatch() {
    MediaWorkerHooks worker;
    const auto send = [&](std::string_view path, std::string_view body) {
        return worker.dispatch(path, strix::serve::parse_json_unique(body));
    };
    for (const auto path : {images, videos}) {
        try {
            (void)send(path, "{}");
            assert(false);
        } catch (const Error& e) {
            assert(e.status == 501 && e.code == "h3_worker_unavailable");
        }
    }

    int calls = 0;
    worker.generate = [&](const Options& o) {
        ++calls;
        if (o.model == "busy") throw Error("model", "Worker busy", 503, "worker_busy");
        if (o.video) {
            assert(o.prompt == "sunrise" && o.seed == 0);
            return strix::serve::Json(o.cuda ? "cuda clip" : "clip");
        }
        assert(o.cuda && !o.png && !o.vae && o.warmup == 0 && o.seed == 0);
        return strix::serve::Json("image");
    };
    assert(send(images, R"({"backend":"cuda","vae_id":"v","vae":false,"png":false,"warmup":0,"seed":0})").as_string() == "image");
    assert(send(videos, R"({"prompt":"sunrise","seed":0})").as_string() == "clip");
    try {
        (void)send(images, R"({"model":"busy"})");
        assert(false);
    } catch (const Error& e) {
        assert(e.status == 503 && e.param == "model" && e.code == "worker_busy");
        assert(std::string_view(e.what()) == "Worker busy");
    }
    constexpr auto cuda_clip = R"({"backend":"cuda","prompt":"sunrise","seed":0})";
    try {
        (void)send(videos, cuda_clip);
        assert(false);
    } catch (const Error& e) {
        assert(e.status == 501 && e.code == "unsupported_cuda_video");
    }
    assert(calls == 3);
    worker.supports_cuda_video = true;
    assert(send(videos, cuda_clip).as_string() == "cuda clip" && calls == 4);
}

static void hip_worker_policy() {
    MediaWorkerHooks worker;
    Options received;
    int calls = 0;
    worker.generate = [&](const Options& options) {
        ++calls;
        received = options;
        return strix::serve::Json("ok");
    };
    const auto send = [&](std::string_view path, std::string_view body) {
        worker.dispatch(path, strix::serve::parse_json_unique(body));
    };
    send(images, R"({"serial_te":true,"serial_vae":true,"te_cache":false,
                     "eager_prepare":false,"vae_parallel":false})");
    assert(received.serial_te && received.serial_vae && !received.te_cache &&
           !received.eager_prepare && !received.vae_parallel);
    send(images, "{}");
    assert(!received.serial_te && !received.serial_vae && received.te_cache &&
           received.eager_prepare && received.vae_parallel);

    send(videos, R"({"fbc":true,"fbc_threshold":0})");
    assert(received.fbc && !received.fbc_observe && received.fbc_threshold == 0);
    send(videos, R"({"fbc_observe":true})");
    assert(received.fbc && received.fbc_observe && received.fbc_threshold == 0.08);
    for (auto body : {"{}", R"({"fbc":false,"fbc_observe":false})"}) {
        send(videos, body);
        assert(!received.fbc && !received.fbc_observe && !received.fast_vae &&
               !received.serial_te && !received.serial_vae);
    }
    try {
        send(videos, R"({"fbc":false,"fbc_observe":true})");
        assert(false);
    } catch (const Error& e) {
        assert(e.status == 400 && e.param == "fbc_observe");
    }
    assert(calls == 6);
}

int main() {
    hip_worker_policy();
    worker_dispatch();
    const auto hip = request(images, "{}");
    assert(!hip.video && !hip.cuda && hip.width == 1024 && hip.height == 1024 && hip.seed == 42);
    assert(hip.eager_prepare && hip.vae_parallel && hip.te_cache && hip.decoder == "fp16");
    assert(!hip.fast_sparse && hip.sparse_tau == 0.75 && hip.sparse_dense_calls == 1);
    const auto off = request(images,
        R"({"seed":0,"te_cache":false,"vae_parallel":false,"eager_prepare":false})");
    assert(!off.te_cache && !off.vae_parallel && !off.eager_prepare && off.seed == 0);

    const auto cuda = request(images, R"({"te_cache_id":"te_12","backend":"cuda","vae_id":"v1"})");
    assert(cuda.cuda && cuda.warmup == 1 && cuda.sparse_tau == 0.90 && cuda.vae && cuda.png);
    assert(cuda.te_cache_id == "te_12");
    const auto replay = request(images, R"({"backend":"cuda","warmup":0,"vae_id":"v1","vae":false,
        "png":false,"save_latent":true,"fast_sparse":true,"sparse_tau":0,"sparse_dense_calls":0})");
    assert(!replay.vae && !replay.png && replay.save_latent && replay.warmup == 0);
    assert(replay.fast_sparse && replay.sparse_tau == 0 && replay.sparse_dense_calls == 0);

    const auto clip = request(videos, R"({"prompt":"sunrise","output_id":"clip-01"})");
    assert(clip.video && clip.frames == 17 && clip.width == 256 && clip.height == 256);
    assert(clip.steps == 8 && clip.sampler == "res_multistep" && clip.prepare == "auto");
    assert(clip.world == 1 && clip.dit == "single" && !clip.fbc && clip.fbc_threshold == 0.08);
    assert(clip.output_id == "clip-01" && clip.sparse_dense_calls == 3);
    const auto dist = request(videos, R"({"world":2,"fast_sparse":true,"sparse_kv":"pruned",
        "fbc_observe":true,"fbc_threshold":0,"sampler":"euler"})");
    assert(dist.dit == "dist" && dist.fbc && dist.fbc_threshold == 0 && dist.sampler == "euler");
    rejected(videos, R"({"backend":"cuda"})", "backend", 501);
    rejected(images, R"({"unknown":false})", "unknown");
    rejected(images, R"({"backend":"cuda","prompt":"x"})", "prompt");
    rejected(images, R"({"backend":"cuda","sparse_tau":0})", "sparse_tau");
    rejected(images, R"({"warmup":0})", "warmup");
    rejected(images, R"({"seed":-1})", "seed");
    rejected(images, R"({"width":1.5})", "width");
    rejected(images, R"({"te_cache":null})", "te_cache");
    rejected(videos, R"({"te_cache":false})", "te_cache");
    rejected(images, R"({"fbc":false})", "fbc");
    rejected(images, R"({"vae_parallel":0})", "vae_parallel");
    rejected(images, R"({"eager_prepare":"false"})", "eager_prepare");
    rejected(videos, R"({"fbc":0})", "fbc");
    rejected(videos, R"({"fbc":false,"fbc_threshold":0})", "fbc_threshold");
    rejected(videos, R"({"fbc":true,"fbc_threshold":-1})", "fbc_threshold");
    rejected(videos, R"({"fast_sparse":true,"sparse_kv":"pruned"})", "sparse_kv");
    rejected(videos, R"({"out":"clip-out"})", "out");
    rejected(images, R"({"output_id":"../image"})", "output_id");
    rejected(images, R"({"backend":"cuda","te_cache_id":"C:\\cache"})", "te_cache_id");
    rejected(images, R"({"backend":"cuda","te_cache_id":"key\u0000x"})", "te_cache_id");
    assert(!valid_id("") && !valid_id(std::string(129, 'a')));
    std::puts("H3 HTTP options passed");
}
