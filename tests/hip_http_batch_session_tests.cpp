// The real fixed-session batch HTTP adapter, with inert slots and a scripted
// session runner. No device query, allocation, model weights or GPU execution.
#include "../apps/hip_http_serve.hpp"
#include "session_replay/legacy_reference.hpp"
#include "strix/dist/communicator.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace strix;
using namespace strix::decode_cli;
namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

// Inspect the actual service adapters before they open a listener. No model
// or device is needed for either capabilities or startup-only field refusal.
void expansion_capabilities(std::string_view route) {
    Options options;
    options.http_model_id = "test";
    options.http_serve = true;
    options.context_tokens = 8192;
    options.mtp.enabled = route != "serial";
    options.target_only_requested = !options.mtp.enabled;
    options.http_batch = route == "auto" || route == "private" ? 4U : 0U;
    options.serve_route = route == "private" ? "private" : "auto";
    options.moe_request.set("--moe-topk", "12");
    options.moe_request.set("--moe-norm-scale", "eq4");
    const auto model = ModelContract::qwen4_35b_a3b();
    bind_moe_expansion(options, model);
    const auto tokenizer = serve::BpeTokenizer::from_parts({"a","b","<|endoftext|>"}, {1,1,3}, {}, "qwen35");
    bool inspected = false;
    const serve::ServiceFactory::ServeScoped inspect = [&](serve::SessionService& service) {
        serve::HttpRequest req;
        req.path = "/v1/capabilities";
        req.method = "GET";
        session_fixture::Writer response;
        service.handle(req, response);
        require(response.status == 200, "capabilities HTTP status");
        const auto json = serve::parse_json(response.body);
        const auto* width = json.find("moe_expansion");
        require(width && width->dump() == options.product_profile.moe_expansion.json().dump() &&
            width->find("executed_k") && width->find("executed_k")->as_int() == 12 &&
            width->find("norm_scale") && width->find("norm_scale")->as_string() == "eq4" &&
            width->find("draft") && width->find("draft")->as_bool() == options.mtp.enabled,
            "HTTP expansion must match the resolved target and drafter");
        const auto* draft_k = width->find("draft_top_k");
        require(options.mtp.enabled ? draft_k && draft_k->as_int() == 8 : !draft_k,
                "HTTP expansion preserves the trained draft width only with MTP");
        if (route == "auto")
            require(json.find("speculation") && json.find("speculation")->as_bool() &&
                json.find("scheduler") && json.find("scheduler")->as_string() == "cohort" &&
                json.find("decode_slots") && json.find("decode_slots")->as_int() == 4,
                "expanded HTTP cohort keeps speculation and all four slots");
        req.path = "/v1/completions";
        req.method = "POST";
        req.body = R"({"prompt":[0],"moe_topk":16,"max_tokens":1})";
        session_fixture::Writer refused;
        service.handle(req, refused);
        require(refused.status == 400 && refused.body.find("moe_topk") != std::string::npos,
                "HTTP request cannot change the startup width");
        inspected = true;
    };
    if (options.http_batch) {
        CompiledSerialExecution compiled;
        compiled.moe_expansion = options.product_profile.moe_expansion.plan;
        QualifiedMtpDraftPlan qualified;
        ActivatedMtpDraftPlan activated;
        std::vector<std::unique_ptr<MtpBatchRunner::Slot>> slots;
        for (unsigned i = 0; i < options.http_batch; ++i) slots.push_back(std::make_unique<MtpBatchRunner::Slot>());
        MtpBatchRunner runner(options, model, compiled, qualified, activated, {}, std::move(slots));
        runner.slots_capacity = options.http_batch;
        make_http_batch_serve(options, "test", {}, {}, tokenizer, {}, {}, &inspect)(runner);
    } else {
        const MtpServeRunner run = [](const MtpServeRequest&) -> MtpServeResult { throw std::logic_error("unexpected run"); };
        make_http_serve(options, "test", {}, {}, {}, {}, {}, &inspect, tokenizer)(run, options.mtp.enabled);
    }
    require(inspected, "HTTP capabilities adapter was skipped");
}

void receipt_compatibility() {
    auto tokenizer=serve::BpeTokenizer::from_parts({"a","b","<|endoftext|>"},{1,1,3},{},"qwen35");
    HttpConstraintRequests constraints(tokenizer,false);
    MtpServeResult result;
    result.paid_drafts=7; result.chosen_window_rows[4]=3;
    result.final_state_digest="final"; result.final_state_position=8;
    result.prompt_state_digest="prompt"; result.session_json="{}";
    const MtpServeRunner run=[&](const MtpServeRequest&) { return result; };
    MtpBridgeEngine engine(run,64,constraints,false,false,false);
    serve::GenerationJob job; job.prompt={0}; job.max_tokens=1;
    const auto bytes=[](const serve::GenerationStats& stats) {
        auto json=serve::Json::object();
        for(const auto& [key,value]:stats.engine_extra) json.set(key,serve::parse_json(value));
        return json.dump();
    };
    const auto off=bytes(engine.generate(job));
    // Literal historical receipt payload/order, including following fields.
    require(off==R"({"final_state_digest":"final","final_state_position":8,"prompt_state_digest":"prompt","session":{}})",
        "M1 off single HTTP receipt retains historical bytes");
    serve::GenerationStats batch; batch.engine_extra.emplace_back("sentinel","1");
    const auto before=bytes(batch); append_mtp_pool_receipt(batch,result);
    require(bytes(batch)==before,"M1 off batch receipt appends zero bytes");
    result.qsa_mtp_pool_active=true;
    require(bytes(engine.generate(job)).find("\"mtp_paid_drafts\":7")!=std::string::npos,
        "M1 active owner emits receipt fields");
    append_mtp_pool_receipt(batch,result);
    require(bytes(batch).find("\"mtp_chosen_window_rows_histogram\":{\"1\":0,\"2\":0,\"3\":0,\"4\":3")!=std::string::npos,
        "M1 active batch owner emits histogram");
}
std::atomic<bool> headers_seen{false};
std::string request(unsigned port, const std::string& body, const std::string& path="") {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    require(fd >= 0, "socket");
    timeval timeout{5,0};
    ::setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    sockaddr_in address{}; address.sin_family=AF_INET; address.sin_port=htons(static_cast<std::uint16_t>(port));
    address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    if (::connect(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address))) { ::close(fd); return {}; }
    const auto text = (path.empty()?std::string("POST /v1/completions"):"GET "+path)+" HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size())+"\r\n\r\n"+body;
    require(::send(fd,text.data(),text.size(),MSG_NOSIGNAL)==static_cast<ssize_t>(text.size()), "send");
    std::string wire; char buffer[4096];
    for (;;) {
        const auto n=::recv(fd,buffer,sizeof(buffer),0);
        if(n<=0) break;
        wire.append(buffer,static_cast<std::size_t>(n));
        if(wire.find("\r\n\r\n")!=std::string::npos) headers_seen.store(true);
    }
    ::close(fd); return wire;
}
unsigned free_port() {
    const int fd=::socket(AF_INET,SOCK_STREAM,0);
    require(fd>=0,"port socket");
    sockaddr_in address{}; address.sin_family=AF_INET; address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    require(!::bind(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address)),"port bind");
    socklen_t size=sizeof(address);
    require(!::getsockname(fd,reinterpret_cast<sockaddr*>(&address),&size),"port name");
    const auto port=ntohs(address.sin_port); ::close(fd); return port;
}
void run(bool streaming, unsigned failure_kind) {
    Options options;
    options.http_bind="127.0.0.1"; options.http_port=free_port(); options.http_batch=1;
    options.http_model_id="test"; options.context_tokens=64; options.session_management_requested=true;
    options.state_cache_stats=std::make_shared<StateCacheStatsMirror>();
    options.cache_activation->automatic_path=true;
    options.cache_activation->finalized=true;
    options.cache_activation->reason=streaming?"disabled":"insufficient-host-headroom";
    options.cache_activation->source="off";
    auto tokenizer=serve::BpeTokenizer::from_parts({"a","b","<|endoftext|>"},{1,1,3},{},"qwen35");
    const auto model=ModelContract::qwen38_flash_next();
    CompiledSerialExecution compiled;
    QualifiedMtpDraftPlan qualified; ActivatedMtpDraftPlan activated;
    std::vector<std::unique_ptr<MtpBatchRunner::Slot>> slots;
    slots.push_back(std::make_unique<MtpBatchRunner::Slot>());
    MtpBatchRunner runner(options,model,compiled,qualified,activated,{},std::move(slots));
    runner.session_run=[&](const MtpServeRequest& job) {
        MtpServeResult result;
        if(!job.session_operation.empty()) return result;
        if(job.on_admitted) job.on_admitted();
        if(streaming && job.session_id!="healthy") {
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
            while(!headers_seen.load() && std::chrono::steady_clock::now()<deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            require(headers_seen.load(),"post-admission headers");
        }
        if(job.session_id=="local") {
            OutputLogitsChain chain;chain.append(std::nullopt);
            require(!chain.complete(1),"missing row must fail the request");
            result.finish="diagnostic_failure";result.error=chain.error;return result;
        }
        if(job.session_id=="fatal") {
            if(failure_kind == 1U) throw 42;
            if(failure_kind == 2U) throw std::runtime_error("");
            throw std::runtime_error("injected execution failure");
        }
        result.finish="stop"; return result;
    };
    std::atomic<bool> stopped{false}; std::string failure;
    auto serve=make_http_batch_serve(options,"test",{}, {},tokenizer);
    std::thread server([&] {
        try { serve(runner); } catch(const std::exception& e) { failure=e.what(); }
        stopped.store(true);
    });
    // Always join on assertions too; CTest's timeout bounds the original hang.
    struct Join { std::thread& thread; ~Join(){http_serve_stop_requested().store(true); thread.join();} } join{server};
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    std::string healthy;
    while(healthy.empty() && !stopped.load() && std::chrono::steady_clock::now()<deadline) {
        healthy=request(options.http_port,R"({"prompt":[0],"session":"healthy","max_tokens":1})");
        if(healthy.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    require(healthy.find("200 OK")!=std::string::npos,"batch server ready");
    const auto capabilities=request(options.http_port,"","/v1/capabilities");
    require(capabilities.find("cache_policy")!=std::string::npos &&
        capabilities.find(options.cache_activation->reason)!=std::string::npos,
        "decline and OFF policy available in real adapter capabilities");
    require(request(options.http_port,"","/v1/cache/stats").find("200 OK")!=std::string::npos,
        "explicitly enabled session storage retains stats route");
    const auto body=[&](const char* id) {
        return std::string("{\"prompt\":[0],\"max_tokens\":1,\"session\":\"")+id+"\",\"stream\":"+(streaming?"true":"false")+"}";
    };
    headers_seen.store(false);
    const auto local=request(options.http_port,body("local"));
    require(local.find("request final missing output logits row")!=std::string::npos,"local exception reaches client");
    require(request(options.http_port,body("healthy")).find("200 OK")!=std::string::npos,"following request succeeds");
    headers_seen.store(false);
    const auto fatal=request(options.http_port,body("fatal"));
    require(fatal.find(failure_kind ? "engine failure" : "injected execution failure")!=std::string::npos,"fatal exception reaches client");
    const auto shutdown=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(!stopped.load() && std::chrono::steady_clock::now()<shutdown)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(stopped.load() && !failure.empty(),"fatal shutdown completes within bound");
}
void run_policy(bool off) {
    Options options;options.http_bind="127.0.0.1";options.http_port=free_port();options.http_batch=1;
    options.http_model_id="test";options.context_tokens=64;
    options.cache_activation->automatic_path=options.cache_activation->finalized=true;
    options.cache_activation->reason=off?"disabled":"insufficient-host-headroom";
    options.cache_activation->source="off";
    auto tokenizer=serve::BpeTokenizer::from_parts({"a","b","<|endoftext|>"},{1,1,3},{},"qwen35");
    CompiledSerialExecution compiled;QualifiedMtpDraftPlan qualified;ActivatedMtpDraftPlan activated;
    std::vector<std::unique_ptr<MtpBatchRunner::Slot>> slots;
    slots.push_back(std::make_unique<MtpBatchRunner::Slot>());
    const auto model=ModelContract::qwen38_flash_next();
    MtpBatchRunner runner(options,model,compiled,qualified,activated,{},std::move(slots));
    auto serve=make_http_batch_serve(options,"test",{},{},tokenizer);
    std::string failure;
    std::thread server([&] {try {serve(runner);} catch(const std::exception& e) {failure=e.what();}});
    struct Join {std::thread& thread;~Join(){http_serve_stop_requested().store(true);thread.join();}} join{server};
    std::string caps;
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(caps.empty() && std::chrono::steady_clock::now()<deadline) {
        caps=request(options.http_port,"","/v1/capabilities");
        if(caps.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    require(caps.find("200 OK")!=std::string::npos && caps.find("cache_policy")!=std::string::npos &&
        caps.find(options.cache_activation->reason)!=std::string::npos,"storage-free decline/OFF capabilities");
    require(request(options.http_port,"","/v1/cache/stats").find("404")!=std::string::npos,
        "storage-free decline/OFF preserves main unsupported stats route");
}

void run_resident_loopback() {
    Options options;
    options.http_serve = true;
    options.http_port = free_port();
    options.http_model_id = "test";
    options.context_tokens = 64;
    options.pair_form = deploy::resident::Form::layer_pair_serve;
    resolve_http_route(options);
    auto tokenizer = serve::BpeTokenizer::from_parts({"a", "b", "<|endoftext|>"}, {1, 1, 3}, {}, "qwen35");
    auto [front_link, peer_link] = dist::memory_pair();
    deploy::resident::Admission route;
    route.admitted = true;
    route.form = *options.pair_form->requested;
    route.digest = "0123456789abcdef";
    deploy::resident::Session front(0, route, [&](auto out, auto in) { front_link->exchange(out, in); });
    deploy::resident::Session peer(1, route, [&](auto out, auto in) { peer_link->exchange(out, in); });
    using qwen_resident::DecodePair;
    DecodePair runner(0, front, [&](auto bytes) { front_link->send(bytes); }, [&](auto bytes) { front_link->receive(bytes); },
        64, 3, [](auto) { return std::nullopt; }, [](auto) { return std::nullopt; });
    std::vector<std::uint32_t> prompts;
    unsigned peer_steps = 0;
    DecodePair worker(1, peer, [&](auto bytes) { peer_link->send(bytes); }, [&](auto bytes) { peer_link->receive(bytes); },
        64, 3, [&](auto prompt) { prompts.push_back(prompt.back()); return 1U - prompt.back(); },
        [&](auto token) { ++peer_steps; return token; });
    std::exception_ptr peer_error, server_error;
    std::thread server;
    std::thread remote([&] {
        try { require(peer.open(), "peer opened resident session"); worker.serve_peer(); }
        catch (...) { peer_error = std::current_exception(); }
    });
    struct Join {
        std::thread& server;
        std::thread& remote;
        DecodePair& runner;
        dist::Transport& link;
        void finish() {
            http_serve_stop_requested().store(true);
            if (server.joinable()) server.join();
            if (remote.joinable()) {
                try { runner.shutdown(); } catch (...) { link.abort("resident test shutdown"); }
                remote.join();
            }
        }
        ~Join() { finish(); }
    } join{server, remote, runner, *front_link};
    require(front.open(), "rank 0 opened resident session");
    const MtpServeRunner run = [&](const auto& job) { return run_resident_http_request(runner, job); };
    auto serve = make_http_serve(options, "resident test", {}, {}, {}, {}, {}, nullptr, tokenizer);
    server = std::thread([&] {
        try { serve(run, false); } catch (...) { server_error = std::current_exception(); }
    });
    std::string first;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (first.empty() && std::chrono::steady_clock::now() < deadline) {
        first = request(options.http_port, R"({"prompt":[0],"max_tokens":2})");
        if (first.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    require(first.find("200 OK") != std::string::npos, "first resident HTTP request");
    const auto second = request(options.http_port, R"({"prompt":[1],"max_tokens":1})");
    require(second.find("200 OK") != std::string::npos, "second resident HTTP request");
    join.finish();
    if (server_error) std::rethrow_exception(server_error);
    if (peer_error) std::rethrow_exception(peer_error);
    require(prompts == std::vector<std::uint32_t>{0, 1} && peer_steps == 1 && front.epoch() == 1 && peer.epoch() == 1,
            "real HTTP adapter drives peer decode and reopens its epoch");
}

}
int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--moe-expansion") {
        for (const char* key : {"STRIX_BATCH_SERVICE_MS", "STRIX_BATCH_CANCEL_POINTS", "STRIX_BATCH_NEST_ROWS",
                "STRIX_SERVE_WARMUP", "STRIX_DISPATCH_KEEPALIVE_US", "STRIX_HIP_PACKED_SLOTS", "STRIX_QWEN_FLASH_SPEC_OFF"})
            ::setenv(key, "0", 1);
        for (const auto route : {"serial", "single", "private", "auto"}) expansion_capabilities(route);
        return 0;
    }
    receipt_compatibility();
    run_resident_loopback();
    // Explicitly disable every constructor option that can query a device.
    ::setenv("STRIX_BATCH_SERVICE_MS","0",1);
    ::setenv("STRIX_BATCH_CANCEL_POINTS","0",1);
    ::setenv("STRIX_BATCH_NEST_ROWS","0",1);
    run_policy(false);run_policy(true);
    for(bool stream:{false,true}) for(unsigned kind:{0U,1U,2U}) run(stream,kind);
    std::cout<<"batch HTTP session failures PASS\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
