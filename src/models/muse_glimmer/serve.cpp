#include <Python.h>
#include "strix/core/profile_name.hpp"
#ifdef MUSE_DIST
#include "strix/dist/communicator.hpp"
#include "strix/dist/open_transport.hpp"
#endif
#include <charconv>
#include "muse_cohort.hpp"
#include "reference.hpp"
#include "strix/models/muse_glimmer/plan.hpp"
#include "strix/models/muse_glimmer/vision.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/http_server.hpp"
#include <fstream>
#include <iostream>
#include <thread>

namespace {
using namespace strix;
using namespace models::muse_glimmer;

class Renderer {
    PyThreadState* state_;
    PyObject* render_;
public:
    explicit Renderer(const std::filesystem::path& dir, bool frame_image_tokens = false) {
        std::ifstream in(dir/"chat_template.jinja",std::ios::binary);
        if (!in) throw std::runtime_error("missing chat template");
        std::string source(std::istreambuf_iterator<char>{in},{});
        if (frame_image_tokens) {
            const std::string needle = "{{- '<|patch|>' -}}";
            const std::string repl = "{{- '<|image_start|><|patch|><|image_end|>' -}}";
            if (auto p = source.find(needle); p != std::string::npos)
                source.replace(p, needle.size(), repl);
        }
        Py_Initialize();
        auto* globals = PyModule_GetDict(PyImport_AddModule("__main__"));
#ifdef MUSE_PYTHONPATH
        auto* path = PyUnicode_FromString(MUSE_PYTHONPATH);
        PyList_Insert(PySys_GetObject("path"),0,path);
        Py_DECREF(path);
#endif
        auto* text = PyUnicode_FromStringAndSize(source.data(),static_cast<Py_ssize_t>(source.size()));
        if (!text) throw std::runtime_error("invalid chat template encoding");
        PyDict_SetItemString(globals,"source",text);
        Py_DECREF(text);
        if (PyRun_SimpleString(R"PY(
import datetime, json, re
from jinja2.sandbox import ImmutableSandboxedEnvironment
template = ImmutableSandboxedEnvironment().from_string(re.sub(r"{%- (?:end)?generation -?%}", "", source))
def reject(reason):
    raise ValueError(reason)
def render(payload):
    return template.render(**json.loads(payload), bos_token="<|begin_of_text|>",
                           current_date=datetime.date.today().isoformat(), raise_exception=reject)
)PY") != 0) throw std::runtime_error("cannot initialize Jinja2");
        render_ = PyDict_GetItemString(globals,"render");
        state_ = PyEval_SaveThread();
    }
    ~Renderer() {
        PyEval_RestoreThread(state_);
        Py_FinalizeEx();
    }
    std::string operator()(const serve::ChatTemplateInput& input) const {
        auto payload = serve::Json::object();
        payload.set("messages",input.messages);
        if (!input.tools.is_null()) payload.set("tools",input.tools);
        payload.set("add_generation_prompt",input.add_generation_prompt);
        if (input.reasoning_effort) payload.set("reasoning_effort",*input.reasoning_effort);
        if (input.enable_thinking) payload.set("enable_thinking",*input.enable_thinking);
        auto json = payload.dump();
        struct Lock {
            PyGILState_STATE state = PyGILState_Ensure();
            ~Lock() { PyGILState_Release(state); }
        } lock;
        std::unique_ptr<PyObject,decltype(&Py_DecRef)> result(
            PyObject_CallFunction(render_,"s",json.c_str()),Py_DecRef);
        Py_ssize_t size = 0;
        const char* data = result ? PyUnicode_AsUTF8AndSize(result.get(),&size) : nullptr;
        if (!data) {
            PyErr_Clear();
            throw serve::ChatTemplateError("Muse template rejected input");
        }
        return {data,static_cast<std::size_t>(size)};
    }
};
}

int main(int argc, char** argv) try {
    std::filesystem::path model,draft;
    serve::HttpServerConfig http;
    bool check = false, plain = false, no_vision = false;
    unsigned slots = 1, rank = 0, context = 16384;
    bool ranked = false, device_target = false, adaptive = false, wide = false, tensor = false;
    std::optional<WindowPrices> prices;
    std::string address, tier = "exact";
    auto number = [](std::string_view text, unsigned limit) {
        unsigned n = 0;
        auto [end,error] = std::from_chars(text.data(),text.data()+text.size(),n);
        if (error!=std::errc{} || end!=text.data()+text.size() || n>limit)
            throw std::invalid_argument("invalid numeric argument");
        return n;
    };
    for (int i=1; i<argc; ++i) {
        const std::string arg = argv[i];
        if (arg=="--adaptive-draft") { adaptive=true; continue; }
#ifdef STRIX_PACKED_ROWS_SM120
        if (arg=="--experimental-tensor") { tensor=true; continue; }
#endif
        if (arg=="--wide-prefill") { wide=true; continue; }
        if (arg=="--device-target") { device_target=true; continue; }
        if (arg=="--no-drafter") { plain = true; continue; }
        if (arg=="--no-vision") { no_vision = true; continue; }
        if (arg=="--check-template") { check = true; continue; }
        if (++i==argc) throw std::invalid_argument("missing value for "+arg);
        const std::string value = argv[i];
        if (arg=="--model") model = value;
        else if (arg=="--window-ms") {
            if (value=="auto") {
                prices=WindowPrices{};
                adaptive=true;
                continue;
            }
            prices=read_window_prices(value);
            adaptive=true;
        }
        else if (arg=="--drafter") draft = value;
        else if (arg=="--port") http.port = static_cast<std::uint16_t>(number(value,65535));
        else if (arg=="--host" || arg=="--bind") http.bind_address = value;
        else if (arg=="--slots") slots = number(value,65535);
        else if (arg=="--context") context = number(value,1048576);
        else if (arg=="--rank") { rank = number(value,1); ranked = true; }
        else if (arg=="--peer") address = value;
        else if (arg=="--profile") {
            const auto requested = profile::parse(value);
            if (requested==profile::Name::quality) throw std::invalid_argument("Muse has no loop profile");
            tier = requested==profile::Name::standard ? "exact" : profile::name(requested);
        }
        else throw std::invalid_argument("unsupported reference option "+arg+" "+value);
    }
    if (model.empty()) throw std::invalid_argument("--model DIRECTORY required");
    if (!slots || ranked != !address.empty() || (ranked && !device_target && slots != 1))
        throw std::invalid_argument("use positive slots and both --rank and --peer for TP2 (multi-slot TP2 requires --device-target)");
    if (plain && !draft.empty()) throw std::invalid_argument("choose --drafter or --no-drafter");
    if (!plain && draft.empty()) {
        auto sibling = model.lexically_normal();
        if (sibling.filename().empty()) sibling = sibling.parent_path();
        sibling += "-assistant";
        if (std::filesystem::is_regular_file(sibling/"model.safetensors")) draft = sibling;
    }
    std::unique_ptr<dist::Transport> peer;
    dist::DeviceExchange* direct=nullptr;
#ifdef MUSE_DIST
    dist::OpenedTransport opened;
#endif
    if (ranked) {
#ifdef MUSE_DIST
        if (address=="usb4gpu" || address=="usb4auto") {
            if (!device_target) throw std::invalid_argument("USB4 requires --device-target");
            dist::PairOptions options;
            options.replay_coherent=address=="usb4gpu";
            opened=dist::open_pair(address,rank,options);
            std::cerr << opened.receipt << '\n';
            if (address=="usb4gpu" && !opened.direct) throw std::runtime_error("USB4 direct unavailable");
            direct=opened.direct.get();
            peer=std::move(opened.host);
        } else {
            const auto colon = address.rfind(':');
            if (colon==address.npos || !colon) throw std::invalid_argument("expected HOST:PORT");
            const auto port = static_cast<std::uint16_t>(number(address.substr(colon+1),65535));
            if (!port) throw std::invalid_argument("invalid peer port");
            constexpr auto timeout = std::chrono::minutes(30);
            peer = rank ? dist::tcp_connect(address.substr(0,colon),port,timeout) : dist::tcp_listen(port,timeout);
        }
        if (rank) {
            auto follower = reference_engine(model,draft,peer.get(),rank,device_target,direct,false,wide,std::nullopt,false,tier=="turbo");
            run_peer(*follower);
            return 0;
        }
#else
        throw std::invalid_argument("TP2 requires strix_dist");
#endif
    }
    const bool want_vision = !no_vision && !ranked && device_target && slots == 1;
    std::unique_ptr<MuseVisionStack> vision_stack;
    if (want_vision) {
        vision_stack = make_muse_vision_stack(model, /*use_cuda=*/true);
        if (vision_stack) std::cerr << "Muse vision enabled (lazy load on first image)\n";
    }
    Renderer render(model, vision_stack != nullptr);
    auto bpe = tokenizer(model);
    if (check) {
        serve::ChatTemplateInput request;
        request.messages = serve::parse_json(R"([{"role":"user","content":"Hello"}])");
        request.reasoning_effort = "low";
        auto text = render(request);
        if (!text.ends_with("<|start|>assistant") || text.find("Reasoning strength: 8.")==text.npos ||
            bpe->decode(bpe->encode(text))!=text) throw std::runtime_error("template mismatch");
        return 0;
    }
    if (prices && !(*prices)[1] && draft.empty())
        throw std::invalid_argument("--window-ms auto requires a drafter");
    std::cerr << (tensor?"Muse experimental tensor v2, ":"Muse BASE, ") << slots << " slot(s), draft "
              << (draft.empty() ? "off" : draft.string()) << '\n';
    if ((adaptive || wide) && !device_target) throw std::invalid_argument("device options require --device-target");
    if (tensor && (!device_target || tier!="turbo"))
        throw std::invalid_argument("--experimental-tensor requires --device-target --profile turbo");
    auto engine = reference_engine(model,draft,peer.get(),rank,device_target,direct,adaptive,wide,prices,tensor,tier=="turbo");
    const bool use_cohort = device_target && slots > 1;
    std::vector<std::unique_ptr<serve::GenerationEngine>> extra;
    if (!use_cohort)
        for (unsigned i=1; i<slots; ++i) extra.push_back(reference_slot(*engine));
    serve::GenerationQueue queue;
    serve::ApiConfig config;
    config.model_id = "Muse-Glimmer-1.5-30B";
    config.engine_description = use_cohort ? "Muse GPU shared-weight cohort"
        : device_target ? "Muse experimental GPU target" : "Muse reference, host attention and GPU projections";
    config.default_temperature = 0;
    config.http_slots = slots;
    config.profile_name = tier;
    config.reference_class = "BASE";
    config.reasoning_end_marker = "<|eom|>";
    config.reasoning_closure_suffix = "<|start|>assistant";
    if (tensor) {
        config.reference_class = "TURBO";
        config.engine_description += " (experimental CUDA tensor v2, unqualified)";
        std::cerr << "experimental CUDA tensor v2, quality gate pending\n";
    } else if (tier!="exact") {
        if (tier=="turbo" && ranked && device_target) {
            config.reference_class = "TURBO";
            config.engine_description += " (turbo TP2 prefill wire)";
        } else {
            config.engine_description += " (no qualified speed levers, using BASE arithmetic)";
            std::cerr << tier << ": no qualified speed levers, using BASE arithmetic\n";
        }
    }
    config.stop_tokens = {200001,200008};
    config.chat_renderer = std::cref(render);
    config.tool_call_marker = "<atem:function_calls>";
    config.output_parser = [](const std::string& text,bool,const serve::Json& tools) {
        return parse_turn(text,tools);
    };
    if (vision_stack && vision_stack->bridge) {
        config.vision.adapters.push_back(vision_stack->bridge);
        config.vision.chat_keep_media_part = true;
    }
    using CohortBackendPtr = std::unique_ptr<serve::FixedKvCohort<MuseCohortDecoder<BatchOps>>>;
    CohortBackendPtr cohort_backend;
    std::unique_ptr<serve::CohortSession> cohort_session;
    std::uint64_t api_context = engine->context_tokens();
    if (use_cohort) {
        auto* ops = batch_ops(*engine);
        if (!ops) throw std::logic_error("Muse engine missing BatchOps");
        MuseCohortConfig mcfg{slots, context, ops->draft_block_rows(), !draft.empty(), 0U, ops->cohort_tile_rows()};
        cohort_backend = make_muse_cohort(*ops, mcfg);
        auto cohort_cfg = muse_cohort_config(mcfg, ops->has_drafter(), ops->prompt_tile_rows());
        cohort_session = std::make_unique<serve::CohortSession>(queue, *cohort_backend, std::move(cohort_cfg));
        cohort_session->configure_api(config);
        api_context = context;
    }
    serve::ApiService api(config,bpe,queue,api_context,engine->supports_sampling());
    serve::HttpServer server(http,[&](const auto& req,auto& res) { api.handle(req,res); });
    server.listen();
    std::cout << config.engine_description << " listening on " << server.port() << std::endl;
    std::vector<std::jthread> workers;
    try {
        if (cohort_session) {
            workers.emplace_back([&] {
                try { cohort_session->runtime().run(); }
                catch (...) { queue.shutdown(); }
            });
        } else {
            workers.emplace_back([&] { queue.run(*engine); });
            for (auto& slot : extra) workers.emplace_back([&,ptr=slot.get()] { queue.run(*ptr); });
        }
        server.serve();
    }
    catch (...) { queue.shutdown(); throw; }
    queue.shutdown();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
