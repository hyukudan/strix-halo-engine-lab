#include "minimax/serve/session_service.hpp"
#include "../../tests/session_replay/legacy_reference.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
using namespace session_fixture;
namespace ms = strix::minimax::serve;
namespace {
void sampling_setting(const char* key, const char* value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value) == 0);
#else
    CHECK((*value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}
struct Counts {unsigned loaded=0,destroyed=0,runtime=0,followed=0,closed=0,failed=0;};
struct Assets final : ms::ServiceAssets {
    Counts& counts;
    bool follower, fail_follow;
    std::optional<int> exit;
    FakeEngine engine{1};
    sv::SessionRuntime owner;
    Assets(Counts& c,const ms::ServePreparation& p,bool follow_failure,bool owner_failure)
        :counts(c),follower(p.opt.rank!=0),fail_follow(follow_failure),
         owner(queue,engine,engine.store,{},hooks(owner_failure)) {
        ++counts.loaded;
        if(p.check_only || !p.session_arguments.empty())exit=4;
        info.model=p.model_id; info.context_tokens=64;info.slots=1;info.transport="host-fixture";
        tokenizer.eos_id=0;
        tokenizer.encode=[](std::string_view){return std::vector<std::uint32_t>{10,11};};
        tokenizer.decode=[](std::span<const std::uint32_t> ids){std::string s;for(auto id:ids)if(id)s+=static_cast<char>(id);return s;};
        tokenizer.stream_bytes=[](std::uint32_t id){return id ? std::string(1,static_cast<char>(id)) : std::string{};};
        session_enabled=p.admin;
        session_admin=p.admin;
        if(session_admin) sessions.tasks.publish_metadata(sv::Json::object(),sv::Json::object());
    }
    sv::SessionHooks hooks(bool fail) {
        auto h=runtime_hooks(engine);
        if(fail)h.idle=[] {throw std::runtime_error("owner failed");};
        h.stopped=[this]{sessions.tasks.close();};
        return h;
    }
    ~Assets() override {++counts.destroyed;}
    std::optional<int> startup() override {return exit;}
    sv::SessionRuntime& runtime() override {++counts.runtime;CHECK(!follower);return owner;}
    int follow() override {++counts.followed;CHECK(follower);if(fail_follow)throw std::runtime_error("follower failed");return 0;}
    void close() noexcept override {++counts.closed;ServiceAssets::close();owner.shutdown();}
    void fail() noexcept override {++counts.failed;close();}
};
struct Result {int code;std::string out,error;};
Result invoke(std::vector<std::string> args,const sv::ServiceFactories& f,const sv::ServeShell& shell={}) {
    std::vector<char*> argv;for(auto& a:args)argv.push_back(a.data());
    std::ostringstream out,error;
    const int code=sv::run(static_cast<int>(argv.size()),argv.data(),f,out,error,shell);
    return {code,out.str(),error.str()};
}
std::vector<std::string> base(const std::string& root,const std::string& model="minimax") {
    return {"serve","--registry-root",root,"--model",model,"--","MODEL_DIR","--rank","0"};
}
std::vector<std::string> with(std::vector<std::string> a,std::initializer_list<std::string> b){a.insert(a.end(),b);return a;}

void default_pair_startup(const std::string& root, const sv::ServiceFactories& factories) {
    bool ready = false;
    sv::ServeShell shell;
    shell.serve = [&](const sv::HttpServerConfig&, sv::HttpHandler handle, sv::SessionRuntime&) {
        Writer health;
        handle({"GET", "/health", "/health"}, health);
        CHECK(health.status == 200);
        ready = true;
    };
    const auto startup = invoke(base(root), factories, shell);
    if (startup.code != 0) throw std::runtime_error("default MiniMax pair startup: " + startup.error);
    CHECK(ready);

    auto args = base(root);
    args.insert(std::find(args.begin(), args.end(), "--"), "--family-inspect");
    const auto served = invoke(args, factories);
    if (served.code != 0) throw std::runtime_error("inspect the default MiniMax config: " + served.error);
    CHECK(served.out.find("app=serve\n") != served.out.npos);
    namespace defaults = strix::minimax::defaults;
    const auto rank = defaults::effective_config(defaults::Cli{}, std::getenv);
    for (const auto* key : {"\nprefill.identity=", "\nprofile_fingerprint="}) {
        const auto start = rank.find(key);
        CHECK(start != rank.npos);
        const auto end = rank.find('\n', start + 1);
        CHECK(end != rank.npos);
        CHECK(served.out.find(rank.substr(start, end - start + 1)) != served.out.npos);
    }
}

void deploy_check(const std::string& root, const std::filesystem::path& fixture,
                  const sv::ServiceFactories& factories) {
    const auto weights = fixture / "model.safetensors";
    const auto spec = fixture / "deploy.toml";
    {
        const std::string header = R"({"embed_tokens.weight":{"dtype":"BF16","shape":[1,6144],"data_offsets":[0,12288]},"lm_head.trellis":{"dtype":"I16","shape":[1,1,16],"data_offsets":[12288,12320]}})";
        std::ofstream file(weights, std::ios::binary);
        const auto size = static_cast<std::uint64_t>(header.size());
        for (unsigned i = 0; i < 8; ++i) file.put(static_cast<char>((size >> (8U * i)) & 255U));
        file << header;
        file.seekp(static_cast<std::streamoff>(8U + size + 12319U));
        file.put('\0');
        CHECK(file.good());
    }
    {
        std::ofstream file(spec);
        file << "schema='strix-deploy-v1'\ncontext=2048\n"
                "devices=[{gfx_target='gfx1151',cu_count=40,mem_total_bytes=137438953472,mem_free_bytes=137438953472,unified=true,source='fixture'},"
                "{gfx_target='gfx1151',cu_count=40,mem_total_bytes=137438953472,mem_free_bytes=137438953472,unified=true,source='fixture'}]\n";
        CHECK(file.good());
    }
    auto args = with(base(root), {"--deploy", spec.string(), "--deploy-check", "--transport", "usb4auto",
                                 "--dspark-mode", "off", "--session-cache", "off"});
    args[6] = fixture.string();
#ifdef _WIN32
    CHECK(_putenv_s("STRIX_DEPLOY_FAKE_MEM_GIB", "128") == 0);
#else
    CHECK(setenv("STRIX_DEPLOY_FAKE_MEM_GIB", "128", 1) == 0);
#endif
    const auto ok = invoke(args, factories);
    CHECK(ok.code == 0 && ok.out.find("\"chosen\":\"pair:") != std::string::npos);
#ifdef _WIN32
    CHECK(_putenv_s("STRIX_DEPLOY_FAKE_MEM_GIB", "1") == 0);
#else
    CHECK(setenv("STRIX_DEPLOY_FAKE_MEM_GIB", "1", 1) == 0);
#endif
    const auto refused = invoke(args, factories);
    CHECK(refused.code == 2 && refused.out.find("no candidate fits the measured per-rank budgets") != std::string::npos);
    std::filesystem::remove(weights);
    std::filesystem::remove(spec);
}
}
int main(int argc,char** argv) {
    try {
        const bool default_pair = argc == 3 && std::string_view(argv[2]) == "--default-pair-startup";
        CHECK(argc == 2 || default_pair);
        const std::string root = argv[1];
        Counts c;bool setup_fail=false,follow_fail=false,owner_fail=false,invalid_assets=false;
        sv::ServiceFactories factories;
        strix::TokenSamplerOptions admitted;
        ms::install_session_service(factories,[&](const ms::ServePreparation& p)->std::unique_ptr<ms::ServiceAssets>{
            admitted = p.sampler_options;
            if(setup_fail)throw std::runtime_error("setup failed");
            auto a=std::make_unique<Assets>(c,p,follow_fail,owner_fail);
            if(invalid_assets)a->tokenizer={};
            return a;
        });
        if (default_pair) {
            default_pair_startup(root, factories);
            CHECK(c.loaded == 1 && c.destroyed == 1 && c.runtime == 1);
            return 0;
        }
        sv::ServiceFactories production;sv::install_service_factories(production);
#ifdef STRIX_EXPECT_MINIMAX_SERVICE
        CHECK(production.find("minimax"));
#else
        CHECK(!production.find("minimax"));
#endif
        for(const auto& id:{"minimax","minimax_m3_1_flash","minimax-m3.1-flash"}) {
            const auto r=invoke({"serve","--registry-root",root,"--model",id,"--inspect"},factories);
            CHECK(r.code==0 && r.out.find("models/minimax-m3.1-flash.toml")!=std::string::npos);
            CHECK(r.out.find("built")!=std::string::npos);
        }
        CHECK(invoke({"serve","--registry-root",root,"--description","models/minimax-m3.1-flash.toml","--inspect"},factories).code==0);
        CHECK(invoke({"serve","--registry-root",root,"--model","minimax","--","--help"},factories).code==0);
        CHECK(invoke(with(base(root),{"--print-effective-config"}),factories).code==0);
        // strix-serve --model minimax-m3.1-flash --device-count 2 resolves native TP2 tensor placement and admits launch.
        {
            const auto inspect_tp2 = invoke({"serve","--registry-root",root,"--model","minimax-m3.1-flash",
                                             "--device-count","2","--print-effective-config"},factories);
            CHECK(inspect_tp2.code == 0);
            CHECK(inspect_tp2.out.find("\"form\":\"tensor\"") != std::string::npos);
            CHECK(inspect_tp2.out.find("\"ranks\":2") != std::string::npos);
            CHECK(inspect_tp2.out.find("\"executed_by\":\"engine\"") != std::string::npos);
            CHECK(factories.find("minimax")->serves_tensor_pair);
        }
        CHECK(c.loaded==0);
        auto entries=strix::model_registry::load((std::filesystem::path(root)/"models/registry.toml").string());
        const auto row=std::find_if(entries.begin(),entries.end(),[](const auto& e){return e.family=="minimax";});
        CHECK(row!=entries.end());
        sv::ServiceSelection invalid{*row,{},root,{"MODEL_DIR"}};
        bool refused=false;
        try {factories.find("minimax")->validate(invalid);}catch(const std::exception&){refused=true;}
        CHECK(refused && c.loaded==0);
        for(const auto& bad:std::vector<std::vector<std::string>>{
            {"--rank","2"},{"--rank","-1"},{"--slots","0"},{"--slots","9"},
            {"--port","65536"},{"--capacity","1x"},{"--max-rows","0"},{"--unknown"},
            {"--dspark-mode","bad"},{"--resume-check-child-layers","0"},
            {"--session-save","A","--session-load","B"},{"--session-generate","-1"},{"--transport"}}) {
            auto a=base(root);a.insert(a.end(),bad.begin(),bad.end());CHECK(invoke(a,factories).code==2);
        }
        CHECK(c.loaded==0);
        CHECK(factories.find("minimax")->sampling_default == strix::SampledAcceptance::coupled);
        sampling_setting("STRIX_MTP_SAMPLED_ACCEPT", "rejection");
        const auto incompatible = invoke(base(root), factories);
        CHECK(incompatible.code == 2 && incompatible.error.find("STRIX_MTP_SAMPLED_ACCEPT") != std::string::npos);
        sampling_setting("STRIX_MTP_SAMPLED_ACCEPT", "");
        sampling_setting("STRIX_MTP_SAMPLED_FORCE_REJECT", "rotate");
        const auto unsupported = invoke(base(root), factories);
        CHECK(unsupported.code == 2 && unsupported.error.find("STRIX_MTP_SAMPLED_FORCE_REJECT") != std::string::npos);
        sampling_setting("STRIX_MTP_SAMPLED_FORCE_REJECT", "");
        CHECK(c.loaded == 0);
        const auto working_dir=std::filesystem::current_path();
        const auto fixture=working_dir/"service-model";
        std::filesystem::create_directories(fixture);
        const auto shipped_root=std::filesystem::absolute(root);
        char legacy_program[] = "strix-minimax-serve";
        char print_effective[] = "--print-effective-config";
        char* legacy_args[] = {legacy_program, print_effective, nullptr};
        std::filesystem::current_path(fixture);
        const int shipped_result=ms::legacy_serve(2, legacy_args, shipped_root);
        const int missing_result=ms::legacy_serve(2, legacy_args, fixture/"missing-registry");
        std::filesystem::current_path(working_dir);
        CHECK(shipped_result==0 && missing_result==2);
        std::filesystem::copy_file(std::filesystem::path(root)/"models/minimax-m3.1-flash.toml",fixture/"minimax-m3.1-flash.toml",std::filesystem::copy_options::overwrite_existing);
        for(const auto& option:{"--print-model-graph","--print-plan"}) {
            auto a=base(root);a[6]=fixture.string();a.push_back(option);CHECK(invoke(a,factories).code==0);
        }
        CHECK(invoke(with(base(root),{"--deploy","missing.toml","--deploy-check"}),factories).code==2);
        CHECK(c.loaded==0);
        sv::ServiceFactories native;
        ms::install_session_service(native);
        const auto unavailable=invoke(base(root),native);
        CHECK(unavailable.code==2 && unavailable.error.find("native execution unavailable")!=std::string::npos);
        sv::ServeShell shell;
        shell.serve=[&](const sv::HttpServerConfig& config,sv::HttpHandler handle,sv::SessionRuntime& owner) {
            CHECK(config.port==0);std::exception_ptr failure;
            std::thread t([&]{try{owner.run();}catch(...){failure=std::current_exception();}});
            try {
                Writer health;handle({"GET","/health","/health"},health);CHECK(health.status==200);
                Writer models;handle({"GET","/v1/models","/v1/models"},models);CHECK(models.body.find("family-id")!=std::string::npos);
                sv::HttpRequest req;req.method="POST";req.path="/v1/completions";
                req.body=R"({"prompt":"hi","max_tokens":3,"temperature":0.7,"return_token_ids":true})";
                Writer rejected;
                handle(req, rejected);
                CHECK(rejected.status == 400 && rejected.body.find("\"param\":\"temperature\"") != std::string::npos);
                req.body=R"({"prompt":"hi","max_tokens":3,"temperature":0,"return_token_ids":true})";
                Writer reply;handle(req,reply);CHECK(reply.status==200);
                CHECK(reply.body.find("[65,66,0]")!=std::string::npos);
                req.path="/admin/sched";req.method="GET";req.body="";
                Writer admin;handle(req,admin);CHECK(admin.status==200);
                req.path="/v1/sessions";
                Writer sessions;handle(req,sessions);CHECK(sessions.status==200);
                req.path="/v1/cache/stats";
                Writer stats;handle(req,stats);CHECK(stats.status==200);
            } catch(...) {owner.shutdown();t.join();throw;}
            owner.shutdown();t.join();if(failure)std::rethrow_exception(failure);
        };
        sampling_setting("STRIX_MTP_SAMPLED_ARGMAX_BELOW", "0.125");
        const auto leader_result = invoke(with(base(root),{"--port","0","--model-id","family-id","--admin"}),factories,shell);
        sampling_setting("STRIX_MTP_SAMPLED_ARGMAX_BELOW", "");
        CHECK(admitted.acceptance == strix::SampledAcceptance::coupled && admitted.request_identity == 1U &&
              admitted.argmax_draft_below == 0.125F && admitted.force_reject_row == strix::TokenSamplerOptions::forced_rejection_off);
        if (leader_result.code != 0) throw std::runtime_error("MiniMax leader service: " + leader_result.error);
        CHECK(c.loaded==1 && c.destroyed==1 && c.runtime==1);
        // Verify --device-count 2 admits native TP2 tensor execution through strix-serve.
        const auto tp2_result = invoke({"serve","--registry-root",root,"--model","minimax-m3.1-flash",
                                        "--device-count","2","--","MODEL_DIR","--rank","0","--port","0",
                                        "--model-id","family-id","--admin"},factories,shell);
        if (tp2_result.code != 0) throw std::runtime_error("MiniMax TP2 service: " + tp2_result.error);
        CHECK(c.loaded==2 && c.destroyed==2 && c.runtime==2);
        auto follower=base(root);follower.back()="1";
        sv::ServeShell forbidden;
        forbidden.serve=[](const sv::HttpServerConfig&,sv::HttpHandler,sv::SessionRuntime&){throw std::runtime_error("follower bound listener");};
        CHECK(invoke(follower,factories,forbidden).code==0);
        CHECK(c.followed==1 && c.runtime==2 && c.destroyed==3);
        follow_fail=true;CHECK(invoke(follower,factories,forbidden).error.find("follower failed")!=std::string::npos);follow_fail=false;
        CHECK(invoke(with(base(root),{"--resume-check","fixture.u32","--check-only"}),factories,forbidden).code==4);
        CHECK(invoke(with(follower,{"--session-prompt","fixture.u32"}),factories,forbidden).code==4);
        CHECK(c.runtime==2 && c.followed==2);
        setup_fail=true;CHECK(invoke(base(root),factories).error.find("setup failed")!=std::string::npos);setup_fail=false;
        invalid_assets=true;CHECK(invoke(base(root),factories).error.find("tokenizer")!=std::string::npos);invalid_assets=false;
        // Actual listener failure closes the actual service, without an owner thread.
        CHECK(invoke(with(base(root),{"--bind","invalid-bind-address"}),factories).code==2);
        CHECK(c.failed>0);
        owner_fail=true;
        const auto owner_result=invoke(with(base(root),{"--port","0"}),factories);
        if (owner_result.code != 2 || owner_result.error.find("owner failed") == std::string::npos)
            throw std::runtime_error("MiniMax owner failure: " + owner_result.error);
        owner_fail=false;
        sv::ServeShell handler_failure;
        handler_failure.serve=[](const sv::HttpServerConfig&,sv::HttpHandler handle,sv::SessionRuntime&) {
            struct ThrowWriter final : sv::HttpResponseWriter {
                void send(int,std::string_view,std::string_view,const std::vector<std::pair<std::string,std::string>>&) override {throw std::runtime_error("handler failed");}
                bool begin_stream(int,std::string_view,const std::vector<std::pair<std::string,std::string>>&) override {return false;}
                bool write(std::string_view) override {return false;}void end_stream() override{}bool client_gone() const override{return false;}
            } w;
            handle({"GET","/health","/health"},w);
        };
        CHECK(invoke(base(root),factories,handler_failure).code==2);
        CHECK(c.loaded==c.destroyed);
        const unsigned loaded_before_deploy_check = c.loaded;
        deploy_check(root, fixture, factories);
        CHECK(c.loaded == loaded_before_deploy_check);
        std::cout<<"MiniMax real service host checks passed\n";return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
