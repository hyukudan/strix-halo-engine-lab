#include "strix/device/hip_gate.hpp"
#include "gemma4/engine/api.hpp"
#include "gemma4/engine/runtime.hpp"
#include "gemma4/engine/deployment.hpp"
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
#include "gemma4/engine/pair.hpp"
#include "strix/pair/link.hpp"
#endif
#include <cstdlib>
#include <memory>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    // Start gate: resolves the declared device (--devices FILE, --device-id ID, STRIX_DEVICES, STRIX_DEVICE), refuses an
    // excluded or undeclared one and prints the "device:" receipt line. Without a declaration the single integrated
    // GPU of a node keeps working (declared=implicit).
    strix::device::bind_hip_main(argc, argv);
    namespace e = strix::gemma4::engine;
    try {
        // A --deploy spec pinning a staged topology (pipeline | disaggregated) selects the two-node route: rank 1
        // serves HTTP and decodes, rank 0 runs the prompt stage of every announced prompt (engine/pair.hpp).
        if (e::deploy_pins_pair(argc,argv)) e::select_pair_route();
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
        std::vector<char*> pair_arguments;
        if (e::pair_route_selected()) pair_arguments = strix::pair::strip_flags(argc,argv,"STRIX_G4_PAIR",false);
#endif
        auto prepared=e::prepare_serve(argc,argv);
        if(prepared.exit_code){std::cout<<prepared.output;return *prepared.exit_code;}
        auto& options=prepared.options;
        auto& deployment=prepared.deployment;
        e::Runtime runtime(options);
        if (options.inspect) {
            const auto slots = e::serve_slots(prepared.deployment_slots);
            std::cout << e::effective_config(*runtime.backend, options.request, bool(runtime.drafts), slots).dump() << '\n';
            return 0;
        }
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
        std::unique_ptr<e::PairDecoder> pair_decoder;
        if (e::pair_route_selected()) {
            if (strix::pair::env_rank("STRIX_G4_PAIR") == 0U) {
                std::cerr << "Gemma 4 pair prompt stage ready\n";
                return e::run_pair_stage(options,runtime,{},[](strix::serve::Json receipt) {
                    std::cerr << "g4-pair stage: " << receipt.dump() << '\n'; });
            }
            pair_decoder = std::make_unique<e::PairDecoder>(options,runtime);
        }
#endif
        if (!runtime.tokenizer) throw std::invalid_argument("serve requires --tokenizer");
        // Explicit --streams and deployment placement reach the API's slot count.
        e::Api api(*runtime.backend,runtime.tokenizer,runtime.drafts,options.request.dflash,"nemotron-bolt-e4b",options.request,deployment,
                   e::Api::Owner::standalone,{},prepared.deployment_slots);
        strix::serve::HttpServerConfig config; config.bind_address = options.bind; config.port = options.port;
        strix::serve::HttpServer server(config,[&](const auto& request, auto& writer) { api.handle(request,writer); });
        server.listen(); std::cerr << "Gemma 4 service ready\n"; server.serve();
        return 0;
    } catch (const std::exception& error) { std::cerr << "gemma4 serve: " << error.what() << '\n'; return 1; }
}
