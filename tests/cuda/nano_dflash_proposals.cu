// Standalone CUDA proposal check. Link src/core/sha256.cpp and supply a K4 bundle.
#include "strix/models/nemochonk/nano_dflash_cuda.cuh"
#include "nano_dflash_driver.hpp"
#include <iostream>

int main(int argc, char** argv) {
    namespace df = strix::models::nemochonk::nano_dflash;
    namespace rows = strix::exec::gpu_rows;
    if (argc != 2) return 2;
    const auto runtime = df::DFlashRuntime::open(argv[1]);
    const auto v = runtime.view();
    df::cuda_block::Draft draft(runtime);
    std::vector<float> taps(v.taps), scratch(df::k4_workspace(v));
    rows::Buffer<float> input(v.taps);
    rows::Buffer<unsigned> token(1), output(4);
    for (unsigned anchor : {17U, 999U}) {
        for (size_t i = 0; i < v.taps; ++i)
            taps[i] = float(int((i * 13 + anchor) % 101) - 50) / 32.f;
        input.put(taps);
        token.put({&anchor, 1});
        unsigned ref[4], ids[4];
        if (!df::draft_k4_fast(v, taps.data(), anchor, scratch.data(), scratch.size(), ref)) return 2;
        for (unsigned k = 1; k <= 4; ++k) {
            output.zero();
            draft.launch(input.p, token.p, output.p, k, nullptr);
            rows::check(cudaMemcpy(ids, output.p, sizeof(ids), cudaMemcpyDeviceToHost));
            for (unsigned j = 0; j < 4; ++j) {
                if (ids[j] != (j < k ? ref[j] : 0U)) {
                    std::cerr << "K=" << k << " slot " << j << " CPU " << ref[j] << " GPU " << ids[j] << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "DFlash CUDA prefixes match CPU\n";
}
