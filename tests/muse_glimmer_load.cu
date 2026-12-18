#include "muse_glimmer_fixture.hpp"
#include "models/muse_glimmer/resident.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    using namespace strix::models::muse_glimmer;
    if (argc == 2 && std::string_view(argv[1]) == "--fixture") {
        muse_fixture::Fixture fixture;
        Resident model(fixture.checkpoint);
        if (model.bytes() != 512) throw std::runtime_error("unexpected allocation");
        for (const auto& item : fixture.checkpoint.files) {
            const auto view = model.tensor(item.first);
            std::array<std::uint8_t,256> bytes{};
            if (view.size() != bytes.size()) throw std::runtime_error("resident extent");
#if defined(__HIPCC__)
            strix::device::native::check(hipMemcpy(bytes.data(),view.data(),bytes.size(),hipMemcpyDeviceToHost),"download");
#else
            strix::device::native::check(cudaMemcpy(bytes.data(),view.data(),bytes.size(),cudaMemcpyDeviceToHost),"download");
#endif
            for (unsigned i = 0; i < bytes.size(); ++i)
                if (bytes[i] != (item.first == muse_fixture::a ? i : 255-i)) throw std::runtime_error("resident bytes");
        }
        model.split_columns(muse_fixture::a,8);
        std::array<std::uint8_t,256> split{};
#if defined(__HIPCC__)
        strix::device::native::check(hipMemcpy(split.data(),model.tensor(muse_fixture::a).data(),256,hipMemcpyDeviceToHost),"split");
#else
        strix::device::native::check(cudaMemcpy(split.data(),model.tensor(muse_fixture::a).data(),256,cudaMemcpyDeviceToHost),"split");
#endif
        for (unsigned i=0; i<256; ++i)
            if (split[i] != (i%128)/16*32+(i/128)*16+i%16) throw std::runtime_error("TP2 byte order");
        for (unsigned rank=0; rank<2; ++rank) {
            Resident local(fixture.checkpoint,rank);
            for (const auto& name : {muse_fixture::a,muse_fixture::b}) {
                const auto bytes = local.tensor(name);
                if (bytes.size()!=128) throw std::runtime_error("rank extent");
                std::array<std::uint8_t,128> result{};
                namespace gpu = strix::device::native;
                gpu::copy(result.data(),bytes.data(),result.size(),gpu::device_to_host,nullptr);
                gpu::synchronize(nullptr);
                for (unsigned i=0; i<128; ++i) {
                    const unsigned expected = name==muse_fixture::a ? split[rank*128+i] : 255-rank*128-i;
                    if (result[i]!=expected) throw std::runtime_error("rank partition bytes");
                }
            }
        }
        return 0;
    }
    if (argc != 2 && argc != 3) throw std::invalid_argument("usage: muse_glimmer_load TARGET [DRAFT]");
    const auto plan = inspect(argv[1]);
    const Resident target(target_checkpoint(argv[1],plan));
    std::cout << "target resident bytes " << target.bytes() << '\n';
    if (argc == 3) {
        const Resident draft(draft_checkpoint(argv[2],plan.nvfp4));
        std::cout << "draft resident bytes " << draft.bytes() << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
