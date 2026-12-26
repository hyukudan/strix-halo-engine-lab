#include "nemochonk/reference.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    strix::nemochonk::Reference model(argv[1]);
    strix::weight::PlanarFile file(argv[2], strix::nemochonk::block_bytes);
    auto draft = model.load_mtp();
    if (draft.layer.size() != 2068 ||
        !std::ranges::all_of(draft.fusion, [](float x) { return std::isfinite(x); }))
        return 3;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (auto id : {1U, 35909U}) {
        auto lanes = model.layer0(id);
        auto block = model.layer5(lanes, file.bytes());
        for (auto v : {&lanes, &block})
            out.write(reinterpret_cast<const char *>(v->data()),
                      static_cast<std::streamsize>(v->size() * sizeof(float)));
    }
    out.close();
}
