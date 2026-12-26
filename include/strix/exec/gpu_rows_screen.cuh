#pragma once
#ifdef __HIPCC__
#error "the streamed screened head binds the CUDA screen bodies"
#endif
#include "strix/exec/gpu_rows.cuh"
#include "cuda/core/head_screened.cuh"
#include <unordered_map>

namespace strix::exec::gpu_rows {
// Exact screened greedy head over streamed BF16 rows. Pass 1 of the shared
// screen bounds every logit from a resident low-bit plane. The bound holds for
// any FP32 summation order, so it covers matvec<bf16>. A row whose upper bound
// is below the best lower bound cannot be the first maximum or tie it. The
// remaining rows are read from the checkpoint and scored by matvec<bf16>, the
// full head's own kernel, in ascending row order with the full head's rule.
// A pick that cannot be screened reports screened == false and the caller
// runs the full head.
class ScreenedHead {
    using Word = std::uint16_t;
    weight::Slice source;
    unsigned rows, width;
    std::unique_ptr<Buffer<Byte>> plane, scratch;
    std::unique_ptr<Buffer<>> residual, amplitude, input;
    core::screened_head_plan::PlaneView view{};
    core::screened_head::Bound bound{};
    core::screened_head_plan::Grids grids{};
    core::screened_head_plan::LanesLayout layout{};
    unsigned resident = 0;
    std::unordered_map<unsigned, std::vector<Word>> cache;

    core::screened_head_plan::Launch launch() const {
        return {view, bound, {nullptr, rows, width, 0.f}, input->p, scratch->p,
                core::screened_head_plan::kCapacity, 1, width, grids, 1, false, resident};
    }
    const std::vector<Word> &row(unsigned id) {
        if (cache.size() >= core::screened_head_plan::kCapacity)
            cache.clear();
        auto [it, fresh] = cache.try_emplace(id);
        if (fresh) {
            it->second.resize(width);
            weight::Slice tile;
            auto status = weight::subslice(source, {size_t(id) * width * 2, size_t(width) * 2}, tile);
            if (status)
                status = weight::read_slice(tile, std::as_writable_bytes(std::span(it->second)));
            if (!status)
                throw std::runtime_error(status.detail);
        }
        return it->second;
    }

  public:
    struct Pick {
        bool screened = false;
        unsigned id = 0;
        double confidence = 0;
        std::vector<unsigned> ids;
        Vec logits;
    };
    std::uint64_t picks = 0, fallbacks = 0, candidates = 0;

    static size_t device_bytes(unsigned rows, unsigned width, unsigned bits) {
        return size_t(rows) * (core::screened_head::plane_layout(width, bits).row_bytes + 8) +
               core::screened_head_plan::lanes_layout(rows, core::screened_head_plan::kCapacity, 1).bytes;
    }
    // head holds the BF16 rows [rows][width]. Reads them once to build the plane.
    ScreenedHead(const weight::Slice &head, unsigned row_count, unsigned row_width, unsigned bits)
        : source(head), rows(row_count), width(row_width) {
        namespace plan = core::screened_head_plan;
        if (!plan::head_shape_supported(&source, rows, width, bits) ||
            head.range.bytes / 2 / width < rows)
            throw std::invalid_argument("screened head shape");
        std::vector<Word> host(size_t(rows) * width);
        auto status = weight::read_slice(head, std::as_writable_bytes(std::span(host)));
        if (!status)
            throw std::runtime_error(status.detail);
        auto built = plan::plan_resident(host, rows, width, bits);
        if (!built.usable)
            throw std::runtime_error("screened head: nonfinite weight");
        plane = std::make_unique<Buffer<Byte>>(std::span<const Byte>(built.plane.data));
        residual = std::make_unique<Buffer<>>(std::span<const float>(built.plane.residual));
        amplitude = std::make_unique<Buffer<>>(std::span<const float>(built.plane.amplitude));
        layout = plan::lanes_layout(rows, plan::kCapacity, 1);
        scratch = std::make_unique<Buffer<Byte>>(layout.bytes);
        input = std::make_unique<Buffer<>>(width);
        view = plan::make_view(built, plane->p, residual->p, amplitude->p, rows, width, bits);
        bound = built.bound;
        int device = 0;
        check(cudaGetDevice(&device));
        grids = cuda::core::head_screened::default_grids(device);
        check(cuda::core::head_screened::prepare_pass1(launch(), resident));
    }
    Pick pick(Row x, bool confidence = false) {
        namespace plan = core::screened_head_plan;
        if (x.size() != width)
            throw std::invalid_argument("screened head row");
        ++picks;
        Pick result;
        input->put(x);
        auto a = launch();
        check(cuda::core::head_screened::launch_prep(a, nullptr));
        check(cuda::core::head_screened::launch_pass1(a, nullptr));
        plan::State state{};
        check(cudaMemcpy(&state, scratch->p, sizeof state, cudaMemcpyDeviceToHost));
        if (state.flag || !state.lkey) {
            ++fallbacks;
            return result;
        }
        Vec upper(rows);
        check(cudaMemcpy(upper.data(), scratch->p + layout.upper, size_t(rows) * sizeof(float),
                         cudaMemcpyDeviceToHost));
        // Inverse of the screen's order key: the largest lower bound.
        const unsigned bits = state.lkey & 0x80000000U ? state.lkey & 0x7fffffffU : ~state.lkey;
        const float threshold = sf::u2f(bits);
        for (unsigned i = 0; i < rows; ++i)
            if (upper[i] >= threshold)
                result.ids.push_back(i);
        if (result.ids.empty() || result.ids.size() > plan::kCapacity) {
            ++fallbacks;
            result.ids.clear();
            return result;
        }
        std::vector<Word> matrix;
        matrix.reserve(result.ids.size() * width);
        for (auto id : result.ids) {
            auto &words = row(id);
            matrix.insert(matrix.end(), words.begin(), words.end());
        }
        const auto n = unsigned(result.ids.size());
        Buffer<Word> device(matrix);
        Buffer<> out(n);
        matvec<Layout::bf16><<<n, 256>>>(device.p, input->p, out.p, width, n, -1.f);
        result.logits = out.get();
        float peak = -std::numeric_limits<float>::infinity();
        for (unsigned j = 0; j < n; ++j) {
            if (!std::isfinite(result.logits[j])) {
                ++fallbacks;
                return {};
            }
            if (result.logits[j] > peak) {
                peak = result.logits[j];
                result.id = result.ids[j];
            }
        }
        if (confidence) {
            // Every pruned logit is at most its upper bound, so this never overstates.
            double mass = 0;
            size_t next = 0;
            for (unsigned i = 0; i < rows; ++i) {
                bool scored = next < n && result.ids[next] == i;
                mass += std::exp(double(scored ? result.logits[next] : upper[i]) - peak);
                next += scored;
            }
            result.confidence = 1 / mass;
        }
        candidates += n;
        result.screened = true;
        return result;
    }
    unsigned row_count() const { return rows; }
};
} // namespace strix::exec::gpu_rows
