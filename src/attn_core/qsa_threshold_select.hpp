#pragma once

namespace qsa_flash {

struct ThresholdScoreOutput {
    unsigned* selected;
    unsigned visible;
};

template <unsigned Rows>
__global__ __launch_bounds__(kSelectThreads) void index_threshold_sample_cut(
    const ScoreGroup<Rows>* groups, ThresholdScoreState* states, unsigned topk) {
    __shared__ unsigned histogram[radix3::kBins], waves[kSelectThreads / 32U];
    __shared__ unsigned found_digit, found_need, found_count;
    const radix3::Lds<kSelectThreads> scratch{histogram, waves, &found_digit, &found_need, &found_count};
    const unsigned row = blockIdx.x, r = row % Rows, tid = threadIdx.x;
    const auto& views = groups[row / Rows].views;
    // A mixed slice's other rows (qsa-threshold-mixed-v1) wrote no sample: reject them for the fallback pass.
    if (!threshold_plan::admitted(views.blocks[r], topk)) {
        if (tid == 0U) states[row] = {~0U, 0U};
        return; // uniform for the workgroup
    }
    const unsigned blocks = views.blocks[r], n = threshold_plan::sample_count(blocks);
    auto* const candidates = views.block_scores[r];
    const auto* const sample = candidates + 2U * threshold_plan::capacity;
    unsigned prefix = 0U, mask = 0U, need = threshold_plan::sample_rank(blocks, topk);
    (void)radix3::radix_prefix(scratch, [&](unsigned i) { return sample[i]; }, n, prefix, mask, need);
    unsigned count = 0U;
    for (unsigned base = 0U; base < n; base += kSelectThreads) {
        const unsigned i = base + tid;
        const float score = i < n ? sample[i] : -INFINITY;
        const bool keep = threshold_plan::keep(score, radix3::order_key(score), prefix);
        unsigned accepted = 0U;
        const unsigned slot = count + radix3::scan<kSelectThreads>(keep ? 1U : 0U, waves, accepted) - 1U;
        if (keep && slot < threshold_plan::capacity) {
            candidates[slot] = score;
            candidates[threshold_plan::capacity + slot] = static_cast<float>(threshold_plan::sample_block(i));
        }
        count += accepted;
    }
    if (tid == 0U) states[row] = {count > threshold_plan::capacity ? ~0U : prefix, count};
}

// Count admission is the certificate: every omitted score is below the inclusive
// cutoff, so K surviving scores suffice. A bitmap emits the winners in causal order
// independently of the order in which the score CTAs reserved their slots.
template <unsigned Rows>
__global__ __launch_bounds__(kSelectThreads) void index_threshold_select(
    const ScoreGroup<Rows>* groups, const ThresholdScoreState* states,
    const ThresholdScoreOutput* outputs, unsigned ratio, unsigned topk) {
    const unsigned row = blockIdx.x, r = row % Rows, tid = threadIdx.x;
    const auto& group = groups[row / Rows];
    const auto output = outputs[row];
    auto* const scores = group.views.block_scores[r];
    const unsigned count = states[row].count;
    if (!threshold_plan::accepted(count, topk)) {
        // A mixed slice's short rows keep every visible token (select_rows_kernel's identity list).
        if (output.visible / ratio <= topk) {
            for (unsigned index = tid; index < output.visible; index += kSelectThreads) output.selected[index] = index;
            return;
        }
        select_blocks_parallel_body(scores, group.views.blocks[r], topk, ratio, output.visible,
            output.selected, GraphSelectionArguments{});
        return;
    }

    __shared__ unsigned histogram[radix3::kBins], waves[kSelectThreads / 32U];
    __shared__ unsigned found_digit, found_need, found_count;
    __shared__ unsigned winners[threshold_plan::maximum_blocks / 32U];
    const radix3::Lds<kSelectThreads> scratch{histogram, waves, &found_digit, &found_need, &found_count};
    const auto* const blocks = scores + threshold_plan::capacity;
    const unsigned complete = group.views.blocks[r], words = (complete + 31U) / 32U;
    for (unsigned i = tid; i < words; i += kSelectThreads) winners[i] = 0U;
    __syncthreads();
    unsigned prefix = 0U, mask = 0U, need = topk, tie_prefix = 0U, tie_mask = 0U;
    if (count > topk) {
        (void)radix3::radix_prefix(scratch, [&](unsigned i) { return scores[i]; }, count, prefix, mask, need);
        if (found_count > need) {
            (void)radix3::radix_prefix(scratch, [&](unsigned i) {
                if ((radix3::order_key(scores[i]) & mask) != prefix) return -INFINITY;
                return static_cast<float>(threshold_plan::maximum_blocks) - blocks[i];
            }, count, tie_prefix, tie_mask, need);
        }
    }
    for (unsigned i = tid; i < count; i += kSelectThreads) {
        const unsigned key = radix3::order_key(scores[i]) & mask;
        const unsigned block = static_cast<unsigned>(blocks[i]);
        const unsigned tie_key = radix3::order_key(static_cast<float>(threshold_plan::maximum_blocks - block));
        if (key > prefix || (key == prefix && (tie_key & tie_mask) >= tie_prefix))
            atomicOr(&winners[block / 32U], 1U << (block % 32U));
    }
    __syncthreads();
    unsigned emitted = 0U;
    for (unsigned base = 0U; base < words; base += kSelectThreads) {
        const unsigned word = base + tid;
        unsigned bits = word < words ? winners[word] : 0U;
        const unsigned local_count = static_cast<unsigned>(__popc(bits));
        unsigned total = 0U;
        unsigned slot = emitted + radix3::scan<kSelectThreads>(local_count, waves, total) - local_count;
        while (bits) {
            const unsigned block = word * 32U + static_cast<unsigned>(__ffs(static_cast<int>(bits))) - 1U;
            for (unsigned i = 0U; i < ratio; ++i) output.selected[slot * ratio + i] = block * ratio + i;
            ++slot;
            bits &= bits - 1U;
        }
        emitted += total;
    }
    for (unsigned token = complete * ratio + tid; token < output.visible; token += kSelectThreads)
        output.selected[topk * ratio + token - complete * ratio] = token;
}

// form: the scorer's schedule and accumulate traits (sparse_block_indexer_wmma.hpp); the sampled cut, the candidate
// list and the selection are the same for every form.
template <unsigned Rows>
void launch_index_score_threshold(const ScoreGroup<Rows>* groups, const void* keys, bool packed, unsigned count,
    unsigned max_blocks, ThresholdScoreState* states, const ThresholdScoreOutput* outputs, unsigned ratio,
    unsigned topk, hipStream_t stream, score_form::Form form = {}) {
    using Tile = QsaPanelScoreTile;
    const unsigned sample = threshold_plan::sample_count(max_blocks), strips = Tile::strips(max_blocks, packed);
    const auto score = [&]<PanelScoreOutput Output>(unsigned count_strips, unsigned strips_per_cta) {
        with_index_score_form(form, packed, [&]<bool Packed, score_form::Schedule S, score_form::Accumulate A>() {
            const auto chunks = (count_strips + strips_per_cta - 1U) / strips_per_cta;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(index_score_wmma_threshold_kernel<Rows, Packed, Output, S, A>),
                dim3(count * score_form::ctas_per_group(Rows, S), chunks), dim3(128), 0, stream, keys, groups,
                strips_per_cta, states, topk);
        });
    };
    score.template operator()<PanelScoreOutput::sample>(Tile::strip_count(sample), strips);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(index_threshold_sample_cut<Rows>),
        dim3(count * Rows), dim3(kSelectThreads), 0, stream, groups, states, topk);
    score.template operator()<PanelScoreOutput::candidates>(Tile::strip_count(max_blocks) - Tile::strip_count(sample), strips);
    // Few panels should need replay. Give each CTA more strips to reduce the
    // empty grid cost while keeping the same score operation for failed rows.
    score.template operator()<PanelScoreOutput::fallback>(Tile::strip_count(max_blocks), 32U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(index_threshold_select<Rows>),
        dim3(count * Rows), dim3(kSelectThreads), 0, stream, groups, states, outputs, ratio, topk);
}

} // namespace qsa_flash
