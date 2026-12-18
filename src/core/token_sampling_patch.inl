// Sparse target edits on the producer stream, before filtering and normalization.
__global__ void patch_target_logits(float* row, unsigned vocabulary, LogitPatch patch) {
    const unsigned i = threadIdx.x;
    if (patch.force < vocabulary) {
        if (i == 0) row[patch.force] = 1.0e6F;
    } else if (i < patch.size && patch.entries[i].token < vocabulary) {
        row[patch.entries[i].token] += patch.entries[i].delta;
    }
}
