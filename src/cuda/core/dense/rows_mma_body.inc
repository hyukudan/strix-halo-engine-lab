// Shared scalar MMA tile schedule and descriptor-row stripe.
    constexpr int U = F == WeightFormat::bf16 || compact_q8<F, NT> ? 4 : 8;
    constexpr std::size_t kRed = (FUSED ? 2 : 1) * 8 * NT * 128 * sizeof(float), kStg = F == WeightFormat::q8_0 ? 8 * stage_vectors<F, NT> * 16 : 0;
    __shared__ __align__(16) unsigned char smem[kRed > kStg ? kRed : kStg];
    float(*red)[8][NT * 128] = reinterpret_cast<float(*)[8][NT * 128]>(smem);
    uint4* stg = reinterpret_cast<uint4*>(smem) + warp_id_of(threadIdx.x) * stage_vectors<F, NT>;
    pdl_trigger();
    const std::uint32_t tile = blockIdx.x * OT;  // OT consecutive tiles of one projection
    const void* wsel = ma.w[0];
    float* y = ma.y[0];
    std::uint32_t start = 0, out = ma.out[0];
#ifdef STRIX_MMA_TILE_BODY_SP4
    int exponent = args.base[0];
#endif
#pragma unroll
    for (int j = 0; j < kMmaMaxMulti - 1; ++j) {
        if (tile >= ma.tile_end[j]) {
            start = ma.tile_end[j];
            wsel = ma.w[j + 1];
            y = ma.y[j + 1];
            out = ma.out[j + 1];
#ifdef STRIX_MMA_TILE_BODY_SP4
            exponent = args.base[j + 1];
#endif
        }
    }
    const std::uint32_t o0 = (tile - start) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
#ifdef STRIX_MMA_TILE_BODY_SP4
    STRIX_MMA_TILE_BODY_WEIGHT(true, exponent)
#else
    STRIX_MMA_TILE_BODY
#endif
