// CUDA port of funct_models_ipt/ipt_triton/ipt_triton.py (IPT lane model, K32 tiles, BF16-seeded continuation),
// line for line. Integer arithmetic on bit fields only; see ipt_triton.py's header for the derivation.
//
// One thread per output (row m, lane n); a block is BM rows x 32 lanes (threadIdx.y, threadIdx.x). The K-tile loop
// runs inside the thread, carrying the BF16 partial-sum word exactly as the Triton program does. Each K32 tile of
// A (BM x 32 codes) and W (32 lanes x 32 codes) is staged in shared memory; codes past K, M or N read as 0.
//
// Variants (template flags, one extern "C" kernel each):
//   NORM   a tile total shorter than 8 significant bits is normalised (numba, b97b2f5); else used as is (model47)
//   PZERO  BF16 underflow gives +0, as npu_model's ipt_row does; set for every variant. Without it: the lane
//          model's signed underflow tail, which the RTL can give (-0 on a negative total; FPUtils.alignedIntToIEEE,
//          AnchorAccumulationTree.scala:126-129). No variant selects it.
//   E4M3   OutE4M3 pop at the last tile with the per-lane E8M0 shift clamped to [-128, 127]

typedef unsigned char u8;
typedef unsigned int u32;
typedef long long i64;

__device__ __forceinline__ int clampi(int x, int lo, int hi) { return min(max(x, lo), hi); }

// _to_bf16_word: _aligned_to_bf16 + _f64_to_bf16_rne + _underflow_tail, then _sanitize_bf16. |total| < 2^31.
template <bool NORM, bool PZERO>
__device__ __forceinline__ int to_bf16_word(int total, int anchor) {
    if (total == 0) return 0;
    int sign = total < 0 ? 1 : 0;
    u32 a = (u32)(total < 0 ? -total : total);
    int L = 32 - __clz(a);                         // bit length (Triton: the float64 exponent field of a)
    int unb = (L - 1) + anchor - 31;
    int s = L - 8;
    int sl = clampi(-s, 0, 31);
    int sr = clampi(s, 0, 31);
    u32 top8;
    if (NORM) top8 = s <= 0 ? (a << sl) : (a >> sr);
    else top8 = s <= 0 ? a : (a >> sr);           // npu-model 47b8599: short totals are not normalised
    int sp = clampi(s, 1, 31);
    u32 guard = s > 0 ? ((a >> (sp - 1)) & 1u) : 0u;
    u32 sticky = s > 0 ? ((a & ((1u << (sp - 1)) - 1u)) != 0u ? 1u : 0u) : 0u;
    top8 = top8 + (guard & (sticky | (top8 & 1u)));
    if (top8 >= 256u) {
        top8 >>= 1;
        unb += 1;
    }
    int biased = unb + 127;
    int mant = (int)(top8 & 0x7Fu);
    // _underflow_tail
    int e = max(biased + 129, 0);
    int sig9 = (((e >> 6) != 0 ? 1 : 0) << 7) | mant;
    int d = ((sig9 >> 1) >> ((1 - (e & 7)) & 7)) & 0x7F;
    int tail = d != 0 ? 0 : (sign << 15);
    if (PZERO) tail = 0;                           // npu-model ipt_row (every variant): underflow gives +0
    int normal = (sign << 15) | (int)((u32)biased << 7) | mant;   // selected only for biased in [1, 254]
    int sat = sign == 1 ? 0xFF7F : 0x7F7F;
    int w = biased >= 0xFF ? sat : (biased <= 0 ? tail : normal);
    // _sanitize_bf16 (only the exp == 0 & frac != 0 branch can fire here)
    int ex = (w >> 7) & 0xFF;
    int fr = w & 0x7F;
    if (ex == 0 && fr != 0) w = 0;
    return w & 0xFFFF;
}

// ipt_triton._bf16_to_e4m3 (the OutE4M3 pop; not the vector engine's encoder)
__device__ __forceinline__ int bf16_to_e4m3(int bits, int se) {
    se = clampi(se, -128, 127);
    int sign = (bits >> 15) & 1;
    int ex = (bits >> 7) & 0xFF;
    int fr = bits & 0x7F;
    int sat = sign == 1 ? 0xFE : 0x7E;
    int scaled = ex - 127 + se;
    int x = 0x80 | fr;
    int trunc = (x >> 4) & 0xF;
    int rn = trunc + (((x >> 3) & 1) & ((((x & 7) != 0) ? 1 : 0) | (trunc & 1)));
    int fe = rn == 16 ? scaled + 1 : scaled;
    int nm = rn == 16 ? 0 : ((rn - 8) & 7);
    int packed = ((sign & 1) << 7) | (((fe + 7) & 0xF) << 3) | (nm & 7);
    int normal = fe > 8 ? sat : (fe >= -6 ? packed : 0);
    return ex == 0 ? 0 : (ex == 0xFF ? (fr != 0 ? 0 : sat) : normal);
}

template <int BM, bool NORM, bool PZERO, bool E4M3>
__device__ __forceinline__ void ipt_body(const u8* __restrict__ A, const u8* __restrict__ W, const int* __restrict__ SEED,
                                         const int* __restrict__ SE, int* __restrict__ OUT, int M, int N, int K, int T,
                                         i64 sam, i64 swn, i64 som, i64 sab, i64 swb, i64 sob) {
    __shared__ u8 a_s[BM][32];
    __shared__ u8 w_s[32][33];                    // [k][lane], padded
    const int lane = threadIdx.x, ry = threadIdx.y;
    const i64 b = blockIdx.z;
    A += b * sab;
    W += b * swb;
    OUT += b * sob;
    const int m = blockIdx.x * BM + ry;
    const int n0 = blockIdx.y * 32;
    const int n = n0 + lane;
    int psum = n < N ? SEED[n] : 0;
    for (int t = 0; t < T; ++t) {
        const int k = t * 32 + lane;
        a_s[ry][lane] = (m < M && k < K) ? A[(i64)m * sam + k] : (u8)0;
        for (int r = ry; r < 32; r += BM)
            w_s[lane][r] = (n0 + r < N && k < K) ? W[(i64)(n0 + r) * swn + k] : (u8)0;
        __syncthreads();
        // products: E4M3 x E4M3 from the fields (zero if either exponent field is 0; NaN codes are numbers)
        int pe[32], sig[32];
        int max_pe = -1024;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int av = a_s[ry][j], wv = w_s[j][lane];
            int ae = (av >> 3) & 15, we = (wv >> 3) & 15;
            bool nz = ae != 0 && we != 0;
            int ps = (8 | (av & 7)) * (8 | (wv & 7));
            int ns = ps >> 7;
            pe[j] = nz ? ae + we + ns - 1 - 13 : -1024;
            int sig8 = ns == 1 ? ps : (ps << 1);
            sig[j] = nz ? ((((av ^ wv) >> 7) & 1) ? -sig8 : sig8) : 0;   // signed significand, 0 where zero
            max_pe = max(max_pe, pe[j]);
        }
        // addend: the BF16 partial-sum word (bias seed on the first tile)
        int p = psum & 0xFFFF;
        int pef = (p >> 7) & 0xFF;
        int pfr = p & 0x7F;
        bool pzero = pef == 0 && pfr == 0;
        int aexp = pzero ? -1024 : pef - 127;
        int anchor = max(max_pe, aexp) + 7;
        int prod_sum = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int rs = anchor - pe[j];                  // >= 7 where nonzero
            int s8 = sig[j];
            u32 mag8 = (u32)(s8 < 0 ? -s8 : s8);
            u32 mag = rs <= 24 ? (mag8 << clampi(24 - rs, 0, 31)) : (mag8 >> clampi(rs - 24, 0, 31));
            mag = rs >= 32 ? 0u : mag;
            prod_sum += s8 < 0 ? -(int)mag : (int)mag;  // align magnitude first, sign after (truncation to zero)
        }
        // _psum_to_aligned: full = 0x80|frac (or frac if exp 0), rshift = anchor - unb - 24
        u32 full = pef == 0 ? (u32)pfr : (u32)(pfr | 0x80);
        int prs = anchor - (pef - 127) - 24;
        u32 pmag = prs >= 32 ? 0u
                 : (prs >= 0 ? (full >> clampi(prs, 0, 31))
                             : (prs > -32 ? (full << clampi(-prs, 0, 31)) : 0u));
        int padd = pzero ? 0 : (((p >> 15) & 1) == 1 ? -(int)pmag : (int)pmag);
        psum = to_bf16_word<NORM, PZERO>(prod_sum + padd, anchor);
        __syncthreads();
    }
    if (m < M && n < N) {
        if (E4M3) psum = bf16_to_e4m3(psum, SE[n]) & 0xFF;
        OUT[(i64)m * som + n] = psum;
    }
}

#define IPT_KERNEL(NAME, BM, NORM, PZERO, E4M3)                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * BM) NAME(                                                  \
        const u8* A, const u8* W, const int* SEED, const int* SE, int* OUT, int M, int N, int K, int T, i64 sam, \
        i64 swn, i64 som, i64 sab, i64 swb, i64 sob) {                                                           \
        ipt_body<BM, NORM, PZERO, E4M3>(A, W, SEED, SE, OUT, M, N, K, T, sam, swn, som, sab, swb, sob);          \
    }

#define IPT_VARIANT(V, NORM, PZERO)                                                                              \
    IPT_KERNEL(ipt_##V##_bf16_bm8, 8, NORM, PZERO, false)                                                        \
    IPT_KERNEL(ipt_##V##_e4m3_bm8, 8, NORM, PZERO, true)                                                         \
    IPT_KERNEL(ipt_##V##_bf16_bm2, 2, NORM, PZERO, false)                                                        \
    IPT_KERNEL(ipt_##V##_e4m3_bm2, 2, NORM, PZERO, true)

IPT_VARIANT(numba, true, true)
IPT_VARIANT(model47, false, true)
IPT_VARIANT(b97b2f5, true, true)
