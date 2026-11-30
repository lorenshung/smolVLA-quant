// Fused CUDA kernels for two host binary32 composites of fx_executor/host_math_cc.py, operation for operation:
// the same IEEE binary32 / binary64 operations in the same order, one thread per row instead of one torch launch per
// step. Compiled by NVRTC with -fmad=false -ftz=false -prec-div=true -prec-sqrt=true (nvrtc_kernels): every + - * /
// is the _rn intrinsic, nothing is contracted, subnormals are kept.
//
//   softmax_f32_kernel     host_math_cc.softmax_f32: lex_max (NaN-propagating left fold), x - max, expf_cr (binary64
//                          exp rounded once), lexicographic sum from +0, divide
//   ln_moments_kernel      host_math_cc._row_moments (the pinned torch 2.11 CPU wheel's BF16 layer_norm Welford with
//                          8 lanes, chunks of 16 vectors, the binary merge stack, tail and lane merge), then
//                          rstd = 1 / sqrt(var + eps) and offset = (-mean) * rstd
//   ln_apply_kernel        out = fma32(fma32(x, rstd, offset), w, b)
// fma32 is host_math_cc.fma32 itself (binary64 product and sum, TwoSum remainder, midpoint fix), not fmaf.

typedef long long i64;
typedef unsigned long long u64;

// torch's CUDA add / sub of float64 tensors evaluate a + alpha * b as one fma(alpha, b, a) (exact for alpha = +-1,
// so the value is the IEEE sum); written as PTX fma so the compiler keeps that instruction, which also keeps torch's
// choice of NaN payload when both operands are NaN (binary64 arithmetic propagates payloads; binary32 does not).
__device__ __forceinline__ double tadd(double a, double b) {
    double r;
    asm("fma.rn.f64 %0, %1, %2, %3;" : "=d"(r) : "d"(1.0), "d"(b), "d"(a));
    return r;
}
__device__ __forceinline__ double tsub(double a, double b) {
    double r;
    asm("fma.rn.f64 %0, %1, %2, %3;" : "=d"(r) : "d"(-1.0), "d"(b), "d"(a));
    return r;
}

__device__ __forceinline__ float fma32(float a, float b, float c) {
    double p = __dmul_rn((double)a, (double)b);
    double cc = (double)c;
    double s = tadd(p, cc);
    double bp = tsub(s, cc);
    double e = tadd(tsub(p, bp), tsub(cc, tsub(s, bp)));
    float r = __double2float_rn(s);
    u64 sb = (u64)__double_as_longlong(s);
    bool mid = (sb & ((1ull << 29) - 1)) == (1ull << 28);
    bool fin = isfinite(s);
    bool fix = mid && (e != 0.0) && fin;
    if (fix && e > 0.0) return __double2float_rn(nextafter(s, __longlong_as_double(0x7FF0000000000000ll)));
    if (fix && e < 0.0) return __double2float_rn(nextafter(s, __longlong_as_double((long long)0xFFF0000000000000ull)));
    return r;
}

// torch.maximum: NaN-propagating (either operand NaN -> NaN), else std::max (a < b ? b : a). The sign of a zero
// maximum and a NaN's payload cannot reach the result: x - m is the same for m = +-0 unless x = -0, where exp gives
// 1 either way, and a NaN operand makes the binary32 subtraction return the canonical NaN.
__device__ __forceinline__ float tmax(float a, float b) {
    if (a != a) return a;
    if (b != b) return b;
    return a < b ? b : a;
}

// x [outer, L, inner] contiguous, softmax over L for every (outer, inner) row; out the same layout
extern "C" __global__ void softmax_f32_kernel(const float* __restrict__ x, float* __restrict__ out, i64 rows, i64 L,
                                              i64 inner) {
    for (i64 r = (i64)blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += (i64)gridDim.x * blockDim.x) {
        const i64 o = r / inner, i = r % inner;
        const float* px = x + o * L * inner + i;
        float* po = out + o * L * inner + i;
        float m = px[0];
        for (i64 k = 1; k < L; ++k) m = tmax(m, px[k * inner]);
        float total = 0.0f;                                        // host.py starts from np.zeros (+0)
        for (i64 k = 0; k < L; ++k) {
            float e = __double2float_rn(exp((double)__fsub_rn(px[k * inner], m)));
            po[k * inner] = e;
            total = __fadd_rn(total, e);
        }
        for (i64 k = 0; k < L; ++k) po[k * inner] = __fdiv_rn(po[k * inner], total);
    }
}

#define LANES 8
#define CHUNK 16
#define MAX_DEPTH 24

struct Mom {
    int m0;
    float m1[LANES], m2[LANES];
};

__device__ __forceinline__ float c_of(int add, int n) {
    return n ? __fdiv_rn((float)add, (float)n) : 0.0f;          // float32(float32(add) / float32(n)), or 0
}

// host_math_cc._add_moments_vec(add, m1_add, m2_add, m0, m1, m2) on 8 lanes, result into dst (may alias acc)
__device__ __forceinline__ void add_moments(int add, const float* m1_add, const float* m2_add, const Mom& acc, Mom& dst) {
    int n = acc.m0 + add;
    float c = c_of(add, n);
    float m0f = (float)acc.m0;
#pragma unroll
    for (int l = 0; l < LANES; ++l) {
        float delta = __fsub_rn(m1_add[l], acc.m1[l]);
        float m2_tmp = __fadd_rn(acc.m2[l], m2_add[l]);
        float c_delta = __fmul_rn(c, delta);
        float m0_delta = __fmul_rn(delta, m0f);
        dst.m1[l] = __fadd_rn(acc.m1[l], c_delta);
        dst.m2[l] = fma32(m0_delta, c_delta, m2_tmp);
    }
    dst.m0 = n;
}

__device__ __forceinline__ void zero(Mom& s) {
    s.m0 = 0;
#pragma unroll
    for (int l = 0; l < LANES; ++l) s.m1[l] = s.m2[l] = 0.0f;
}

// x [R, W] BF16 words (uint16), one thread per row -> mean, rstd, offset (float32)
extern "C" __global__ void ln_moments_kernel(const unsigned short* __restrict__ x, float* __restrict__ rstd_out,
                                             float* __restrict__ offset_out, i64 R, i64 W, float eps) {
    const int vectors = (int)(W / (2 * LANES));
    const int chunks = (vectors + CHUNK - 1) / CHUNK;
    const int depth = chunks > 1 ? 32 - __clz(chunks - 1) : 0;
    for (i64 r = (i64)blockIdx.x * blockDim.x + threadIdx.x; r < R; r += (i64)gridDim.x * blockDim.x) {
        const unsigned short* row = x + r * W;
        Mom stack[MAX_DEPTH];
        const int levels = depth > 1 ? depth : 1;
        for (int s = 0; s < levels; ++s) zero(stack[s]);
        for (int i = 0; i < chunks; ++i) {
            const int count = min(CHUNK, vectors - i * CHUNK);
            float hm1[2][LANES], hm2[2][LANES];
            for (int h = 0; h < 2; ++h) {
                float m1[LANES], m2[LANES];
#pragma unroll
                for (int l = 0; l < LANES; ++l) m1[l] = m2[l] = 0.0f;
                for (int j = 0; j < count; ++j) {
                    const float w = __fdiv_rn(1.0f, (float)(j + 1));   // float32(1) / float32(j + 1)
                    const i64 start = (i64)(i * CHUNK + j) * 2 * LANES + h * LANES;
#pragma unroll
                    for (int l = 0; l < LANES; ++l) {
                        float v = __uint_as_float((unsigned)row[start + l] << 16);
                        float delta = __fsub_rn(v, m1[l]);
                        m1[l] = fma32(delta, w, m1[l]);
                        m2[l] = fma32(delta, __fsub_rn(v, m1[l]), m2[l]);
                    }
                }
#pragma unroll
                for (int l = 0; l < LANES; ++l) {
                    hm1[h][l] = m1[l];
                    hm2[h][l] = m2[l];
                }
            }
            for (int h = 0; h < 2; ++h) add_moments(count, hm1[h], hm2[h], stack[0], stack[0]);
            int mask = i + 1, level = 1;
            while (level < depth && !(mask & 1)) {
                add_moments(stack[level - 1].m0, stack[level - 1].m1, stack[level - 1].m2, stack[level], stack[level]);
                zero(stack[level - 1]);
                mask >>= 1;
                ++level;
            }
        }
        for (int level = 1; level < depth; ++level)
            add_moments(stack[level].m0, stack[level].m1, stack[level].m2, stack[0], stack[0]);
        int m0 = 0;
        float m1 = 0.0f, m2 = 0.0f;
        for (i64 k = (i64)vectors * 2 * LANES; k < W; ++k) {
            float v = __uint_as_float((unsigned)row[k] << 16);
            float delta = __fsub_rn(v, m1);
            m0 += 1;
            m1 = __fadd_rn(m1, __fdiv_rn(delta, (float)m0));
            m2 = __fadd_rn(m2, __fmul_rn(delta, __fsub_rn(v, m1)));
        }
        for (int l = 0; l < LANES; ++l) {
            const int add = 2 * vectors;
            const int n = m0 + add;
            const float c = c_of(add, n);
            float delta = __fsub_rn(stack[0].m1[l], m1);
            m1 = fma32(c, delta, m1);
            float term = __fmul_rn(__fmul_rn(delta, delta), c);
            m2 = __fadd_rn(m2, fma32(term, (float)m0, stack[0].m2[l]));
            m0 = n;
        }
        const float var = __fdiv_rn(m2, (float)W);
        const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
        rstd_out[r] = rstd;
        offset_out[r] = __fmul_rn(-m1, rstd);
    }
}

// out[r, k] = fma32(fma32(x[r, k], rstd[r], offset[r]), w[k], b[k])
extern "C" __global__ void ln_apply_kernel(const unsigned short* __restrict__ x, const float* __restrict__ rstd,
                                           const float* __restrict__ offset, const float* __restrict__ w,
                                           const float* __restrict__ b, float* __restrict__ out, i64 R, i64 W) {
    const i64 n = R * W;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const i64 r = i / W, k = i % W;
        float v = __uint_as_float((unsigned)x[i] << 16);
        out[i] = fma32(fma32(v, rstd[r], offset[r]), w[k], b[k]);
    }
}

// test entry points: the two scalar building blocks alone (fx_executor/tests/test_host_math_cuda.py)
extern "C" __global__ void expf_cr_kernel(const float* __restrict__ x, float* __restrict__ out, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
        out[i] = __double2float_rn(exp((double)x[i]));
}

extern "C" __global__ void fma32_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                        const float* __restrict__ c, float* __restrict__ out, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
        out[i] = fma32(a[i], b[i], c[i]);
}
