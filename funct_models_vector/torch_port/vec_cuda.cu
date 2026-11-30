// CUDA port of vec_triton.py (vector-engine lane ops on BF16 bit patterns), line for line.
// Compiled by NVRTC with -fmad=false -ftz=false (nvrtc_kernels): no FMA contraction, FP32 subnormals kept, the same
// arithmetic as the Triton kernels (enable_fp_fusion=False). FP32 operations use the explicit _rn intrinsics.
//
// Element kinds (runtime, uniform per launch): input  0 int16, 1 int32, 2 int64 (bit tensors, low 16 bits used),
//                                                     3 bfloat16, 4 float32 (converted as torch_float_to_bf16_bits)
//                                              output 0 int16, 1 int32, 2 uint8

typedef unsigned int u32;
typedef long long i64;

#define NAN_BF16 0x7FC0

__device__ __forceinline__ int load_bits(const void* p, i64 i, int kind) {
    switch (kind) {
    case 0: return ((const short*)p)[i] & 0xFFFF;
    case 1: return ((const int*)p)[i] & 0xFFFF;
    case 2: return (int)((const i64*)p)[i] & 0xFFFF;
    case 3: {   // bfloat16 values: a NaN canonicalizes as torch_float_to_bf16_bits(x.float())
        int b = ((const unsigned short*)p)[i];
        return (((b & 0x7F80) == 0x7F80) && ((b & 0x7F) != 0)) ? NAN_BF16 : b;
    }
    default: {  // float32: RNE to BF16, canonical NaN
        float x = ((const float*)p)[i];
        u32 u = __float_as_uint(x);
        int r = (int)(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) & 0xFFFFu);
        return (x != x) ? NAN_BF16 : r;
    }
    }
}

__device__ __forceinline__ void store_bits(void* p, i64 i, int v, int kind) {
    if (kind == 0) ((short*)p)[i] = (short)v;
    else if (kind == 1) ((int*)p)[i] = v;
    else ((unsigned char*)p)[i] = (unsigned char)v;
}

__device__ __forceinline__ float f32(int bits) { return __uint_as_float(((u32)bits & 0xFFFFu) << 16); }

// FP32 -> BF16 bits by raw upper-16 slice, canonical NaN (AddSubSumVec)
__device__ __forceinline__ int upper(float s) {
    return (s != s) ? NAN_BF16 : (int)((__float_as_uint(s) >> 16) & 0xFFFFu);
}

// FP32 -> BF16 bits, RNE, canonical NaN (fp_formats.f32_to_bf16_bits_rne)
__device__ __forceinline__ int rne(float p) {
    u32 u = __float_as_uint(p);
    int r = (int)(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) & 0xFFFFu);
    return (p != p) ? NAN_BF16 : r;
}

__device__ __forceinline__ int key(int b) { return (b & 0x8000) ? ((~b) & 0xFFFF) : (b ^ 0x8000); }
__device__ __forceinline__ int unkey(int k) { return (k & 0x8000) ? (k ^ 0x8000) : ((~k) & 0xFFFF); }

// rsum tree node: FP32 add, +inf + -inf = NaN, as npu_model's RtlNumerics.row_sum (VectorEngineModel._rsum_node_add).
// The RTL's node (AddRawFN1 in SumRedu.scala, invalidExc tied low at :123/:153; sign = OR) gives -inf there instead.
__device__ __forceinline__ float node(float x, float y) { return __fadd_rn(x, y); }

// fp8_e4m3.bf16_to_e4m3_byte on bit patterns (vec_triton._e4m3). The shift is clamped to [-128, 127] as the engine's
// e8m0ToScaleExpClamped (VectorEngine.scala:53-60) and npu_model's pack_row do: E8M0 byte 255 acts as +127.
__device__ __forceinline__ int e4m3(int b, int shift) {
    shift = min(max(shift, -128), 127);
    int sign = (b >> 15) & 1;
    int e = (b >> 7) & 0xFF;
    int m = b & 0x7F;
    int mant8 = 0x80 | m;
    int trunc = (mant8 >> 4) & 0xF;
    int inc = (((mant8 >> 3) & 1) == 1) && (((mant8 & 0x7) != 0) || ((trunc & 1) == 1));
    int rs = trunc + inc;
    int carry = rs == 16;
    int fexp = (e - 127 - shift) + carry;
    int mf = carry ? 0 : ((rs - 8) & 0x7);
    int maxv = sign == 1 ? 0xFE : 0x7E;
    int packed = (sign << 7) | (((fexp + 7) & 0xF) << 3) | mf;
    int out = ((packed & 0x7F) == 0x7F) ? maxv : packed;
    out = fexp < -6 ? 0 : out;
    out = fexp > 8 ? maxv : out;
    out = (e == 0xFF && m == 0) ? maxv : out;
    out = (e == 0 || (e == 0xFF && m != 0)) ? 0 : out;
    return out;
}

// fp8_e4m3.e4m3_byte_to_bf16 on bytes (vec_triton._bf16_from_e4m3)
__device__ __forceinline__ int bf16_from_e4m3(int f, int shift) {
    int sign = (f >> 7) & 1;
    int e = (f >> 3) & 0xF;
    int m = f & 0x7;
    int wide = (e - 7) + shift + 127;
    int out = (sign << 15) | ((wide & 0xFF) << 7) | (m << 4);
    out = wide >= 255 ? (sign == 1 ? 0xFF7F : 0x7F7F) : out;
    bool zero = (e == 0) || (e == 0xF && m == 0x7) || (wide <= 0);
    return zero ? (sign << 15) : out;
}

// _ew_kernel: op 0 add, 1 sub, 2 mul, 3 pairmax, 4 pairmin, 5 unary table lookup
extern "C" __global__ void ew_kernel(const void* a, const void* b, const int* lut, void* o, i64 n, int op,
                                     int a_kind, int b_kind, int o_kind) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        int x = load_bits(a, i, a_kind);
        int r;
        if (op == 5) {
            r = lut[x];
        } else {
            int y = load_bits(b, i, b_kind);
            if (op == 0) r = upper(__fadd_rn(f32(x), f32(y)));
            else if (op == 1) r = upper(__fsub_rn(f32(x), f32(y)));
            else if (op == 2) r = rne(__fmul_rn(f32(x), f32(y)));
            else if (op == 3) r = key(x) > key(y) ? x : y;
            else r = key(x) < key(y) ? x : y;
        }
        store_bits(o, i, r, o_kind);
    }
}

// _row32_kernel: one warp per 32-lane row. red 0 rsum (adjacent-pair FP32 tree, five levels, RNE to BF16),
// 1 rmax, 2 rmin. The xor-shuffle tree pairs (2j, 2j+1) at level 1, then adjacent nodes, exactly the Triton
// tree; lane 0 holds the root (the other lanes hold the same sums with operands swapped, unused).
extern "C" __global__ void row32_kernel(const void* x, void* o, i64 rows, int red, int kind, int o_kind) {
    const int lane = threadIdx.x & 31;
    const i64 warps = ((i64)gridDim.x * blockDim.x) >> 5;
    for (i64 r = (((i64)blockIdx.x * blockDim.x) + threadIdx.x) >> 5; r < rows; r += warps) {
        int bits = load_bits(x, r * 32 + lane, kind);
        int out;
        if (red == 0) {
            float v = f32(bits);
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float w = __shfl_xor_sync(0xFFFFFFFFu, v, s);
                v = (lane & s) ? node(w, v) : node(v, w);
            }
            out = rne(v);
        } else {
            int k = key(bits);
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                int w = __shfl_xor_sync(0xFFFFFFFFu, k, s);
                k = red == 1 ? max(k, w) : min(k, w);
            }
            out = unkey(k);
        }
        if (lane == 0) store_bits(o, r, out, o_kind);
    }
}

// _fp8_pack_kernel: output slot s (row = s / 16, j = s % 16): bytes (2j'+1, 2j') of the low row for j < 8, of the
// high row for j >= 8, j' = j % 8.
extern "C" __global__ void fp8_pack_kernel(const void* lo, const void* hi, int* o, i64 n_slots, int shift, int kind) {
    for (i64 s = (i64)blockIdx.x * blockDim.x + threadIdx.x; s < n_slots; s += (i64)gridDim.x * blockDim.x) {
        i64 row = s / 16;
        int j = (int)(s % 16);
        i64 src = row * 16 + 2 * (j % 8);
        const void* p = j >= 8 ? hi : lo;
        int b0 = load_bits(p, src, kind);
        int b1 = load_bits(p, src + 1, kind);
        o[s] = (e4m3(b1, shift) << 8) | e4m3(b0, shift);
    }
}

// _fp8_unpack_kernel: output element k of row r (k in 0..31): half = k / 16, i = k % 16; byte i of slots
// [8 * half, 8 * half + 8): slot 8*half + i/2, byte (i % 2).
extern "C" __global__ void fp8_unpack_kernel(const void* x, int* o, i64 n_out, int shift, int kind) {
    for (i64 k = (i64)blockIdx.x * blockDim.x + threadIdx.x; k < n_out; k += (i64)gridDim.x * blockDim.x) {
        i64 row = k / 32;
        int kk = (int)(k % 32);
        int i = kk % 16;
        int slot = load_bits(x, row * 16 + (kk / 16) * 8 + i / 2, kind);
        int byte = (slot >> (8 * (i % 2))) & 0xFF;
        o[k] = bf16_from_e4m3(byte, shift);
    }
}

// fx_executor/kernels.py _pack_kernel: FP8Pack of BF16 words with one E8M0 shift per `group` consecutive elements.
extern "C" __global__ void pack_group_kernel(const void* x, const int* s, unsigned char* o, i64 n, i64 group,
                                             int kind) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        int b = load_bits(x, i, kind);
        o[i] = (unsigned char)e4m3(b, s[i / group]);
    }
}
