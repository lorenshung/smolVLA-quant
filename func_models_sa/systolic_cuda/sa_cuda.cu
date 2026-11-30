// CUDA port of func_models_sa/systolic_triton/sa_triton.py (systolic-array functional model), line for line.
// One thread per output (row m, lane n), a block is BM rows x 32 lanes; the k loop runs inside the thread with the
// BF16 accumulator word in a register: one ascending fold over k per lane (see sa_torch.py). Operands are K-major
// (transposed on the host), so each step reads one code per row and per lane.

typedef unsigned char u8;
typedef long long i64;

// E4M3 product (converters.h LUT arithmetic) + sa_e4m3_prod_add_bf16 (sa_triton._prod_add)
__device__ __forceinline__ int prod_add(int a, int w, int addend) {
    int ae = (a >> 3) & 15;
    int we = (w >> 3) & 15;
    int p_sign = ((a ^ w) >> 7) & 1;
    int ps = (8 | (a & 7)) * (8 | (w & 7));
    int ns = (ps >> 7) & 1;
    int p_man7 = ns == 1 ? (ps & 0x7F) : ((ps & 0x3F) << 1);
    bool p_zero = ae == 0 || we == 0;
    int p_exp8 = (((ae + we + ns - 1) & 0x1F) + 114) & 0xFF;
    int a_sign = (addend >> 15) & 1;
    int a_exp8 = (addend >> 7) & 0xFF;
    int a_man7 = addend & 0x7F;
    bool a_zero = a_exp8 == 0;
    int p_sig11 = (0x80 | p_man7) << 3;
    int a_sig11 = (0x80 | a_man7) << 3;
    bool p_gt_a = p_exp8 > a_exp8 || (p_exp8 == a_exp8 && p_sig11 >= a_sig11);
    int e_max = p_gt_a ? p_exp8 : a_exp8;
    int e_min = p_gt_a ? a_exp8 : p_exp8;
    int s_max = p_gt_a ? p_sign : a_sign;
    int s_min = p_gt_a ? a_sign : p_sign;
    int sig_max = p_gt_a ? p_sig11 : a_sig11;
    int sig_min = p_gt_a ? a_sig11 : p_sig11;
    int shift = min(e_max - e_min, 11);
    int shifted_out = (sig_min >> shift) & 0x7FF;
    int sticky = (sig_min & ((1 << shift) - 1)) != 0 ? 1 : 0;
    int sig_min_al = shifted_out | sticky;
    int sig_sum = (s_max == s_min ? sig_max + sig_min_al : sig_max - sig_min_al) & 0xFFF;
    int carry = (sig_sum >> 11) & 1;
    int s_after = carry == 1 ? (sig_sum >> 1) : (sig_sum & 0x7FF);
    int st_after = carry == 1 ? (sticky | (sig_sum & 1)) : sticky;
    int e_after = carry == 1 ? e_max + 1 : e_max;
    int bitlen = s_after == 0 ? 0 : 32 - __clz(s_after);   // Triton: the float32 exponent field of s_after
    int lzc = 11 - bitlen;
    bool need_left = carry == 0 && ((s_after >> 10) & 1) == 0;
    int lsa = need_left ? min(lzc, e_after) : 0;
    int sig_norm = need_left ? ((s_after << lsa) & 0x7FF) : s_after;
    int e_norm = e_after - lsa;
    int G = (sig_norm >> 2) & 1;
    int R = (sig_norm >> 1) & 1;
    int S = (sig_norm & 1) | st_after;
    int m7 = (sig_norm >> 3) & 0x7F;
    int mr = m7 + (G & (R | S | ((sig_norm >> 3) & 1)));
    int ro = (mr >> 7) & 1;
    int m_out = ro == 1 ? 0 : (mr & 0x7F);
    int e_r = ro == 1 ? e_norm + 1 : e_norm;
    bool overflow = e_r > 254;
    bool underflow = e_norm <= 0;
    int e_o = overflow ? 254 : (underflow ? 0 : (e_r & 0xFF));
    int m_o = overflow ? 0x7F : (underflow ? 0 : m_out);
    int res = sig_sum == 0 ? 0 : ((s_max << 15) | (e_o << 7) | m_o);
    int p_word = ((p_sign << 15) | (p_exp8 << 7) | p_man7) & 0xFFFF;
    return p_zero ? addend : (a_zero ? p_word : res);
}

template <int BM>
__device__ __forceinline__ void sa_body(const u8* __restrict__ AT, const u8* __restrict__ WT,
                                        const int* __restrict__ SEED, int* __restrict__ OUT, int M, int N, int K,
                                        i64 sak, i64 swk, i64 som) {
    const int m = blockIdx.x * BM + threadIdx.y;
    const int n = blockIdx.y * 32 + threadIdx.x;
    if (m >= M || n >= N) return;
    int acc = SEED[n];
    for (int k = 0; k < K; ++k)
        acc = prod_add(AT[(i64)k * sak + m], WT[(i64)k * swk + n], acc);
    OUT[(i64)m * som + n] = acc & 0xFFFF;
}

extern "C" __global__ void __launch_bounds__(256) sa_kernel_bm8(const u8* AT, const u8* WT, const int* SEED, int* OUT,
                                                                int M, int N, int K, i64 sak, i64 swk, i64 som) {
    sa_body<8>(AT, WT, SEED, OUT, M, N, K, sak, swk, som);
}
