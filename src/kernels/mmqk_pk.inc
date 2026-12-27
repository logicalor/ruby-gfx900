// K-quant expert GEMMs of a prefill chunk on gfx900 (included by gemm.hip): mv_mmq.inc's k_mmqk_items, its integer dots in packed
// 16-bit arithmetic. gfx900 has no v_dot4: an emulated one is 4 SDWA multiplies + 2 adds for 4 products (and a move for each
// scalar activation word), v_pk_mad_u16 is 2 products an instruction, with a scalar operand.
//   - weights: pairs (0, 2) and (1, 3) of a dword's 4 bytes as 16-bit halves, unpacked once for all columns
//   - activations: bytes + 128 (y ^ 0x80), split into even and odd pairs by scalar ops
//   - a real loop over the 64-weight chunks, the next chunk's words loaded while one is multiplied: 5 - 12 KB of code (unrolled:
//     20 - 40 KB, more than the 32 KB instruction cache 3 CUs share) and 70 - 96 VGPRs
//   - an accumulator starts at -128 x the sum of its weights, which takes the + 128 off again
// All sums are mod 2^16 and the true sum of a half fits 16 bits (|y| <= 127): Q4_K 16 x 15 x 127 = 30480, Q5_K 8 x 31 x 127 =
// 31496, Q6_K (q - 32) 8 x 32 x 127 = 32512. So the integers are k_mmqk_items' exactly, and with the same float steps in the
// same order the outputs are too, bit for bit.
//
// IQ3_S / IQ3_XXS / IQ4_XS / IQ4_NL / Q8_0 (k_mmqk_iq; G9_MMQK_PK_IQ=0: off): the same scheme with more accumulators. PkIq<T>::GD
// = the weight dwords (2 products a half each) before a half could pass 32767: IQ3_S 16 x 15 x 127 = 30480 (GD 8), IQ3_XXS with
// halved weights (its grid is even: 4 .. 62) 8 x 31 x 127 = 31496 (GD 4), IQ4 / Q8_0 2 x 128 x 127 = 32512 (GD 1). A half also
// starts at + 0x8000, so it reads as unsigned and one v_sad_u16 adds both halves to the 32-bit sum.

namespace pkm {
#define PK_GAS __attribute__((address_space(1)))
#define PK_CAS __attribute__((address_space(4)))
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint64_t u64x4 __attribute__((ext_vector_type(4), aligned(4)));
static __device__ __forceinline__ float h2f_bits(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }
typedef uint16_t pk2 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ pk2 pk_of(uint32_t v) { return __builtin_bit_cast(pk2, v); }
static __device__ __forceinline__ int pk_hadd(pk2 v) {   // sext(low half) + sext(high half)
    return g9_hadd16(__builtin_bit_cast(uint32_t, v));
}
// a x s + c a half, s one scalar register: LLVM 18 splits the C form into v_pk_mul_lo_u16 + v_pk_add_u16
static __device__ __forceinline__ pk2 pk_mad(pk2 a, uint32_t s, pk2 c) {
    return pk_of(g9_pkmad(__builtin_bit_cast(uint32_t, a), s, __builtin_bit_cast(uint32_t, c)));
}

// a chunk (64 weights, 2 q8_1 blocks of y): q[16 ib + 2 i], q[16 ib + 2 i + 1] = weights (0, 2) and (1, 3) of dword i of block ib
// as 16-bit pairs; cr[2 ib + h] = -128 x the pairs' sum over dwords 4 h .. 4 h + 3; s: Mmqk<T>::decode's scales
static __device__ __forceinline__ void pk_bias(const pk2 (&q)[32], pk2 (&cr)[4]) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        pk2 t = q[8 * g];
#pragma unroll
        for (int i = 1; i < 8; ++i) t += q[8 * g + i];
        cr[g] = t * (pk2) {0xFF80, 0xFF80};
    }
}
// y: the chunk's two q8_1 blocks as qs dwords, bytes + 128 (y ^ 0x80808080), in 64-bit words (2 dwords); ds: their (d, d sum)
template <ggml_type T>
static __device__ __forceinline__ void pk_dot(const pk2 (&q)[32], const pk2 (&cr)[4], const float (&s)[4], const uint64_t (&ye)[8], const uint64_t (&yo)[8],
                                              const uint32_t (&ds)[2], float & acc) {
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {
        pk2 a = cr[2 * ib], b = cr[2 * ib + 1];
        if constexpr (T == GGML_TYPE_Q4_K) { a += b; }   // 16 products of at most 15 x 127 fit a half; Q5_K (31) / Q6_K (32): 8
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint64_t e = ye[4 * ib + i / 2], o = yo[4 * ib + i / 2];
            pk2 & r = T != GGML_TYPE_Q4_K && i >= 4 ? b : a;
            r = pk_mad(q[16 * ib + 2 * i], (uint32_t) (i & 1 ? e >> 32 : e), r);
            r = pk_mad(q[16 * ib + 2 * i + 1], (uint32_t) (i & 1 ? o >> 32 : o), r);
        }
        const float dy = h2f_bits(ds[ib] & 0xFFFFu);
        if constexpr (T == GGML_TYPE_Q6_K) acc = fmaf(fmaf(s[2 * ib + 1], (float) pk_hadd(b), s[2 * ib] * (float) pk_hadd(a)), dy, acc);
        else {
            const int t = T == GGML_TYPE_Q4_K ? pk_hadd(a) : pk_hadd(a) + pk_hadd(b);
            acc = fmaf(s[ib] * (float) t, dy, acc);
            acc = fmaf(-s[2 + ib], h2f_bits(ds[ib] >> 16), acc);
        }
    }
}

// ---- the codebook / byte types (k_mmqk_iq)
template <ggml_type T> struct PkIq { static constexpr bool ok = false; };
// cr[ib * (8 / GD) + g] = 0x8000 - 128 x the sum of the group's pairs, q as pk_bias's
template <int GD, int NCR>
static __device__ __forceinline__ void pk_bias_iq(const pk2 (&q)[32], pk2 (&cr)[NCR]) {
#pragma unroll
    for (int g = 0; g < NCR; ++g) {
        pk2 t = q[2 * GD * g];
#pragma unroll
        for (int i = 1; i < 2 * GD; ++i) t += q[2 * GD * g + i];
        cr[g] = t * (pk2) {0xFF80, 0xFF80} + (pk2) {0x8000, 0x8000};
    }
}
static __device__ __forceinline__ uint32_t pk_sad(uint32_t v, uint32_t c) {   // c + the two unsigned halves of v
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sad_u16(v, 0u, c);
#else
    return c + (v & 0xFFFFu) + (v >> 16);
#endif
}
// the float steps are Mmqk<T>::dot's (Q8_0: Mmq<Q8_0>::dot's)
template <ggml_type T, int NCR>
static __device__ __forceinline__ void pk_dot_iq(const pk2 (&q)[32], const pk2 (&cr)[NCR], const float (&s)[4], const uint64_t (&ye)[8], const uint64_t (&yo)[8],
                                                 const uint32_t (&ds)[2], float & acc) {
    constexpr int GD = PkIq<T>::GD, NG = 8 / GD;
    static_assert(NCR == 2 * NG, "a bias an accumulator");
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {
        uint32_t t = 0u - 65536u * NG;   // takes the + 0x8000 of the 2 NG halves off
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            pk2 r = cr[NG * ib + g];
#pragma unroll
            for (int i = g * GD; i < (g + 1) * GD; ++i) {
                const uint64_t e = ye[4 * ib + i / 2], o = yo[4 * ib + i / 2];
                r = pk_mad(q[16 * ib + 2 * i], (uint32_t) (i & 1 ? e >> 32 : e), r);
                r = pk_mad(q[16 * ib + 2 * i + 1], (uint32_t) (i & 1 ? o >> 32 : o), r);
            }
            t = pk_sad(__builtin_bit_cast(uint32_t, r), t);
        }
        const float dy = h2f_bits(ds[ib] & 0xFFFFu);
        if constexpr (T == GGML_TYPE_Q8_0) acc = fmaf(s[ib] * dy, (float) (int) t, acc);
        else acc = fmaf(s[ib] * (float) (int) t, dy, acc);
    }
}

// y rows yr dwords apart, yj: a chunk's 2 blocks of row 0 -> acc[t] += the chunk's products for the nr rows; TB rows' words behind one wait
template <ggml_type T, int NC, int TB, int NCR>
static __device__ __forceinline__ void pk_chunk(const pk2 (&q)[32], const pk2 (&cr)[NCR], const float (&s)[4], const PK_CAS int * yj, int64_t yr, int nr, float (&acc)[NC]) {
    constexpr uint64_t M = 0x00FF00FF00FF00FFull, X = 0x8080808080808080ull;
#pragma unroll
    for (int cc = 0; cc < NC / 8; ++cc)
        if (cc * 8 < nr)   // uniform: nr is a multiple of 8
#pragma unroll
            for (int t0 = 0; t0 < 8; t0 += TB) {
                uint32_t ds[TB][2]; uint64_t yv[TB][8];
#pragma unroll
                for (int u = 0; u < TB; ++u) {
                    const PK_CAS int * p = yj + (int64_t) (cc * 8 + t0 + u) * yr;
                    ds[u][0] = p[0]; ds[u][1] = p[9];
                    const u64x4 y0 = *(const PK_CAS u64x4 *) (p + 1), y1 = *(const PK_CAS u64x4 *) (p + 10);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { yv[u][i] = y0[i]; yv[u][4 + i] = y1[i]; }
                }
#pragma unroll
                for (int u = 0; u < TB; ++u) {
                    uint64_t ye[8], yo[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) { const uint64_t v = yv[u][i] ^ X; ye[i] = v & M; yo[i] = (v >> 8) & M; }
                    if constexpr (PkIq<T>::ok) pk_dot_iq<T>(q, cr, s, ye, yo, ds[u], acc[cc * 8 + t0 + u]);
                    else pk_dot<T>(q, cr, s, ye, yo, ds[u], acc[cc * 8 + t0 + u]);
                }
            }
}
template <int NC>
static __device__ __forceinline__ void pk_store(float * out, int64_t os, int r0, int row, int nr, const float (&acc)[NC]) {
    float * o = out + (int64_t) r0 * os + row;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}

// Both kernels: items[blockIdx.y] = (e | nr << 16, r0), out row r0 + t (os floats apart), weight row blockIdx.x * 64 + lane, as
// k_mmqk_items. Q4_K / Q5_K, a real loop over the 64-weight chunks: a chunk's 8 words (2 quads) are loaded while the one before is multiplied,
// the block's header once
template <ggml_type T, int NC, int TB>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2))) k_mmqk_lp(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int2 * __restrict__ items,
        const void * __restrict__ y, int64_t yr, float * __restrict__ out, int64_t os, int N, int nsb, size_t rg_bytes) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int W = q5 ? 44 : 36, HQ = q5 ? 3 : 1;   // words a block; quads of its header
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y, lane = threadIdx.x;
    if (nr == 0) return;
    const PK_GAS uint8_t * wp = (const PK_GAS uint8_t *) ((exps ? exps[e] : W0 + (size_t) e * mat_bytes) + (size_t) blockIdx.x * rg_bytes);
    const PK_CAS int * yp = (const PK_CAS int *) ((const int *) y + (int64_t) r0 * yr);
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    auto quad = [&](const PK_GAS uint8_t * b, int q) { return ((const PK_GAS u32x4 *) (b + q * 1024))[lane]; };
    u32x4 hn[HQ], vn0, vn1;
#pragma unroll
    for (int i = 0; i < HQ; ++i) hn[i] = quad(wp, i);
    vn0 = quad(wp, HQ); vn1 = quad(wp, HQ + 1);
    uint32_t w1 = 0, w2 = 0, w3 = 0, h[8] = {}; float d = 0, dmin = 0;
    const int nch = nsb * 4;
#pragma clang loop unroll(disable)
    for (int ci = 0; ci < nch; ++ci) {
        const int c = ci & 3;
        if (c == 0) {
            w1 = hn[0].y; w2 = hn[0].z; w3 = hn[0].w;
            d = h2f_bits(hn[0].x & 0xFFFFu); dmin = h2f_bits(hn[0].x >> 16);
            if constexpr (q5) { h[0] = hn[1].x; h[1] = hn[1].y; h[2] = hn[1].z; h[3] = hn[1].w; h[4] = hn[2].x; h[5] = hn[2].y; h[6] = hn[2].z; h[7] = hn[2].w; }
        }
        const uint32_t v[8] = {vn0.x, vn0.y, vn0.z, vn0.w, vn1.x, vn1.y, vn1.z, vn1.w};
        pk2 q[32], cr[4]; float s[4];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hh = q5 ? h[i] >> (2 * c) : 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t p = (v[i] >> (8 * (k & 1) + 4 * (k >> 1))) & 0x000F000Fu;
                if constexpr (q5) { const int b = (k >> 1) + 8 * (k & 1); p |= (b >= 4 ? hh >> (b - 4) : hh << (4 - b)) & 0x00100010u; }
                q[16 * (k >> 1) + 2 * i + (k & 1)] = pk_of(p);
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int sh = 8 * ((2 * c + k) & 3); uint32_t sc, m;
            if (c < 2) { sc = (w1 >> sh) & 63u; m = (w2 >> sh) & 63u; }
            else { sc = ((w3 >> sh) & 15u) | (((w1 >> sh) >> 2) & 0x30u); m = ((w3 >> (sh + 4)) & 15u) | (((w2 >> sh) >> 2) & 0x30u); }
            s[k] = d * (float) (int) sc; s[2 + k] = dmin * (float) (int) m;
        }
        pk_bias(q, cr);
        if (ci + 1 < nch) {   // the next chunk's words while this one's products run
            if (c == 3) {
                wp += (size_t) W * 256;
#pragma unroll
                for (int i = 0; i < HQ; ++i) hn[i] = quad(wp, i);
            }
            const int qn = HQ + 2 * ((c + 1) & 3);
            vn0 = quad(wp, qn); vn1 = quad(wp, qn + 1);
        }
        pk_chunk<T, NC, TB>(q, cr, s, yp + ci * 18, yr, nr, acc);
    }
    const int row = blockIdx.x * 64 + lane;
    if (row < N) pk_store<NC>(out, os, r0, row, nr, acc);
}
// Q6_K rows of one block (K 256: the column-cut down): v4's tail layout, a word every 256 bytes; a loop over the 4 chunks
template <int NC, int TB>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2))) k_mmqk_lp6(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int2 * __restrict__ items,
        const void * __restrict__ y, int64_t yr, float * __restrict__ out, int64_t os, int N, size_t rg_bytes) {
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y, lane = threadIdx.x;
    if (nr == 0) return;
    const PK_GAS uint8_t * wp = (const PK_GAS uint8_t *) ((exps ? exps[e] : W0 + (size_t) e * mat_bytes) + (size_t) blockIdx.x * rg_bytes);
    const PK_CAS int * yp = (const PK_CAS int *) ((const int *) y + (int64_t) r0 * yr);
    auto word = [&](int w) { return ((const PK_GAS uint32_t *) (wp + w * 256))[lane]; };
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    uint32_t l[16], h[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) l[i] = word(i);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = word(32 + i);
    const uint32_t wd = word(52);
#pragma clang loop unroll(disable)
    for (int c = 0; c < 4; ++c) {
        const int sh = 4 * (c & 1);
        const uint32_t ws = word(48 + c);
        pk2 q[32], cr[4]; float s[4];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hh = h[i] >> sh;
#pragma unroll
            for (int ib = 0; ib < 2; ++ib)
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const int b = 2 * ib + 8 * o;
                    const uint32_t p = ((l[8 * ib + i] >> (sh + 8 * o)) & 0x000F000Fu) | ((b >= 4 ? hh >> (b - 4) : hh << (4 - b)) & 0x00300030u);
                    q[16 * ib + 2 * i + o] = pk_of(p) - (pk2) {32, 32};
                }
        }
        const float d = h2f_bits(wd & 0xFFFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) s[k] = d * (float) (int) (int8_t) (ws >> (8 * k));
        pk_bias(q, cr);
        if (c == 1) {
#pragma unroll
            for (int i = 0; i < 16; ++i) l[i] = word(16 + i);
#pragma unroll
            for (int i = 0; i < 8; ++i) h[i] = word(40 + i);
        }
        pk_chunk<GGML_TYPE_Q6_K, NC, TB>(q, cr, s, yp + c * 18, yr, nr, acc);
    }
    const int row = blockIdx.x * 64 + lane;
    if (row < N) pk_store<NC>(out, os, r0, row, nr, acc);
}

// word w of a lane's row in the v4 superblock at sb (Q quads, then single words; lin: the partial superblock, single words only).
// sb, w and lin are the same for the whole wave: scalar address arithmetic
static __device__ __forceinline__ uint32_t pk_word(const PK_GAS uint8_t * sb, int Q, int w, bool lin, int lane) {
    const bool one = lin || w >= 4 * Q;
    const int o = lin ? w * 256 : w < 4 * Q ? (w >> 2) * 1024 + (w & 3) * 4 : Q * 1024 + (w - 4 * Q) * 256;
    return *(const PK_GAS uint32_t *) (sb + (size_t) (unsigned) o + (size_t) (unsigned) (one ? lane * 4 : lane * 16));
}
static __device__ __forceinline__ uint32_t pk_align(uint32_t hi, uint32_t lo, int bytes) {   // bytes 0 .. 3
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbyte(hi, lo, (unsigned) bytes);
#else
    return (uint32_t) (((uint64_t) hi << 32 | lo) >> (8 * bytes));
#endif
}
static __device__ __forceinline__ uint32_t pk_perm(uint32_t a, uint32_t b, uint32_t s) {   // selectors 0 .. 7, 0x0C (0x00), 0x0D (0xFF)
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(a, b, s);
#else
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (s >> (8 * i)) & 0xFFu;
        r |= (c >= 0x0Du ? 0xFFu : c == 0x0Cu ? 0u : (uint32_t) (((uint64_t) a << 32 | b) >> (8 * c)) & 0xFFu) << (8 * i);
    }
    return r;
#endif
}
static __device__ __forceinline__ uint32_t pk_mask(uint32_t t) { return pk_perm(0u, 0u, t | 0x0C0C0C0Cu); }   // bytes 0 / 1 -> 0x00 / 0xFF
// 4 int8 weights (a dword) -> the pairs (0, 2), (1, 3)
static __device__ __forceinline__ void pk_split(uint32_t v, pk2 * q) { q[0] = pk_of(g9_sx_even(v)); q[1] = pk_of(g9_sx_odd(v)); }
// 4 grid bytes g (none is 0), a sign bit each in n (bits 0 .. 3) -> int8 (mv_fast.inc's apply_sgn)
static __device__ __forceinline__ uint32_t pk_sgn(uint32_t g, uint32_t n) {
    const uint32_t t = __umul24(n, 0x00204081u) & 0x01010101u;
    return (g ^ pk_mask(t)) + t;
}
// 4 indices (a byte each) -> kvalues_iq4nl (mv_mmq.inc's iq4nl_lut)
static __device__ __forceinline__ uint32_t pk_iq4(uint32_t ix) {
    const uint32_t s = ix & 0x07070707u, m = pk_mask((ix >> 3) & 0x01010101u);
    const uint32_t lo = pk_perm(0xF6EADDCFu, 0xBFAD9881u, s), hi = pk_perm(0x71594535u, 0x26190D01u, s);
    return (lo & ~m) | (hi & m);
}

// PkIq<T>: load() a chunk's raw words (chunk c of block b of the superblock at sb), decode() them to q (as pk_bias's) and the scales.
// CB: chunks a 256-weight block (4), or 1: a chunk is a superblock of two 32-weight blocks. NW: raw words
template <bool S>   // IQ3_S (S) / IQ3_XXS: 5 words around the chunk's 16 index bytes, 3 around its signs, d's, and for IQ3_S qh's and the scales'
struct PkIq3 {
    static constexpr bool ok = true;
    static constexpr int CB = 4, BS = S ? 110 : 98, G = 2, W = BS / 2, Q = W / 4, GD = S ? 8 : 4, NW = S ? 11 : 9, LDS = S ? 512 : 256;
    static __device__ __forceinline__ void init(uint32_t * lds) {
#pragma unroll
        for (int i = 0; i < LDS / 64; ++i) {
            if constexpr (S) lds[i * 64 + threadIdx.x] = iq3s_grid[i * 64 + threadIdx.x];
            else lds[i * 64 + threadIdx.x] = iq3xxs_grid[i * 64 + threadIdx.x] >> 1;   // every byte is even: their halves
        }
    }
    static __device__ __forceinline__ void load(const PK_GAS uint8_t * sb, int b, int c, bool lin, int lane, uint32_t (&v)[NW]) {
        const int B = b * BS, qw = (B + 2 + 16 * c) >> 2, sw = (B + (S ? 74 : 66) + 8 * c) >> 2;
#pragma unroll
        for (int i = 0; i < 5; ++i) v[i] = pk_word(sb, Q, qw + i, lin, lane);
#pragma unroll
        for (int i = 0; i < 3; ++i) v[5 + i] = pk_word(sb, Q, i < 2 || b == 0 ? sw + i : sw, lin, lane);   // block 1: aligned, 2 words
        v[8] = pk_word(sb, Q, B >> 2, lin, lane);
        if constexpr (S) { v[9] = pk_word(sb, Q, (B + 66 + 2 * c) >> 2, lin, lane); v[10] = pk_word(sb, Q, (B + 106 + c) >> 2, lin, lane); }
    }
    static __device__ __forceinline__ void decode(const uint32_t (&v)[NW], int b, int c, const uint32_t * lds, pk2 (&q)[32], float (&s)[4]) {
        const int B = b * BS, a = b ? 0 : 2;   // block 0's fields start 2 bytes into a word, block 1's on one
        const float d = h2f_bits(v[8] >> (8 * (B & 3)));
        uint32_t qs[4], sg[2], qh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) qs[i] = pk_align(v[i + 1], v[i], a);
#pragma unroll
        for (int i = 0; i < 2; ++i) sg[i] = pk_align(v[6 + i], v[5 + i], a);
        if constexpr (S) qh = v[9] >> (8 * ((B + 66 + 2 * c) & 3));   // 16 bits, one an index
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if constexpr (S) s[k] = d * (float) (1 + 2 * (int) ((v[10] >> (8 * ((B + 106 + c) & 3) + 4 * k)) & 15u));
            else s[k] = d * ((float) (sg[k] >> 28) + 0.5f);   // 2 x Mmqk's (ls / 2 + 1 / 4), exactly: the weights are halved
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint32_t n;   // 8 sign bits
                if constexpr (S) n = (sg[k] >> (8 * l)) & 0xFFu;
                else { const uint32_t s7 = (sg[k] >> (7 * l)) & 127u; n = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7); }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * l + h, z = 8 * k + j;   // index z of the chunk's 16
                    uint32_t ix = (qs[2 * k + (j >> 2)] >> (8 * (j & 3))) & 0xFFu;
                    if constexpr (S) ix |= (z <= 8 ? qh << (z <= 8 ? 8 - z : 0) : qh >> (z > 8 ? z - 8 : 0)) & 0x100u;
                    pk_split(pk_sgn(lds[ix], h ? n >> 4 : n & 15u), q + 16 * k + 2 * j);
                }
            }
        }
        s[2] = s[3] = 0.0f;
    }
};
template <> struct PkIq<GGML_TYPE_IQ3_S> : PkIq3<true> {};
template <> struct PkIq<GGML_TYPE_IQ3_XXS> : PkIq3<false> {};
// IQ4_XS: d and the scales' high bits (word 0), their low bits (word 1), then 8 words a chunk
template <> struct PkIq<GGML_TYPE_IQ4_XS> {
    static constexpr bool ok = true;
    static constexpr int CB = 4, BS = 136, G = 1, W = 34, Q = 8, GD = 1, NW = 10, LDS = 0;
    static __device__ __forceinline__ void init(uint32_t *) {}
    static __device__ __forceinline__ void load(const PK_GAS uint8_t * sb, int, int c, bool, int lane, uint32_t (&v)[NW]) {
        const PK_GAS uint8_t * p = sb + (size_t) (unsigned) (c * 2048);   // quad 2 c: the chunk starts at its third word
        const uint64_t a = *(const PK_GAS uint64_t *) (p + (size_t) (unsigned) (lane * 16) + 8), h = *(const PK_GAS uint64_t *) (sb + (size_t) (unsigned) (lane * 16));
        const u32x4 m = *(const PK_GAS u32x4 *) (p + (size_t) (unsigned) (lane * 16) + 1024);
        v[0] = (uint32_t) a; v[1] = (uint32_t) (a >> 32); v[2] = m.x; v[3] = m.y; v[4] = m.z; v[5] = m.w;
        v[6] = pk_word(sb, Q, 8 + 8 * c, false, lane); v[7] = pk_word(sb, Q, 9 + 8 * c, false, lane);
        v[8] = (uint32_t) h; v[9] = (uint32_t) (h >> 32);
    }
    static __device__ __forceinline__ void decode(const uint32_t (&v)[NW], int, int c, const uint32_t *, pk2 (&q)[32], float (&s)[4]) {
        const float d = h2f_bits(v[8] & 0xFFFFu);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pk_split(pk_iq4(v[4 * k + i] & 0x0F0F0F0Fu), q + 16 * k + 2 * i);
                pk_split(pk_iq4((v[4 * k + i] >> 4) & 0x0F0F0F0Fu), q + 16 * k + 8 + 2 * i);
            }
            const int j = 2 * c + k, ls = (int) (((v[9] >> (4 * j)) & 15u) | (((v[8] >> (16 + 2 * j)) & 3u) << 4));
            s[k] = d * (float) (ls - 32);
        }
        s[2] = s[3] = 0.0f;
    }
};
// a superblock of two 32-weight blocks (d, then the weights) is a chunk. IQ4_NL: 9 words, Q8_0: 17
template <bool NL>
struct PkByte {
    static constexpr bool ok = true;
    static constexpr int CB = 1, BS = NL ? 18 : 34, G = 2, W = BS / 2, Q = W / 4, GD = 1, NW = W, LDS = 0;
    static __device__ __forceinline__ void init(uint32_t *) {}
    static __device__ __forceinline__ void load(const PK_GAS uint8_t * sb, int, int, bool, int lane, uint32_t (&v)[NW]) {
#pragma unroll
        for (int i = 0; i < Q; ++i) {
            const u32x4 x = ((const PK_GAS u32x4 *) (sb + i * 1024))[lane];
            v[4 * i] = x.x; v[4 * i + 1] = x.y; v[4 * i + 2] = x.z; v[4 * i + 3] = x.w;
        }
        v[W - 1] = ((const PK_GAS uint32_t *) (sb + Q * 1024))[lane];
    }
    static __device__ __forceinline__ void decode(const uint32_t (&v)[NW], int, int, const uint32_t *, pk2 (&q)[32], float (&s)[4]) {
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int i = 0; i < (NL ? 4 : 8); ++i) {
                const uint32_t x = k ? v[(BS + 2) / 4 + i] : pk_align(v[i + 1], v[i], 2);
                if constexpr (NL) {
                    pk_split(pk_iq4(x & 0x0F0F0F0Fu), q + 16 * k + 2 * i);
                    pk_split(pk_iq4((x >> 4) & 0x0F0F0F0Fu), q + 16 * k + 8 + 2 * i);
                } else pk_split(x, q + 16 * k + 2 * i);
            }
        s[0] = h2f_bits(v[0] & 0xFFFFu); s[1] = h2f_bits(v[BS / 4] >> 16);
        s[2] = s[3] = 0.0f;
    }
};
template <> struct PkIq<GGML_TYPE_Q8_0> : PkByte<false> {};
template <> struct PkIq<GGML_TYPE_IQ4_NL> : PkByte<true> {};

// k_mmqk_lp for those types: nsb whole superblocks, then rem blocks (IQ3: 0 or 1) in the partial superblock's layout
template <ggml_type T, int NC, int TB>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2))) k_mmqk_iq(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int2 * __restrict__ items,
        const void * __restrict__ y, int64_t yr, float * __restrict__ out, int64_t os, int N, int nsb, int rem, size_t rg_bytes) {
    typedef PkIq<T> P;
    constexpr int GB = P::CB == 1 ? 1 : P::G;   // CB-chunk steps a superblock
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y, lane = threadIdx.x;
    if (nr == 0) return;
    const PK_GAS uint8_t * wp = (const PK_GAS uint8_t *) ((exps ? exps[e] : W0 + (size_t) e * mat_bytes) + (size_t) blockIdx.x * rg_bytes);
    const PK_CAS int * yp = (const PK_CAS int *) ((const int *) y + (int64_t) r0 * yr);
    const int nch = (nsb * GB + (GB == 2 ? rem : 0)) * P::CB;
    auto load = [&](int ci, uint32_t (&w)[P::NW]) {
        const int bl = ci / P::CB, sb = bl / GB;
        P::load(wp + (size_t) (unsigned) sb * (size_t) (P::W * 256), bl % GB, ci % P::CB, sb >= nsb, lane, w);
    };
    uint32_t v[P::NW];
    load(0, v);
    __shared__ uint32_t lgrid[P::LDS > 0 ? P::LDS : 1];
    if constexpr (P::LDS > 0) { P::init(lgrid); __syncthreads(); }
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
#pragma clang loop unroll(disable)
    for (int ci = 0; ci < nch; ++ci) {
        pk2 q[32], cr[2 * (8 / P::GD)]; float s[4];
        P::decode(v, ci / P::CB % GB, ci % P::CB, lgrid, q, s);
        pk_bias_iq<P::GD>(q, cr);
        if (ci + 1 < nch) load(ci + 1, v);   // the next chunk's words while this one's products run
        pk_chunk<T, NC, TB>(q, cr, s, yp + ci * 18, yr, nr, acc);
    }
    const int row = blockIdx.x * 64 + lane;
    if (row < N) pk_store<NC>(out, os, r0, row, nr, acc);
}

} // namespace pkm

// Columns an item of the packed kernels: 16, or 0: they don't take W (not gfx900, which lacks v_dot4_i32_i8, another type or layout,
// G9_MMQK_PK=0)
int mmqk_pk_cols(const DevMat & W) {
    static const bool on = [] {
        if (const char * e = getenv("G9_MMQK_PK")) return atoi(e) != 0;
        hipDeviceProp_t p; int d = 0;
        return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && strncmp(p.gcnArchName, "gfx900", 6) == 0;
    }();
    const V4Layout & L = W.L;
    const bool k45 = (L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K) && L.rem == 0, k6 = L.type == GGML_TYPE_Q6_K && L.nsb_full == 0 && L.rem == 1;
    static const bool iq_on = !getenv("G9_MMQK_PK_IQ") || atoi(getenv("G9_MMQK_PK_IQ")) != 0;   // 0: k_mmqk_iq's types are not taken
    const bool iq3 = (L.type == GGML_TYPE_IQ3_S || L.type == GGML_TYPE_IQ3_XXS) && L.rem <= 1;
    const bool iq = iq_on && (iq3 || ((L.type == GGML_TYPE_IQ4_XS || L.type == GGML_TYPE_IQ4_NL || L.type == GGML_TYPE_Q8_0) && L.rem == 0));
    return on && !L.row && (k45 || k6 || iq) ? 16 : 0;
}
// mv_mmq_items on the packed kernels, items of up to mmqk_pk_cols(W) rows: the same outputs bit for bit
void mmqk_pk_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    if (!mmqk_pk_cols(W)) throw std::runtime_error(std::string("mmqk_pk_items: ") + ggml_type_name(L.type));
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
        const int2 * it = (const int2 *) items + i0;
        const int64_t yr = ys * 9;
        const int N = (int) L.N, nsb = (int) L.nsb_full;
        if (L.type == GGML_TYPE_Q4_K) pkm::k_mmqk_lp<GGML_TYPE_Q4_K, 16, 4><<<grid, 64, 0, s>>>(W.d, W.exps, L.mat_bytes, it, y, yr, out, os, N, nsb, L.rg_bytes);
        else if (L.type == GGML_TYPE_Q5_K) pkm::k_mmqk_lp<GGML_TYPE_Q5_K, 16, 4><<<grid, 64, 0, s>>>(W.d, W.exps, L.mat_bytes, it, y, yr, out, os, N, nsb, L.rg_bytes);
#define G9_C(T) else if (L.type == T) pkm::k_mmqk_iq<T, 16, 4><<<grid, 64, 0, s>>>(W.d, W.exps, L.mat_bytes, it, y, yr, out, os, N, nsb, L.rem, L.rg_bytes);
        G9_C(GGML_TYPE_IQ3_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_IQ4_NL) G9_C(GGML_TYPE_Q8_0)
#undef G9_C
        else pkm::k_mmqk_lp6<16, 4><<<grid, 64, 0, s>>>(W.d, W.exps, L.mat_bytes, it, y, yr, out, os, N, L.rg_bytes);
    }
}
