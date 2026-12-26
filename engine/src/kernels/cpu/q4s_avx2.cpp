// src/kernels/cpu/q4s_avx2.cpp - the AVX2 + FMA + F16C (+ AVX-VNNI) tier of the Q4S (.strata S_K) expert rows of the CPU pool.
//
// Compiled with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC; cmake/backends/cpu.cmake), so it holds nothing but the kernels (#795):
// internal linkage for every helper, no STL, no shared inline function, no static initialiser.
// q4s_cpu.cpp calls these functions only after cpu_avx2_ok() (and passes use_vnni=true only when cpu_avxvnni_ok()).
#include "q4s_cpu_kern.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define Q4S_VNNI_FN __attribute__((target("avxvnni")))
#else
#define Q4S_VNNI_FN
#endif

namespace strata::kernels::cpu::q4s {

namespace {
#include "q4s_unpack.inl"

static constexpr float kQ4sNorm128 = 0.08838834764831844f;   // 1 / sqrt(128)

static inline float hsum8_ps(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum8_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline __m256i dpbusd_avx2(__m256i acc, __m256i u8, __m256i s8) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1)));
}

#if STRATA_AVXVNNI
Q4S_VNNI_FN static inline __m256i dpbusd_vnni(__m256i acc, __m256i u8, __m256i s8) {
    return _mm256_dpbusd_avx_epi32(acc, u8, s8);
}
#endif

// Unpack 64 S3_K weights (16B lo2 + 8B hi1) -> two __m256i of uint8 in [0..7] (zero scalar loops)
static inline void unpack64_s3k_vec(const uint8_t* lo16, const uint8_t* hi8, __m256i& vq0, __m256i& vq1) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo16));
    const __m128i m2 = _mm_set1_epi8(0x03);
    const __m128i b0 = _mm_and_si128(raw, m2);
    const __m128i b1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m2);
    const __m128i b2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m2);
    const __m128i b3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m2);
    const __m128i p01_lo = _mm_unpacklo_epi8(b0, b1);
    const __m128i p01_hi = _mm_unpackhi_epi8(b0, b1);
    const __m128i p23_lo = _mm_unpacklo_epi8(b2, b3);
    const __m128i p23_hi = _mm_unpackhi_epi8(b2, b3);
    const __m256i lo0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(p01_lo, p23_lo)),
        _mm_unpackhi_epi16(p01_lo, p23_lo), 1);
    const __m256i lo1 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(p01_hi, p23_hi)),
        _mm_unpackhi_epi16(p01_hi, p23_hi), 1);

    const __m256i h64 = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(hi8)));
    const __m256i bsel = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i four = _mm256_set1_epi8(4);
    const __m256i h0_sh = _mm256_shuffle_epi8(h64, _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i h1_sh = _mm256_shuffle_epi8(h64, _mm256_setr_epi8(
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7));
    vq0 = _mm256_or_si256(lo0, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h0_sh, bsel), bsel), four));
    vq1 = _mm256_or_si256(lo1, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h1_sh, bsel), bsel), four));
}

// Templated Q8 row dot kernels for plain AVX2 (VNNI=false) and AVX-VNNI (VNNI=true).
// Keeping separate non-VNNI and Q4S_VNNI_FN instantiations guarantees zero VEX-VNNI emission in plain AVX2 code.
#define Q4S_DEFINE_Q8_KERNELS(NS, FN_ATTR, DOT_FN)                                                                         \
namespace NS {                                                                                                             \
                                                                                                                           \
template <int NT_FIXED>                                                                                                    \
FN_ATTR static void e8p_dot_rows(const uint8_t* wbase, int r0, int r1, int nsb, const Q4sQ8Group64* const* xq, int nt_arg, \
                                 const strata::q4lite::cpu::Rdna23Tables& tab, float* out_base, int out_stride,            \
                                 int out_row_base) {                                                                       \
    const int nt = (NT_FIXED > 0) ? NT_FIXED : nt_arg;                                                                     \
    constexpr int MAX_T = (NT_FIXED > 0) ? NT_FIXED : 16;                                                                  \
    const size_t row_bytes = static_cast<size_t>(nsb) * 70u;                                                               \
    const uint64_t* e8p64 = tab.e8p_u64;                                                                                   \
    const __m256i shuf_sg0 = _mm256_setr_epi8(                                                                             \
        1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);                   \
    const __m256i shuf_sg1 = _mm256_setr_epi8(                                                                             \
        9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15, 15); \
    const __m256i bsel = _mm256_setr_epi8(                                                                                 \
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),                  \
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));                 \
    const __m256i ones8 = _mm256_set1_epi8(1);                                                                             \
                                                                                                                           \
    for (int r = r0; r < r1; ++r) {                                                                                        \
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;                                                   \
        if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + row_bytes), _MM_HINT_T0);                         \
        __m256 accf[MAX_T];                                                                                                \
        for (int t = 0; t < nt; ++t) accf[t] = _mm256_setzero_ps();                                                        \
        for (int sb = 0; sb < nsb; ++sb) {                                                                                 \
            const uint8_t* blk = row + static_cast<size_t>(sb) * 70u;                                                      \
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));                                             \
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));                          \
            const uint8_t* pl = blk + 6;                                                                                   \
            for (int g = 0; g < 4; ++g) {                                                                                  \
                const float eff = D * tab.div255[blk[2 + g]];                                                              \
                const uint8_t* pg = pl + g * 16;                                                                           \
                const __m256i raw256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pg))); \
                const __m256i vs0 = _mm256_or_si256(                                                                       \
                    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(raw256, shuf_sg0), bsel), bsel), ones8);        \
                const __m256i vs1 = _mm256_or_si256(                                                                       \
                    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(raw256, shuf_sg1), bsel), bsel), ones8);        \
                const __m256i vm0 = _mm256_set_epi64x(                                                                     \
                    static_cast<long long>(e8p64[pg[6]]), static_cast<long long>(e8p64[pg[4]]),                            \
                    static_cast<long long>(e8p64[pg[2]]), static_cast<long long>(e8p64[pg[0]]));                           \
                const __m256i vm1 = _mm256_set_epi64x(                                                                     \
                    static_cast<long long>(e8p64[pg[14]]), static_cast<long long>(e8p64[pg[12]]),                          \
                    static_cast<long long>(e8p64[pg[10]]), static_cast<long long>(e8p64[pg[8]]));                          \
                const int gid = sb * 4 + g;                                                                                \
                for (int t = 0; t < nt; ++t) {                                                                             \
                    const Q4sQ8Group64& xg = xq[t][gid];                                                                   \
                    const __m256i vx0 = _mm256_sign_epi8(                                                                  \
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(xg.qs + 0)), vs0);                              \
                    const __m256i vx1 = _mm256_sign_epi8(                                                                  \
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(xg.qs + 32)), vs1);                             \
                    __m256i isum = DOT_FN(_mm256_setzero_si256(), vm0, vx0);                                               \
                    isum = DOT_FN(isum, vm1, vx1);                                                                         \
                    accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(eff * xg.d), _mm256_cvtepi32_ps(isum), accf[t]);              \
                }                                                                                                          \
            }                                                                                                              \
        }                                                                                                                  \
        for (int t = 0; t < nt; ++t)                                                                                       \
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = hsum8_ps(accf[t]);                        \
    }                                                                                                                      \
}                                                                                                                          \
                                                                                                                           \
template <int NT_FIXED>                                                                                                    \
FN_ATTR static void s3k_dot_rows(const uint8_t* wbase, int r0, int r1, int nsb, const Q4sQ8Group64* const* xq, int nt_arg, \
                                 const strata::q4lite::cpu::Rdna23Tables& tab, float* out_base, int out_stride,            \
                                 int out_row_base) {                                                                       \
    const int nt = (NT_FIXED > 0) ? NT_FIXED : nt_arg;                                                                     \
    constexpr int MAX_T = (NT_FIXED > 0) ? NT_FIXED : 16;                                                                  \
    const size_t row_bytes = static_cast<size_t>(nsb) * 102u;                                                              \
    for (int r = r0; r < r1; ++r) {                                                                                        \
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;                                                   \
        if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + row_bytes), _MM_HINT_T0);                         \
        __m256 accf[MAX_T];                                                                                                \
        float bias[MAX_T];                                                                                                 \
        for (int t = 0; t < nt; ++t) { accf[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }                                    \
        for (int sb = 0; sb < nsb; ++sb) {                                                                                 \
            const uint8_t* blk = row + static_cast<size_t>(sb) * 102u;                                                     \
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));                                             \
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));                          \
            const uint8_t* pl = blk + 6;                                                                                   \
            for (int g = 0; g < 4; ++g) {                                                                                  \
                const float eff = D * tab.div255[blk[2 + g]];                                                              \
                __m256i vq0, vq1;                                                                                          \
                unpack64_s3k_vec(pl + g * 16, pl + 64 + g * 8, vq0, vq1);                                                  \
                const int gid = sb * 4 + g;                                                                                \
                for (int t = 0; t < nt; ++t) {                                                                             \
                    const Q4sQ8Group64& xg = xq[t][gid];                                                                   \
                    __m256i isum = DOT_FN(_mm256_setzero_si256(), vq0,                                                     \
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(xg.qs + 0)));                 \
                    isum = DOT_FN(isum, vq1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xg.qs + 32)));             \
                    accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(eff * xg.d), _mm256_cvtepi32_ps(isum), accf[t]);              \
                    bias[t] = std::fmaf(-3.5f * eff, xg.s, bias[t]);                                                       \
                }                                                                                                          \
            }                                                                                                              \
        }                                                                                                                  \
        for (int t = 0; t < nt; ++t)                                                                                       \
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = hsum8_ps(accf[t]) + bias[t];              \
    }                                                                                                                      \
}                                                                                                                          \
                                                                                                                           \
template <int NT_FIXED>                                                                                                    \
FN_ATTR static void s4k_dot_rows(const uint8_t* wbase, int r0, int r1, int nsb, const Q4sQ8Group64* const* xq, int nt_arg, \
                                 const strata::q4lite::cpu::Rdna23Tables& tab, float* out_base, int out_stride,            \
                                 int out_row_base) {                                                                       \
    const int nt = (NT_FIXED > 0) ? NT_FIXED : nt_arg;                                                                     \
    constexpr int MAX_T = (NT_FIXED > 0) ? NT_FIXED : 16;                                                                  \
    const size_t row_bytes = static_cast<size_t>(nsb) * 134u;                                                              \
    const __m256i mask4 = _mm256_set1_epi8(0x0F);                                                                          \
    for (int r = r0; r < r1; ++r) {                                                                                        \
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;                                                   \
        if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + row_bytes), _MM_HINT_T0);                         \
        __m256 accf[MAX_T];                                                                                                \
        float bias[MAX_T];                                                                                                 \
        for (int t = 0; t < nt; ++t) { accf[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }                                    \
        for (int sb = 0; sb < nsb; ++sb) {                                                                                 \
            const uint8_t* blk = row + static_cast<size_t>(sb) * 134u;                                                     \
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));                                             \
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));                          \
            const uint8_t* pl = blk + 6;                                                                                   \
            for (int g = 0; g < 4; ++g) {                                                                                  \
                const float eff = D * tab.div255[blk[2 + g]];                                                              \
                const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + g * 32));                       \
                const __m256i lo = _mm256_and_si256(p, mask4);                                                             \
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask4);                                       \
                const __m256i u0 = _mm256_unpacklo_epi8(lo, hi);                                                           \
                const __m256i u1 = _mm256_unpackhi_epi8(lo, hi);                                                           \
                const __m256i vq0 = _mm256_permute2x128_si256(u0, u1, 0x20);                                               \
                const __m256i vq1 = _mm256_permute2x128_si256(u0, u1, 0x31);                                               \
                const int gid = sb * 4 + g;                                                                                \
                for (int t = 0; t < nt; ++t) {                                                                             \
                    const Q4sQ8Group64& xg = xq[t][gid];                                                                   \
                    __m256i isum = DOT_FN(_mm256_setzero_si256(), vq0,                                                     \
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(xg.qs + 0)));                 \
                    isum = DOT_FN(isum, vq1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xg.qs + 32)));             \
                    accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(eff * xg.d), _mm256_cvtepi32_ps(isum), accf[t]);              \
                    bias[t] = std::fmaf(-7.5f * eff, xg.s, bias[t]);                                                       \
                }                                                                                                          \
            }                                                                                                              \
        }                                                                                                                  \
        for (int t = 0; t < nt; ++t)                                                                                       \
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = hsum8_ps(accf[t]) + bias[t];              \
    }                                                                                                                      \
}                                                                                                                          \
                                                                                                                           \
FN_ATTR static void dispatch_q8(int code, const uint8_t* wbase, int r0, int r1, int nsb, const Q4sQ8Group64* const* xq,    \
                                int nt, const strata::q4lite::cpu::Rdna23Tables& tab, float* out_base, int out_stride,     \
                                int out_row_base) {                                                                        \
    if (code == 7) {                                                                                                       \
        switch (nt) {                                                                                                      \
        case 1: e8p_dot_rows<1>(wbase, r0, r1, nsb, xq, 1, tab, out_base, out_stride, out_row_base); return;               \
        case 2: e8p_dot_rows<2>(wbase, r0, r1, nsb, xq, 2, tab, out_base, out_stride, out_row_base); return;               \
        case 3: e8p_dot_rows<3>(wbase, r0, r1, nsb, xq, 3, tab, out_base, out_stride, out_row_base); return;               \
        case 4: e8p_dot_rows<4>(wbase, r0, r1, nsb, xq, 4, tab, out_base, out_stride, out_row_base); return;               \
        default: e8p_dot_rows<0>(wbase, r0, r1, nsb, xq, nt, tab, out_base, out_stride, out_row_base); return;             \
        }                                                                                                                  \
    } else if (code == 3) {                                                                                                \
        switch (nt) {                                                                                                      \
        case 1: s3k_dot_rows<1>(wbase, r0, r1, nsb, xq, 1, tab, out_base, out_stride, out_row_base); return;               \
        case 2: s3k_dot_rows<2>(wbase, r0, r1, nsb, xq, 2, tab, out_base, out_stride, out_row_base); return;               \
        case 3: s3k_dot_rows<3>(wbase, r0, r1, nsb, xq, 3, tab, out_base, out_stride, out_row_base); return;               \
        case 4: s3k_dot_rows<4>(wbase, r0, r1, nsb, xq, 4, tab, out_base, out_stride, out_row_base); return;               \
        default: s3k_dot_rows<0>(wbase, r0, r1, nsb, xq, nt, tab, out_base, out_stride, out_row_base); return;             \
        }                                                                                                                  \
    } else if (code == 4) {                                                                                                \
        switch (nt) {                                                                                                      \
        case 1: s4k_dot_rows<1>(wbase, r0, r1, nsb, xq, 1, tab, out_base, out_stride, out_row_base); return;               \
        case 2: s4k_dot_rows<2>(wbase, r0, r1, nsb, xq, 2, tab, out_base, out_stride, out_row_base); return;               \
        case 3: s4k_dot_rows<3>(wbase, r0, r1, nsb, xq, 3, tab, out_base, out_stride, out_row_base); return;               \
        case 4: s4k_dot_rows<4>(wbase, r0, r1, nsb, xq, 4, tab, out_base, out_stride, out_row_base); return;               \
        default: s4k_dot_rows<0>(wbase, r0, r1, nsb, xq, nt, tab, out_base, out_stride, out_row_base); return;             \
        }                                                                                                                  \
    }                                                                                                                      \
}                                                                                                                          \
}  // namespace NS

Q4S_DEFINE_Q8_KERNELS(q8_avx2, , dpbusd_avx2)
#if STRATA_AVXVNNI
Q4S_DEFINE_Q8_KERNELS(q8_vnni, Q4S_VNNI_FN, dpbusd_vnni)
#endif
#undef Q4S_DEFINE_Q8_KERNELS

}  // namespace

void avx2_quantize_q8_64(const float* src, int K, Q4sQ8Group64* dst) {
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vones8 = _mm256_set1_epi8(1);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const int ng = K >> 6;
    for (int g = 0; g < ng; ++g) {
        const float* p = src + g * 64;
        __m256 m0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(p + 0), vabs), _mm256_and_ps(_mm256_loadu_ps(p + 8), vabs));
        __m256 m1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(p + 16), vabs), _mm256_and_ps(_mm256_loadu_ps(p + 24), vabs));
        __m256 m2 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(p + 32), vabs), _mm256_and_ps(_mm256_loadu_ps(p + 40), vabs));
        __m256 m3 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(p + 48), vabs), _mm256_and_ps(_mm256_loadu_ps(p + 56), vabs));
        __m256 m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const __m256 vinv = _mm256_set1_ps(d > 0.0f ? (127.0f / amax) : 0.0f);

        auto pack32 = [&](const float* s, int8_t* out_q) -> __m256i {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + 0), vinv));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + 8), vinv));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + 16), vinv));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + 24), vinv));
            __m256i q = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
            q = _mm256_permutevar8x32_epi32(q, perm);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_q), q);
            return q;
        };

        __m256i q0 = pack32(p + 0, dst[g].qs + 0);
        __m256i q1 = pack32(p + 32, dst[g].qs + 32);
        __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(vones8, q0), vones16);
        __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(vones8, q1), vones16);
        dst[g].d = d;
        dst[g].s = d * static_cast<float>(hsum8_epi32(_mm256_add_epi32(s0, s1)));
    }
}

void avx2_fwht128(const float* src, float* dst, int K) {
    const __m256 vnorm = _mm256_set1_ps(kQ4sNorm128);
    alignas(32) float v[128];
    for (int b = 0; b < K / 128; ++b) {
        std::memcpy(v, src + b * 128, 128 * sizeof(float));
        for (int h = 1; h < 8; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        for (int h = 8; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; j += 8) {
                    const __m256 a = _mm256_load_ps(v + j);
                    const __m256 c = _mm256_load_ps(v + j + h);
                    _mm256_store_ps(v + j, _mm256_add_ps(a, c));
                    _mm256_store_ps(v + j + h, _mm256_sub_ps(a, c));
                }
            }
        }
        float* out = dst + b * 128;
        for (int i = 0; i < 128; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_load_ps(v + i), vnorm));
        }
    }
}

void avx2_dot_rows_q8(int code, const uint8_t* wbase, int r0, int r1, int nsb, const Q4sQ8Group64* const* xq_ptrs, int nt,
                      const strata::q4lite::cpu::Rdna23Tables& tab, float* out_base, int out_stride, int out_row_base,
                      bool use_vnni) {
#if STRATA_AVXVNNI
    if (use_vnni) {
        q8_vnni::dispatch_q8(code, wbase, r0, r1, nsb, xq_ptrs, nt, tab, out_base, out_stride, out_row_base);
        return;
    }
#else
    (void)use_vnni;
#endif
    q8_avx2::dispatch_q8(code, wbase, r0, r1, nsb, xq_ptrs, nt, tab, out_base, out_stride, out_row_base);
}

void avx2_transpose_vec(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* s = src + sb * 256;
        float* d = dst + sb * 256;
        for (int b = 0; b < 4; ++b) {
            const float* p = s + b * 64;
            __m256 r0 = _mm256_loadu_ps(p + 0);
            __m256 r1 = _mm256_loadu_ps(p + 8);
            __m256 r2 = _mm256_loadu_ps(p + 16);
            __m256 r3 = _mm256_loadu_ps(p + 24);
            __m256 r4 = _mm256_loadu_ps(p + 32);
            __m256 r5 = _mm256_loadu_ps(p + 40);
            __m256 r6 = _mm256_loadu_ps(p + 48);
            __m256 r7 = _mm256_loadu_ps(p + 56);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_store_ps(d + 0 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x20));
            _mm256_store_ps(d + 1 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x20));
            _mm256_store_ps(d + 2 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x20));
            _mm256_store_ps(d + 3 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x20));
            _mm256_store_ps(d + 4 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x31));
            _mm256_store_ps(d + 5 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x31));
            _mm256_store_ps(d + 6 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x31));
            _mm256_store_ps(d + 7 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x31));
        }
    }
}

void avx2_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs,
                   int nt, const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride,
                   int out_row_base) {
    const size_t row_bytes = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
    const bool has_half = (half != 0.0f);
    const __m256 vhalf = _mm256_set1_ps(half);

    alignas(32) int32_t qt[8][32];
    __m256 acc[16][4];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            acc[t][0] = _mm256_setzero_ps();
            acc[t][1] = _mm256_setzero_ps();
            acc[t][2] = _mm256_setzero_ps();
            acc[t][3] = _mm256_setzero_ps();
        }
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));
            const __m256 eff[4] = {
                _mm256_set1_ps(D * tab.div255[blk[2]]),
                _mm256_set1_ps(D * tab.div255[blk[3]]),
                _mm256_set1_ps(D * tab.div255[blk[4]]),
                _mm256_set1_ps(D * tab.div255[blk[5]]),
            };
            q4s_unpack_sb_transposed(code, blk + 6, tab, e8p, qt);

            __m256 qf[4][8];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 8; ++j) {
                    __m256 v = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(&qt[j][g * 8])));
                    if (has_half) v = _mm256_sub_ps(v, vhalf);
                    qf[g][j] = v;
                }
            }
            const int sb_off = sb * 256;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_t_ptrs[t] + sb_off;
                for (int g = 0; g < 4; ++g) {
                    __m256 s = _mm256_setzero_ps();
                    s = _mm256_fmadd_ps(qf[g][0], _mm256_load_ps(xt + 0 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][1], _mm256_load_ps(xt + 1 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][2], _mm256_load_ps(xt + 2 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][3], _mm256_load_ps(xt + 3 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][4], _mm256_load_ps(xt + 4 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][5], _mm256_load_ps(xt + 5 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][6], _mm256_load_ps(xt + 6 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][7], _mm256_load_ps(xt + 7 * 32 + g * 8), s);
                    acc[t][g] = _mm256_fmadd_ps(eff[g], s, acc[t][g]);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            const __m256 v16_lo = _mm256_add_ps(acc[t][0], acc[t][2]);
            const __m256 v16_hi = _mm256_add_ps(acc[t][1], acc[t][3]);
            const __m256 v8 = _mm256_add_ps(v16_lo, v16_hi);
            const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1));
            const __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
            const __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = _mm_cvtss_f32(v1);
        }
    }
}

}  // namespace strata::kernels::cpu::q4s
