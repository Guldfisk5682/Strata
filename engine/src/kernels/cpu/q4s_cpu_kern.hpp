// src/kernels/cpu/q4s_cpu_kern.hpp - the Q4S (.strata S_K) row kernels of the CPU pool's wider x86 tiers, as plain functions.
//
// q4s_cpu.cpp (baseline ISA: the CPU check, the tables, the NEON and scalar tiers, the batching) calls them only after its CPU
// check.  q4s_avx2.cpp is compiled for AVX2 + FMA + F16C (/arch:AVX2 on MSVC-style compilers); the AVX-512 tier is q4lite's own
// q4_moe_cpu_rdna23_avx512.cpp (q4_moe_cpu_rdna23_kern.hpp).  #795: those files hold no STL, no shared inline function and no
// static initialiser.  Contraction is off on all of them, so the FP32 tier is q4_moe_cpu.cpp's scalar expert bit for bit.
//
// Fast INT8 (Q8-64 activation + AVX2 / AVX-VNNI) tier for S2_E8P (code 7), S3_K (code 3) and S4_K (code 4) delivers ~4x faster
// CPU MoE decode on Alder Lake / Raptor Lake / Zen 2-3 CPUs while matching GPU dp4a Q8 activation precision (rel_rmse ~0.006).
#pragma once

#include <cstdint>

#include "q4_moe_cpu_rdna23_kern.hpp"   // Rdna23Tables, r23_avx512_transpose_vec, r23_avx512_dot_rows

namespace strata::kernels::cpu::q4s {

struct alignas(32) Q4sQ8Group64 {
    int8_t qs[64];
    float d;
    float s;   // d * sum(qs[0..63])
};

/// x[K] (K % 256 == 0) into the per-superblock transposed layout x_T[j][l] = x[8 l + j]; dst 32-byte aligned
void avx2_transpose_vec(const float* src, int K, float* dst);
/// Quantize float x[K] (K % 64 == 0) into per-64-element symmetric int8 groups; dst 32-byte aligned
void avx2_quantize_q8_64(const float* src, int K, Q4sQ8Group64* dst);
/// Vectorized normalized 128-point block Hadamard transform (K % 128 == 0)
void avx2_fwht128(const float* src, float* dst, int K);
/// Exact FP32 reference AVX2 dot rows (all codes 1..8)
void avx2_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs,
                   int nt, const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride,
                   int out_row_base);
/// Fast Q8-64 AVX2 / AVX-VNNI INT8 dot rows for code 7 (S2_E8P), code 3 (S3_K), code 4 (S4_K), nt <= 16
void avx2_dot_rows_q8(int code, const uint8_t* wbase, int r0, int r1, int nsb, const Q4sQ8Group64* const* xq_ptrs, int nt,
                      const strata::q4lite::cpu::Rdna23Tables& tab, float* out_base, int out_stride, int out_row_base,
                      bool use_vnni);

}  // namespace strata::kernels::cpu::q4s
