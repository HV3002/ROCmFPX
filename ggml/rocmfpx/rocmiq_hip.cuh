#pragma once

// ROCmIQ2_XXS / ROCmIQ1_S device helpers for the HIP backend
#include <cstdint>

// ROCmIQ1_S codebook (rocmfpx_rocmiq1_codebook), one int8x4 row per word, byte j = weight j
static __device__ __constant__ const uint32_t rocmfpx_rocmiq1_codebook_i32[64] = {
    0xfbf5dc83, 0xdc0e3396, 0x361c18a3, 0x2dc733a8, 0x384cceb3, 0x4edddeb5, 0xdd4ad3b6, 0xae01d7ba,
    0xc6a1fbba, 0xfbe1fabd, 0x05059dbf, 0x02532bc4, 0xe5bb51cd, 0x15adbfd1, 0xa9ed2cd5, 0xab4a20d6,
    0x3b1f60d7, 0xe018ffd9, 0x07fc32db, 0x1c21e9dc, 0x6d1afce7, 0xdf1370ea, 0x2d9911eb, 0xc4c7aeed,
    0x5101aaf1, 0xe5c605f1, 0xfaf2cdf3, 0x2be401f3, 0x495f12f4, 0x66df30f6, 0xcb289dfb, 0xf072efff,
    0x81f0eb05, 0x284bac0b, 0xe428260a, 0x261e1b0b, 0x23d0690b, 0xc9f8fb0f, 0xf129df11, 0x035c5215,
    0x59bfd617, 0xfde62d17, 0xa73fe019, 0x11eb8e1d, 0xf9912e1f, 0x2c0bdb21, 0xa1214120, 0xb9cd4920,
    0xb3abf523, 0x05d3e924, 0x0395c829, 0x491e4a34, 0x6b19ec3d, 0x2956fc3d, 0xfc0b053e, 0xc9ebb940,
    0x3fcd1f43, 0xf4075b4a, 0xd752194d, 0xf137bb57, 0xb500075e, 0x25e6c764, 0xefc31365, 0x1f181579,
};

// ROCmFP-G: gain of a 2-bit index, FP16 scale of 128 weights
static __device__ __forceinline__ float rocmfpg_gain_cuda(const uint32_t i) {
    return (i & 2u) ? ((i & 1u) ? 1.48f : 1.12f) : ((i & 1u) ? 0.86f : 0.62f);
}

static __device__ __forceinline__ float rocmfpg_scale_cuda(const block_rocmfpg * x, const int h) {
    const ggml_half2 d = *(const ggml_half2 *) x->d;
    return h == 0 ? __low2float(d) : __high2float(d);
}

// ROCmIQ sub scale of the 64 weights g: UE4M3 block scale * 2^(-k_g/2)
static __device__ __forceinline__ float rocmfpx_rocmiq_sub_scale_cuda(const uint32_t sc, const int g) {
    const uint32_t k = (sc >> (8 + 2*g)) & 3u;
    const uint32_t e = sc & 0xFFu;
    float d = 0.0f;
    if (e <= 0x7e) {
        const uint32_t ex = (e >> 3) & 0xF, man = e & 0x7;
        d = ex == 0 ? (float) man * (1.0f / 1024.0f) : __uint_as_float((ex + 119u) << 23 | man << 20);
    }
    return d * ((k & 1u) ? 0.70710678118654752f : 1.0f) * ((k & 2u) ? 0.5f : 1.0f);
}
