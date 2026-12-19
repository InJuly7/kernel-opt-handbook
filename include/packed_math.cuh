#pragma once
#include "benchmark.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

#ifndef PACK_BF16
#define PACK_BF16 0
#endif
#if PACK_BF16
#define PACK_SUFFIX "bf16"
#define PACK_PAIR_SUFFIX "bf16x2"
#define PACK_EX2_SUFFIX "ftz.bf16"
#define PACK_EX2_PAIR_SUFFIX "ftz.bf16x2"
#else
#define PACK_SUFFIX "f16"
#define PACK_PAIR_SUFFIX "f16x2"
#define PACK_EX2_SUFFIX "f16"
#define PACK_EX2_PAIR_SUFFIX "f16x2"
#endif

namespace packed_math {
using Scalar = std::conditional_t<PACK_BF16, __nv_bfloat16, __half>;
constexpr int Threads = 128, Pairs = 1 << 17;
constexpr int Steps = 128;

inline uint16_t encode(float value) {
  Scalar scalar = Scalar(value);
  uint16_t bits;
  std::memcpy(&bits, &scalar, sizeof(bits));
  return bits;
}
inline float decode(uint16_t bits) {
  Scalar scalar;
  std::memcpy(&scalar, &bits, sizeof(bits));
  return float(scalar);
}
inline float rounded(float value) { return decode(encode(value)); }
inline uint32_t pack(uint16_t lo, uint16_t hi) { return uint32_t(lo) | (uint32_t(hi) << 16); }

#define PACK_BINARY(NAME, PTX, REF) \
struct NAME { \
  __device__ static uint16_t scalar(uint16_t a, uint16_t b, uint16_t) { \
    uint16_t d; asm volatile(PTX "." PACK_SUFFIX " %0, %1, %2;" : "=h"(d) : "h"(a), "h"(b)); return d; \
  } \
  __device__ static uint32_t pair(uint32_t a, uint32_t b, uint32_t) { \
    uint32_t d; asm volatile(PTX "." PACK_PAIR_SUFFIX " %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; \
  } \
  static float reference(float a, float b, float) { return REF; } \
};

#define PACK_UNARY(NAME, PTX, REF) \
struct NAME { \
  __device__ static uint16_t scalar(uint16_t a, uint16_t, uint16_t) { \
    uint16_t d; asm volatile(PTX "." PACK_SUFFIX " %0, %1;" : "=h"(d) : "h"(a)); return d; \
  } \
  __device__ static uint32_t pair(uint32_t a, uint32_t, uint32_t) { \
    uint32_t d; asm volatile(PTX "." PACK_PAIR_SUFFIX " %0, %1;" : "=r"(d) : "r"(a)); return d; \
  } \
  static float reference(float a, float, float) { return REF; } \
};

PACK_BINARY(Add, "add.rn", a + b)
PACK_BINARY(Sub, "sub.rn", a - b)
PACK_BINARY(Mul, "mul.rn", a * b)
PACK_BINARY(Min, "min", std::fmin(a, b))
PACK_BINARY(Max, "max", std::fmax(a, b))
PACK_UNARY(Neg, "neg", -a)
PACK_UNARY(Abs, "abs", std::abs(a))
PACK_UNARY(Tanh, "tanh.approx", std::tanh(a))

struct Fma {
  __device__ static uint16_t scalar(uint16_t a, uint16_t b, uint16_t c) {
    uint16_t d; asm volatile("fma.rn." PACK_SUFFIX " %0, %1, %2, %3;" : "=h"(d) : "h"(a), "h"(b), "h"(c)); return d;
  }
  __device__ static uint32_t pair(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d; asm volatile("fma.rn." PACK_PAIR_SUFFIX " %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
  }
  static float reference(float a, float b, float c) { return std::fma(a, b, c); }
};

struct Exp2 {
  // Negating the previous output keeps the recurrent exponential bounded.
  __device__ static uint16_t scalar(uint16_t a, uint16_t, uint16_t) {
    uint16_t d; a ^= 0x8000;
    asm volatile("ex2.approx." PACK_EX2_SUFFIX " %0, %1;" : "=h"(d) : "h"(a)); return d;
  }
  __device__ static uint32_t pair(uint32_t a, uint32_t, uint32_t) {
    uint32_t d; a ^= 0x80008000u;
    asm volatile("ex2.approx." PACK_EX2_PAIR_SUFFIX " %0, %1;" : "=r"(d) : "r"(a)); return d;
  }
  static float reference(float a, float, float) { return std::exp2(-a); }
};

#undef PACK_BINARY
#undef PACK_UNARY

// Both paths use the same logical inputs and output values. The packed kernel
// maps two elements per thread and one pair instruction. The recurrence amplifies ALU costs.
template <typename Op> constexpr int steps_for =
    (std::is_same_v<Op, Neg> || std::is_same_v<Op, Abs> || std::is_same_v<Op, Min> || std::is_same_v<Op, Max> || std::is_same_v<Op, Tanh> || std::is_same_v<Op, Exp2>) ? 1 : Steps;

// Scalar thread-per-element path reflects a real un-packed elementwise operator.
// The prior two-elements-per-thread experiment was frequently auto-packed by ptxas.
template <typename Op>
__global__ void scalar_thread(const uint16_t* input, const uint16_t* b, const uint16_t* c, uint16_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint16_t x = input[i], y = b[i], z = c[i];
#pragma unroll 4
  for (int step = 0; step < steps_for<Op>; ++step) x = Op::scalar(x, y, z);
  output[i] = x;
}

template <typename Op, bool Packed>
__global__ void arithmetic(const uint32_t* input, const uint32_t* b, const uint32_t* c, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t x = input[i], y = b[i], z = c[i];
  if constexpr (Packed) {
#pragma unroll 4
    for (int step = 0; step < steps_for<Op>; ++step) x = Op::pair(x, y, z);
    output[i] = x;
  } else {
    uint16_t lo = x, hi = x >> 16, ylo = y, yhi = y >> 16, zlo = z, zhi = z >> 16;
#pragma unroll 4
    for (int step = 0; step < steps_for<Op>; ++step) {
      lo = Op::scalar(lo, ylo, zlo);
      hi = Op::scalar(hi, yhi, zhi);
    }
    output[i] = uint32_t(lo) | (uint32_t(hi) << 16);
  }
}

template <typename Op> int run(const char* id, int argc, char** argv, float b_center, float b_range,
                               float c_center = 0, double tolerance = 0) {
  auto data = bench::input(Pairs * 2, 17), other = bench::input(Pairs * 2, 38);
  std::vector<uint32_t> input(Pairs), b(Pairs), c(Pairs);
  std::vector<float> expected(Pairs * 2);
  for (int i = 0; i < Pairs; ++i) {
    uint16_t a0 = encode(data[2*i] * 0.5f), a1 = encode(data[2*i+1] * 0.5f);
    uint16_t b0 = encode(b_center + b_range * other[2*i]), b1 = encode(b_center + b_range * other[2*i+1]);
    uint16_t c0 = encode(c_center + other[2*i] / 256), c1 = encode(c_center + other[2*i+1] / 256);
    input[i] = pack(a0, a1); b[i] = pack(b0, b1); c[i] = pack(c0, c1);
    float lo = decode(a0), hi = decode(a1);
    for (int step = 0; step < steps_for<Op>; ++step) {
      lo = rounded(Op::reference(lo, decode(b0), decode(c0)));
      hi = rounded(Op::reference(hi, decode(b1), decode(c1)));
    }
    expected[2*i] = lo; expected[2*i+1] = hi;
  }
  bench::DeviceBuffer<uint32_t> a(input), db(b), dc(c), output(Pairs);
  auto verify = [&](const char* variant) {
    auto actual = output.download();
    std::vector<float> unpacked(Pairs * 2);
    for (int i = 0; i < Pairs; ++i) {
      unpacked[2*i] = decode(uint16_t(actual[i]));
      unpacked[2*i+1] = decode(uint16_t(actual[i] >> 16));
    }
    bench::verify(unpacked, expected, variant, tolerance, tolerance);
  };
  int call0 = 0, call1 = 0;
  auto options = bench::options(argc, argv);
  bench::compare(id, options,
      [&] { if (call0++ == 0 && options.profile.empty()) output.poison(); scalar_thread<Op><<<Pairs * 2 / Threads, Threads>>>(reinterpret_cast<const uint16_t*>(a.data()), reinterpret_cast<const uint16_t*>(db.data()), reinterpret_cast<const uint16_t*>(dc.data()), reinterpret_cast<uint16_t*>(output.data())); },
      [&] { if (call1++ == 0 && options.profile.empty()) output.poison(); arithmetic<Op, true><<<Pairs / Threads, Threads>>>(a.data(), db.data(), dc.data(), output.data()); }, verify);
  return 0;
}
}
