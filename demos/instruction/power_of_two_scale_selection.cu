#include "benchmark.cuh"
#include <cstdint>
constexpr int Count = 1 << 20, Threads = 128, Items = 8;

template <bool FP8, bool Bits>
__device__ unsigned exponent(float amax) {
  constexpr int MaxExponent = FP8 ? 8 : 2;
  constexpr int Floor = FP8 ? 105 : 1;
  if constexpr (Bits) {
    // Add an integer bias that carries into the exponent exactly when the
    // mantissa exceeds the largest finite quantized magnitude's mantissa.
    constexpr unsigned MaxMantissa = FP8 ? 0x600000u : 0x400000u;
    unsigned rounded = (__float_as_uint(amax) + 0x7fffffu - MaxMantissa) >> 23;
    return max(rounded, unsigned(Floor + MaxExponent)) - MaxExponent;
  } else {
    if (amax == 0.0f) return Floor;
    int e;
    float m = frexpf(amax, &e);
    int scale = e - 1 - MaxExponent + 127 + int(m > (FP8 ? 0.875f : 0.75f));
    return max(scale, Floor);
  }
}

template <bool Bits>
__global__ void scale(const float* input, uint16_t* output) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int j = t + i * (Count / Items);
    float amax = input[j];
    output[j] = uint16_t(exponent<true, Bits>(amax) | (exponent<false, Bits>(amax) << 8));
  }
}

int main(int argc, char** argv) {
  std::vector<float> input(Count);
  std::vector<uint16_t> expected(Count);
  unsigned seed = 123;
  for (int i = 0; i < Count; ++i) {
    seed = seed * 1664525u + 1013904223u;
    int exponent = int(seed % 101) - 50;
    float mantissa = 1.0f + float((seed >> 8) & 0x7fffff) / 8388608.0f;
    if (i % 19 == 0) mantissa = 1.75f;
    if (i % 19 == 1) mantissa = std::nextafter(1.75f, 2.0f);
    if (i % 19 == 2) mantissa = 1.5f;
    if (i % 19 == 3) mantissa = std::nextafter(1.5f, 2.0f);
    input[i] = i % 27 == 0 ? 0 : std::ldexp(mantissa, exponent);
    auto ref = [&](double qmax, int floor) {
      if (!input[i]) return floor;
      double value = double(input[i]) / qmax;
      int scale = std::max(floor, int(std::ceil(std::log2(value))) + 127);
      // Check the defining inequality independently at exact power-of-two boundaries.
      while (std::ldexp(qmax, scale - 127) < input[i]) ++scale;
      while (scale > floor && std::ldexp(qmax, scale - 128) >= input[i]) --scale;
      return scale;
    };
    expected[i] = uint16_t(ref(448.0, 105) | (ref(6.0, 1) << 8));
  }
  bench::DeviceBuffer<float> data(input);
  bench::DeviceBuffer<uint16_t> out(Count);
  bench::compare("power-of-two-scale-selection", bench::options(argc, argv),
      [&] { scale<false><<<Count / Items / Threads, Threads>>>(data.data(), out.data()); },
      [&] { scale<true><<<Count / Items / Threads, Threads>>>(data.data(), out.data()); },
      out, expected);
}
