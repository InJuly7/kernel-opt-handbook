#include "benchmark.cuh"
constexpr int N = 1 << 18, Threads = 128, Steps = 64;

__device__ __forceinline__ float update(float x, float c) {
  return __fmaf_rn(x, 0.984375f, c);
}

template <bool Unroll>
__global__ void polynomial(const float* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float c = input[i] / 64, x = input[i];
  if constexpr (Unroll) {
#pragma unroll 16
    for (int j = 0; j < Steps; ++j) x = update(x, c + j * 0.000244140625f);
  } else {
#pragma unroll 1
    for (int j = 0; j < Steps; ++j) x = update(x, c + j * 0.000244140625f);
  }
  output[i] = x;
}

int main(int argc, char** argv) {
  auto host = bench::input(N), expected = host;
  for (float& x : expected) {
    float c = x / 64;
    for (int j = 0; j < Steps; ++j) x = std::fma(x, 0.984375f, c + j * 0.000244140625f);
  }
  bench::DeviceBuffer<float> input(host), output(N);
  bench::compare("loop-unroll", bench::options(argc, argv),
      [&] { polynomial<false><<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { polynomial<true><<<N / Threads, Threads>>>(input.data(), output.data()); }, output, expected);
}
