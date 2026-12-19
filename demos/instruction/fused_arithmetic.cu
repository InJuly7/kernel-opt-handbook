#include "benchmark.cuh"
constexpr int N = 1 << 18, Threads = 128, Steps = 128;

template <bool Fused>
__global__ void affine(const float* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = input[i], b = x * 0.015625f;
#pragma unroll 8
  for (int j = 0; j < Steps; ++j) {
    if constexpr (Fused) x = __fmaf_rn(x, 0.984375f, b);
    else x = __fadd_rn(__fmul_rn(x, 0.984375f), b);
  }
  output[i] = x;
}

int main(int argc, char** argv) {
  auto host = bench::input(N), expected = host;
  for (float& x : expected) {
    float b = x * 0.015625f;
    for (int j = 0; j < Steps; ++j) x = std::fma(x, 0.984375f, b);
  }
  bench::DeviceBuffer<float> input(host), output(N);
  bench::compare("fused-arithmetic", bench::options(argc, argv),
      [&] { affine<false><<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { affine<true><<<N / Threads, Threads>>>(input.data(), output.data()); }, output, expected, 1e-6, 1e-6);
}
