#include "benchmark.cuh"
constexpr int N = 1 << 18, Threads = 128, Steps = 32;

template <bool Fast>
__global__ void sigmoid(const float* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float bias = input[i], x = bias;
#pragma unroll 4
  for (int j = 0; j < Steps; ++j) {
    float exponent = -x - bias;
    float e = Fast ? __expf(exponent) : expf(exponent);
    x = 1.0f / (1.0f + e);
  }
  output[i] = x;
}

int main(int argc, char** argv) {
  auto host = bench::input(N), expected = host;
  for (float& x : expected) {
    float bias = x;
    for (int j = 0; j < Steps; ++j) x = 1 / (1 + std::exp(-x - bias));
  }
  bench::DeviceBuffer<float> input(host), output(N);
  bench::compare("special-function", bench::options(argc, argv),
      [&] { sigmoid<false><<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { sigmoid<true><<<N / Threads, Threads>>>(input.data(), output.data()); }, output, expected, 2e-6, 2e-6);
}
