#include "copy.cuh"

constexpr int Threads = 256, N = (1 << 20) + 3;

__global__ void baseline(const float* input, float* output, int n) {
  int base = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (base + j < n) copy_demo::scalar_store(output + base + j, copy_demo::scalar_load(input + base + j));
}

__global__ void optimized(const float* input, float* output, int n) {
  int base = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (base + 3 < n) {
    reinterpret_cast<float4*>(output)[base / 4] = reinterpret_cast<const float4*>(input)[base / 4];
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (base + j < n) output[base + j] = input[base + j];
  }
}

int main(int argc, char** argv) {
  auto expected = bench::input(N);
  bench::DeviceBuffer<float> input(expected), output(N);
  int grid = bench::blocks(N, Threads * 4);
  bench::compare("vector-tail-predication", bench::options(argc, argv),
      [&] { baseline<<<grid, Threads>>>(input.data(), output.data(), N); },
      [&] { optimized<<<grid, Threads>>>(input.data(), output.data(), N); }, output, expected);
}
