#include "copy.cuh"

constexpr int Threads = 256, N = 1 << 20;

// A scalar-vs-128-bit copy, with fixed thread mapping and byte count.
__global__ void baseline(const float* input, float* output) {
  int base = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    copy_demo::scalar_store(output + base + i, copy_demo::scalar_load(input + base + i));
}

__global__ void optimized(const float4* input, float4* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = input[i];
}

int main(int argc, char** argv) {
  auto expected = bench::input(N);
  bench::DeviceBuffer<float> input(expected), output(N);
  bench::compare("vectorized-load-store", bench::options(argc, argv),
      [&] { baseline<<<N / 4 / Threads, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / 4 / Threads, Threads>>>(reinterpret_cast<const float4*>(input.data()), reinterpret_cast<float4*>(output.data())); },
      output, expected);
}
