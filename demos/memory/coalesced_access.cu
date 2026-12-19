#include "copy.cuh"

constexpr int Threads = 128, Items = 8;
constexpr int N = 1 << 24;

// Embedding-style row copy. Both variants move eight scalar elements per thread.
__global__ void baseline(const float* input, float* output) {
  int base = blockIdx.x * Threads * Items + threadIdx.x * Items;
#pragma unroll
  for (int i = 0; i < Items; ++i)
    copy_demo::scalar_store(output + base + i, copy_demo::scalar_load(input + base + i));
}

__global__ void optimized(const float* input, float* output) {
  int base = blockIdx.x * Threads * Items + threadIdx.x;
#pragma unroll
  for (int i = 0; i < Items; ++i)
    copy_demo::scalar_store(output + base + i * Threads, copy_demo::scalar_load(input + base + i * Threads));
}

int main(int argc, char** argv) {
  auto expected = bench::input(N);
  bench::DeviceBuffer<float> input(expected), output(N);
  bench::compare("coalesced-access", bench::options(argc, argv),
      [&] { baseline<<<N / (Threads * Items), Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / (Threads * Items), Threads>>>(input.data(), output.data()); }, output, expected);
}
