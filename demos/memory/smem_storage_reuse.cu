#include "benchmark.cuh"

constexpr int Threads = 256, Tile = 16384, Blocks = 512;

// Two sequential shared epochs. The second epoch starts after all uses of the first.
template <bool Reuse>
__global__ void epochs(const float* input, float* output) {
  extern __shared__ float storage[];
  float* a = storage;
  float* b = storage + (Reuse ? 0 : Tile);
  int t = threadIdx.x, base = blockIdx.x * Tile;
  for (int i = t; i < Tile; i += Threads) a[i] = input[base + i];
  __syncthreads();
  float sum = 0;
  for (int i = t; i < Tile; i += Threads) sum += a[(i + 1) % Tile];
  __syncthreads();
  for (int i = t; i < Tile; i += Threads) b[i] = input[base + i] * 2;
  __syncthreads();
  for (int i = t; i < Tile; i += Threads) sum += b[(i + 3) % Tile];
  output[blockIdx.x * Threads + t] = sum;
}

int main(int argc, char** argv) {
  auto host = bench::input(Blocks * Tile);
  std::vector<float> expected(Blocks * Threads);
  for (int b = 0; b < Blocks; ++b) for (int t = 0; t < Threads; ++t) {
    float sum = 0;
    for (int i = t; i < Tile; i += Threads) sum += host[b * Tile + (i + 1) % Tile];
    for (int i = t; i < Tile; i += Threads) sum += 2 * host[b * Tile + (i + 3) % Tile];
    expected[b * Threads + t] = sum;
  }
  bench::DeviceBuffer<float> input(host), output(expected.size());
  CUDA_CHECK(cudaFuncSetAttribute(epochs<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * Tile * sizeof(float)));
  CUDA_CHECK(cudaFuncSetAttribute(epochs<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Tile * sizeof(float)));
  bench::compare("smem-storage-reuse", bench::options(argc, argv),
      [&] { epochs<false><<<Blocks, Threads, 2 * Tile * sizeof(float)>>>(input.data(), output.data()); },
      [&] { epochs<true><<<Blocks, Threads, Tile * sizeof(float)>>>(input.data(), output.data()); }, output, expected);
}
