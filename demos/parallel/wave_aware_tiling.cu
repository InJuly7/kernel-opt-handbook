#include "benchmark.cuh"
constexpr int Threads = 128, Iterations = 4096, SharedBytes = 128 * 1024;

template <int RowsPerBlock>
__global__ void tiles(const float* input, float* out, int rows) {
  // Hold the same shared-memory reservation in both variants, limiting
  // residency to one CTA/SM as in resource-heavy tensor-core tiles.
  extern __shared__ volatile float reserved[];
  reserved[threadIdx.x] = 0;
  __syncthreads();
#pragma unroll 1
  for (int tile = 0; tile < RowsPerBlock; ++tile) {
    int row = blockIdx.x * RowsPerBlock + tile;
    if (row >= rows) break;
    int i = row * Threads + threadIdx.x;
    float x = input[i];
#pragma unroll 1
    for (int j = 0; j < Iterations; ++j) x = fmaf(x, 0.99991f, 0.000071f);
    out[i] = x + reserved[threadIdx.x];
  }
}

int main(int argc, char** argv) {
  int sms;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int rows = 2 * (sms + 1);
  auto input = bench::input(rows * Threads, 42), expected = input;
  for (float& x : expected)
    for (int j = 0; j < Iterations; ++j) x = std::fma(x, 0.99991f, 0.000071f);
  bench::DeviceBuffer<float> data(input), out(input.size());
  CUDA_CHECK(cudaFuncSetAttribute(tiles<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
  CUDA_CHECK(cudaFuncSetAttribute(tiles<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
  int resident2, resident3;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident2, tiles<2>, Threads, SharedBytes));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident3, tiles<3>, Threads, SharedBytes));
  if (resident2 != 1 || resident3 != 1) throw std::runtime_error("demo expects one CTA/SM");
  std::printf("SM count %d, rows %d, baseline blocks %d, optimized blocks %d\n", sms, rows,
              bench::blocks(rows, 2), bench::blocks(rows, 3));
  bench::compare("wave-aware-tiling", bench::options(argc, argv),
      [&] { tiles<2><<<bench::blocks(rows, 2), Threads, SharedBytes>>>(data.data(), out.data(), rows); },
      [&] { tiles<3><<<bench::blocks(rows, 3), Threads, SharedBytes>>>(data.data(), out.data(), rows); },
      out, expected, 1e-6, 1e-6);
}
