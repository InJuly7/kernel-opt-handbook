#include "benchmark.cuh"

constexpr int Threads = 128, Rows = 1 << 14, Steps = 32;

// Repeated row-statistic updates model iterative normalization. Data is retained
// in registers so the shared-vs-shuffle communication costs are visible.
__global__ void baseline(const float* input, float* output) {
  __shared__ volatile float scratch[Threads];
  int index = blockIdx.x * Threads + threadIdx.x, lane = threadIdx.x & 31;
  float bias = input[index], value = bias, sum = 0;
#pragma unroll 1
  for (int step = 0; step < Steps; ++step) {
    scratch[threadIdx.x] = value;
    __syncwarp();
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      if (lane < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
      __syncwarp();
    }
    sum = scratch[threadIdx.x - lane];
    __syncwarp();
    value = bias + sum / 64;
  }
  if (lane == 0) output[index / 32] = sum;
}

__global__ void optimized(const float* input, float* output) {
  int index = blockIdx.x * Threads + threadIdx.x, lane = threadIdx.x & 31;
  float bias = input[index], value = bias, sum = 0;
#pragma unroll 1
  for (int step = 0; step < Steps; ++step) {
    sum = value;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) sum += __shfl_down_sync(0xffffffff, sum, stride);
    sum = __shfl_sync(0xffffffff, sum, 0);
    value = bias + sum / 64;
  }
  if (lane == 0) output[index / 32] = sum;
}

int main(int argc, char** argv) {
  auto host = bench::input(Rows * 32);
  std::vector<float> expected(Rows, 0);
  for (int row = 0; row < Rows; ++row) {
    float values[32];
    for (int j = 0; j < 32; ++j) values[j] = host[row * 32 + j];
    for (int k = 0; k < Steps; ++k) {
      for (int stride = 16; stride > 0; stride >>= 1)
        for (int j = 0; j < stride; ++j) values[j] += values[j + stride];
      expected[row] = values[0];
      for (int j = 0; j < 32; ++j) values[j] = host[row*32+j] + expected[row] / 64;
    }
  }
  bench::DeviceBuffer<float> input(host), output(Rows);
  bench::compare("warp-reduction", bench::options(argc, argv),
      [&] { baseline<<<Rows / 4, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<Rows / 4, Threads>>>(input.data(), output.data()); }, output, expected, 1e-5, 1e-5);
}
