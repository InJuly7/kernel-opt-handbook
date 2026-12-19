#include "benchmark.cuh"

constexpr int Rows = 1 << 18, Cols = 8, Threads = 128;

// Short row reduction. One full warp vs one eight-lane subgroup per row.
template <int Group>
__global__ void rows_sum(const float* input, float* output) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int row = tid / Group, lane = tid % Group;
  float sum = lane < Cols ? input[row * Cols + lane] : 0;
#pragma unroll
  for (int delta = Group / 2; delta > 0; delta >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, delta, Group);
  if (lane == 0) output[row] = sum;
}

int main(int argc, char** argv) {
  auto host = bench::input(Rows * Cols);
  std::vector<float> expected(Rows, 0);
  for (int row = 0; row < Rows; ++row)
    for (int j = 0; j < Cols; ++j) expected[row] += host[row * Cols + j];
  bench::DeviceBuffer<float> input(host), output(Rows);
  bench::compare("subwarp-mapping", bench::options(argc, argv),
      [&] { rows_sum<32><<<Rows * 32 / Threads, Threads>>>(input.data(), output.data()); },
      [&] { rows_sum<8><<<Rows * 8 / Threads, Threads>>>(input.data(), output.data()); }, output, expected);
}
