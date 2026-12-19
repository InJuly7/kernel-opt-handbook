#include "benchmark.cuh"
#include <math_constants.h>

constexpr int Rows = 1 << 18, Cols = 64, Threads = 128;

// Compare per-thread stable online logsumexp with three passes over the same row.
// Input is laid out [column][row] so a warp is coalesced in either variant.
template <bool Online>
__global__ void logsumexp(const float* input, float* output) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  float maximum = -CUDART_INF_F, sum = 0;
  if constexpr (Online) {
#pragma unroll 1
    for (int k = 0; k < Cols; ++k) {
      float x = input[k * Rows + row];
      if (x > maximum) {
        sum = sum * __expf(maximum - x) + 1;
        maximum = x;
      } else sum += __expf(x - maximum);
    }
  } else {
#pragma unroll 1
    for (int k = 0; k < Cols; ++k) maximum = fmaxf(maximum, input[k * Rows + row]);
#pragma unroll 1
    for (int k = 0; k < Cols; ++k) sum += __expf(input[k * Rows + row] - maximum);
  }
  output[row] = maximum + logf(sum);
}

int main(int argc, char** argv) {
  auto host = bench::input(Rows * Cols);
  std::vector<float> expected(Rows);
  for (int r = 0; r < Rows; ++r) {
    double sum = 0;
    for (int k = 0; k < Cols; ++k) sum += std::exp(double(host[k * Rows + r]));
    expected[r] = std::log(sum);
  }
  bench::DeviceBuffer<float> input(host), output(Rows);
  bench::compare("online-reduction", bench::options(argc, argv),
      [&] { logsumexp<false><<<Rows / Threads, Threads>>>(input.data(), output.data()); },
      [&] { logsumexp<true><<<Rows / Threads, Threads>>>(input.data(), output.data()); }, output, expected, 1e-5, 1e-5);
}
