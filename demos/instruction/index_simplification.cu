#include "benchmark.cuh"
constexpr int Rows = 8192, Cols = 256, N = Rows * Cols;

// Bias/scale broadcasting. Grid already represents rows; a flattened baseline
// recomputes row and column using runtime-width integer division and remainder.
template <bool Direct>
__global__ void broadcast(const float* input, const float* row_bias, const float* col_scale, float* output, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int row = Direct ? blockIdx.x : i / width;
  int col = Direct ? threadIdx.x : i % width;
  output[i] = fmaf(row_bias[row], col_scale[col], input[i]);
}

int main(int argc, char** argv) {
  auto host = bench::input(N), bias = bench::input(Rows, 2), scale = bench::input(Cols, 3), expected = host;
  for (int i = 0; i < N; ++i) expected[i] = std::fma(bias[i / Cols], scale[i % Cols], host[i]);
  bench::DeviceBuffer<float> input(host), b(bias), s(scale), output(N);
  bench::compare("index-simplification", bench::options(argc, argv),
      [&] { broadcast<false><<<Rows, Cols>>>(input.data(), b.data(), s.data(), output.data(), Cols); },
      [&] { broadcast<true><<<Rows, Cols>>>(input.data(), b.data(), s.data(), output.data(), Cols); }, output, expected);
}
