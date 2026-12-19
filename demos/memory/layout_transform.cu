#include "benchmark.cuh"

constexpr int Rows = 4096, Cols = 1024, Threads = 128;

// GEMV: fixed row-per-thread output mapping, A is physically transposed once.
template <bool ColumnMajor>
__global__ void gemv(const float* a, const float* x, float* y) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0;
#pragma unroll 4
  for (int k = 0; k < Cols; ++k)
    sum = fmaf(a[ColumnMajor ? k * Rows + row : row * Cols + k], x[k], sum);
  y[row] = sum;
}

int main(int argc, char** argv) {
  auto a = bench::input(Rows * Cols), x = bench::input(Cols, 3);
  std::vector<float> transposed(a.size()), expected(Rows, 0);
  for (int i = 0; i < Rows; ++i)
    for (int k = 0; k < Cols; ++k) {
      transposed[k * Rows + i] = a[i * Cols + k];
      expected[i] = std::fma(a[i * Cols + k], x[k], expected[i]);
    }
  bench::DeviceBuffer<float> a_row(a), a_col(transposed), dx(x), output(Rows);
  bench::compare("layout-transform", bench::options(argc, argv),
      [&] { gemv<false><<<Rows / Threads, Threads>>>(a_row.data(), dx.data(), output.data()); },
      [&] { gemv<true><<<Rows / Threads, Threads>>>(a_col.data(), dx.data(), output.data()); }, output, expected, 1e-5, 1e-5);
}
