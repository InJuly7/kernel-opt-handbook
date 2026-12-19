#include "benchmark.cuh"
constexpr int Experts = 256, Width = 256, Alignment = 128, Threads = 256;

__global__ void pad(const float* x, const float* y, const int* offsets, float* px, float* py) {
  int e = blockIdx.x, start = offsets[e], count = offsets[e + 1] - start;
  if (!count) return;
  for (int row = 0; row < Alignment; ++row) {
    int dst = (e * Alignment + row) * Width + threadIdx.x;
    bool valid = row < count;
    px[dst] = valid ? x[(start + row) * Width + threadIdx.x] : 0;
    py[dst] = valid ? y[(start + row) * Width + threadIdx.x] : 0;
  }
}

template <bool Compact>
__global__ void grouped_dot(const float* x, const float* y, const int* offsets, float* output) {
  int e = blockIdx.x, c = threadIdx.x, count = offsets[e + 1] - offsets[e];
  int begin = Compact ? offsets[e] : e * Alignment;
  int rows = Compact ? count : (count ? Alignment : 0);
  float sum = 0;
  for (int r = 0; r < rows; ++r) sum = fmaf(x[(begin + r) * Width + c], y[(begin + r) * Width + c], sum);
  output[e * Width + c] = sum;
}

int main(int argc, char** argv) {
  std::vector<int> offsets(Experts + 1);
  for (int e = 0; e < Experts; ++e) offsets[e + 1] = offsets[e] + ((e * 17) % 37);
  auto x = bench::input(offsets.back() * Width, 41), y = bench::input(x.size(), 47);
  std::vector<float> expected(Experts * Width);
  for (int e = 0; e < Experts; ++e) for (int r = offsets[e]; r < offsets[e + 1]; ++r)
    for (int c = 0; c < Width; ++c) expected[e * Width + c] += x[r * Width + c] * y[r * Width + c];
  bench::DeviceBuffer<float> dx(x), dy(y), px(Experts * Alignment * Width),
      py(Experts * Alignment * Width), out(expected.size());
  bench::DeviceBuffer<int> meta(offsets);
  bench::compare("compact-grouped-layout", bench::options(argc, argv),
      [&] {
        pad<<<Experts, Threads>>>(dx.data(), dy.data(), meta.data(), px.data(), py.data());
        grouped_dot<false><<<Experts, Threads>>>(px.data(), py.data(), meta.data(), out.data());
      },
      [&] { grouped_dot<true><<<Experts, Threads>>>(dx.data(), dy.data(), meta.data(), out.data()); },
      out, expected);
}
