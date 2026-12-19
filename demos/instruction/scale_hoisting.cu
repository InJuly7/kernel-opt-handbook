#include "benchmark.cuh"
constexpr int Rows = 64, Threads = 128, Groups = 4, Packs = 4096;

template <bool Hoist>
__global__ void scaled_dot(const int* a, const int* b, const float* scales, float* output) {
  int row = blockIdx.x;
  __shared__ float partial[Threads];
  float total = 0;
  for (int group = 0; group < Groups; ++group) {
    float scale = scales[row * Groups + group];
    float sum = 0;
    int integer_acc = 0;
    // Both paths use signed dp4a. Hoisting the per-group scale permits an
    // integer accumulator across many packed products before conversion.
    for (int j = threadIdx.x; j < Packs; j += Threads) {
      int i = group * Packs + j;
      int x = a[row * Groups * Packs + i], w = b[i];
      if constexpr (Hoist) integer_acc = __dp4a(x, w, integer_acc);
      else sum = fmaf(float(__dp4a(x, w, 0)), scale, sum);
    }
    total += Hoist ? float(integer_acc) * scale : sum;
  }
  partial[threadIdx.x] = total;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) partial[threadIdx.x] += partial[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) output[row] = partial[0];
}

int main(int argc, char** argv) {
  std::vector<int> a(Rows * Groups * Packs), b(Groups * Packs);
  unsigned seed = 58;
  auto fill = [&](std::vector<int>& data) {
    for (int& item : data) {
      unsigned packed = 0;
      for (int j = 0; j < 4; ++j) {
        seed = seed * 1664525u + 1013904223u;
        int value = int((seed >> 24) & 31) - 16;
        packed |= (unsigned(value) & 255u) << (8 * j);
      }
      item = static_cast<int>(packed);
    }
  };
  fill(a); fill(b);
  std::vector<float> scales(Rows * Groups), expected(Rows);
  for (int row = 0; row < Rows; ++row) {
    double sum = 0;
    for (int group = 0; group < Groups; ++group) {
      float scale = scales[row * Groups + group] = std::ldexp(1.0f, (row + group) % 5 - 2);
      for (int j = 0; j < Packs; ++j) {
        int i = group * Packs + j;
        unsigned x = a[row * Groups * Packs + i], y = b[i];
        for (int k = 0; k < 4; ++k) {
          int xv = int((x >> (8 * k)) & 255), yv = int((y >> (8 * k)) & 255);
          if (xv >= 128) xv -= 256;
          if (yv >= 128) yv -= 256;
          sum += double(xv * yv) * scale;
        }
      }
    }
    expected[row] = sum;
  }
  bench::DeviceBuffer<int> da(a), db(b);
  bench::DeviceBuffer<float> ds(scales), out(Rows);
  bench::compare("scale-hoisting", bench::options(argc, argv),
      [&] { scaled_dot<false><<<Rows, Threads>>>(da.data(), db.data(), ds.data(), out.data()); },
      [&] { scaled_dot<true><<<Rows, Threads>>>(da.data(), db.data(), ds.data(), out.data()); },
      out, expected);
}
