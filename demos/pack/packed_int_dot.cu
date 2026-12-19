#include "benchmark.cuh"
#include <cstdint>
constexpr int N = 1 << 17, Terms = 64, Threads = 128;

// Each output is a 64-element signed INT8 dot product. The same input is
// stored as 16 packed registers in either variant. Only the multiply-accumulate changes.
template <bool Packed>
__global__ void dot(const int* a, const int* b, int* output) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int sum = 0;
#pragma unroll 4
  for (int j = 0; j < Terms / 4; ++j) {
    int x = a[j * N + row], y = b[j * N + row];
    if constexpr (Packed) sum = __dp4a(x, y, sum);
    else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int sx = static_cast<int8_t>(uint32_t(x) >> (8 * k));
        int sy = static_cast<int8_t>(uint32_t(y) >> (8 * k));
        sum += sx * sy;
      }
    }
  }
  output[row] = sum;
}

int main(int argc, char** argv) {
  std::vector<int> a(N * Terms / 4), b(a.size()), expected(N, 0);
  unsigned seed = 3;
  for (int j = 0; j < Terms / 4; ++j) for (int i = 0; i < N; ++i) {
    uint32_t ap = 0, bp = 0;
    for (int k = 0; k < 4; ++k) {
      seed = seed * 1664525u + 1013904223u; int8_t x = static_cast<int8_t>(seed >> 24);
      seed = seed * 1664525u + 1013904223u; int8_t y = static_cast<int8_t>(seed >> 24);
      expected[i] += int(x) * int(y);
      ap |= uint32_t(uint8_t(x)) << (8 * k); bp |= uint32_t(uint8_t(y)) << (8 * k);
    }
    a[j*N+i] = int(ap); b[j*N+i] = int(bp);
  }
  bench::DeviceBuffer<int> da(a), db(b), output(N);
  bench::compare("packed-int-dot", bench::options(argc, argv),
      [&] { dot<false><<<N / Threads, Threads>>>(da.data(), db.data(), output.data()); },
      [&] { dot<true><<<N / Threads, Threads>>>(da.data(), db.data(), output.data()); }, output, expected);
}
