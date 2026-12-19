#include "benchmark.cuh"
#include <cstdint>
#include <type_traits>
#ifndef PACK_OP
#define PACK_OP 0
#endif
#ifndef PACK_UNSIGNED
#define PACK_UNSIGNED 0
#endif
#if PACK_UNSIGNED
#define INT_SUFFIX "u16x2"
using Scalar = uint16_t;
#else
#define INT_SUFFIX "s16x2"
using Scalar = int16_t;
#endif
#if PACK_OP == 0
#define OP "add"
#elif PACK_OP == 1
#define OP "min"
#else
#define OP "max"
#endif
constexpr int N = 1 << 22, Threads = 256;

__host__ __device__ Scalar operation(Scalar a, Scalar b) {
  if constexpr (PACK_OP == 0) return Scalar(a + b);
  if constexpr (PACK_OP == 1) return a < b ? a : b;
  return a > b ? a : b;
}
__global__ void baseline(const Scalar* a, const Scalar* b, Scalar* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = operation(a[i], b[i]);
}
__global__ void optimized(const uint32_t* a, const uint32_t* b, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t value;
  asm volatile(OP "." INT_SUFFIX " %0,%1,%2;" : "=r"(value) : "r"(a[i]), "r"(b[i]));
  output[i] = value;
}

int main(int argc, char** argv) {
  std::vector<Scalar> a(N), b(N), expected(N);
  for (int i = 0; i < N; ++i) {
    a[i] = Scalar(i % 4096 - (PACK_UNSIGNED ? 0 : 2048));
    b[i] = Scalar(i * 3 % 2048 - (PACK_UNSIGNED ? 0 : 1024));
    expected[i] = operation(a[i], b[i]);
  }
  bench::DeviceBuffer<Scalar> da(a), db(b), output(N);
  std::string id = PACK_OP == 0 && !PACK_UNSIGNED ? "packed-int16-native" : std::string("packed-int16-") + OP + (PACK_UNSIGNED ? "-u16" : "-s16");
  bench::compare(id.c_str(), bench::options(argc, argv),
      [&] { baseline<<<N / Threads, Threads>>>(da.data(), db.data(), output.data()); },
      [&] { optimized<<<N / 2 / Threads, Threads>>>(reinterpret_cast<uint32_t*>(da.data()), reinterpret_cast<uint32_t*>(db.data()), reinterpret_cast<uint32_t*>(output.data())); }, output, expected);
}
