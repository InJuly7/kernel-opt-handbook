#include "packed_math.cuh"
constexpr int N = 1 << 22, Threads = 256;

__global__ void baseline(const uint16_t* a, const uint16_t* b, uint16_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint16_t x = a[i], y = b[i];
  uint32_t result;
  asm volatile("set.lt.u32." PACK_SUFFIX " %0,%1,%2;" : "=r"(result) : "h"(x), "h"(y));
  output[i] = uint16_t(result);
}
__global__ void optimized(const uint32_t* a, const uint32_t* b, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t result;
  asm volatile("set.lt.u32." PACK_PAIR_SUFFIX " %0,%1,%2;" : "=r"(result) : "r"(a[i]), "r"(b[i]));
  output[i] = result;
}

int main(int argc, char** argv) {
  auto a = bench::input(N), b = bench::input(N, 88);
  std::vector<uint16_t> aa(N), bb(N), expected(N);
  for (int i = 0; i < N; ++i) {
    aa[i] = packed_math::encode(a[i]); bb[i] = packed_math::encode(b[i]);
    expected[i] = a[i] < b[i] ? 0xffffu : 0;
  }
  bench::DeviceBuffer<uint16_t> da(aa), db(bb), output(N);
  const char* id = PACK_BF16 ? "packed-comparison-bf16" : "packed-comparison";
  bench::compare(id, bench::options(argc, argv),
      [&] { baseline<<<N / Threads, Threads>>>(da.data(), db.data(), output.data()); },
      [&] { optimized<<<N / 2 / Threads, Threads>>>(reinterpret_cast<uint32_t*>(da.data()), reinterpret_cast<uint32_t*>(db.data()), reinterpret_cast<uint32_t*>(output.data())); }, output, expected);
}
