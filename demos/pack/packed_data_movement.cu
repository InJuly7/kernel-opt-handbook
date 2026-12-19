#include "benchmark.cuh"
#include <cstdint>
constexpr int N = 1 << 21, Threads = 256;

// Convert packed RGBA byte order to BGRA. Scalar baseline uses individual
// byte loads/stores instead of a packed load, permutation and store.
__global__ void baseline(const uint8_t* input, uint8_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int channel = i & 3;
  int source = (i & ~3) | (channel == 0 ? 2 : channel == 2 ? 0 : channel);
  output[i] = input[source];
}
__global__ void optimized(const uint32_t* input, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = __byte_perm(input[i], 0, 0x3012);
}

int main(int argc, char** argv) {
  std::vector<uint8_t> host(N), expected(N);
  for (int i = 0; i < N; ++i) host[i] = uint8_t(i * 19 + 13);
  for (int i = 0; i < N; i += 4) {
    expected[i] = host[i+2]; expected[i+1] = host[i+1]; expected[i+2] = host[i]; expected[i+3] = host[i+3];
  }
  bench::DeviceBuffer<uint8_t> input(host), output(N);
  bench::compare("packed-data-movement", bench::options(argc, argv),
      [&] { baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / 4 / Threads, Threads>>>(reinterpret_cast<uint32_t*>(input.data()), reinterpret_cast<uint32_t*>(output.data())); }, output, expected);
}
