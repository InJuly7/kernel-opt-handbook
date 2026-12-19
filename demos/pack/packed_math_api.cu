#include "benchmark.cuh"
#include <cuda_fp16.h>
constexpr int N = 1 << 21, Threads = 256;

__global__ void baseline(const __half* input, __half* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = hsqrt(input[i]);
}
__global__ void optimized(const __half2* input, __half2* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = h2sqrt(input[i]);
}

int main(int argc, char** argv) {
  auto random = bench::input(N);
  std::vector<__half> host(N);
  std::vector<float> expected(N);
  for (int i = 0; i < N; ++i) {
    host[i] = __half(1 + random[i]);
    expected[i] = float(__half(std::sqrt(float(host[i]))));
  }
  bench::DeviceBuffer<__half> input(host), output(N);
  bench::compare("packed-math-api", bench::options(argc, argv),
      [&] { baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / 2 / Threads, Threads>>>(reinterpret_cast<__half2*>(input.data()), reinterpret_cast<__half2*>(output.data())); },
      [&](const char* variant) {
        auto actual = output.download();
        std::vector<float> values(actual.size());
        for (size_t i = 0; i < actual.size(); ++i) values[i] = float(actual[i]);
        bench::verify(values, expected, variant, 0.001, 0.001);
      });
}
