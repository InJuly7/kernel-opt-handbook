#include "benchmark.cuh"
#include <cuda_fp16.h>
constexpr int Bins = 1 << 17, Updates = 8, Threads = 128;

__global__ void baseline(__half* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(output + (i % (2 * Bins)), __float2half(1));
}
__global__ void optimized(__half2* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(output + (i % Bins), __float2half2_rn(1));
}

int main(int argc, char** argv) {
  bench::DeviceBuffer<__half> output(2 * Bins);
  std::vector<float> expected(2 * Bins, Updates);
  bench::compare("packed-atomic", bench::options(argc, argv),
      [&] { output.clear(); baseline<<<2 * Bins * Updates / Threads, Threads>>>(output.data()); },
      [&] { output.clear(); optimized<<<Bins * Updates / Threads, Threads>>>(reinterpret_cast<__half2*>(output.data())); },
      [&](const char* variant) {
        auto actual = output.download();
        std::vector<float> values(actual.size());
        for (size_t i = 0; i < actual.size(); ++i) values[i] = float(actual[i]);
        bench::verify(values, expected, variant);
      });
}
