#include "benchmark.cuh"
constexpr int Threads = 32, Steps = 256;

// Four product terms per iteration, all binary-exact for this workload.
// Inline scalar FMA guarantees four dynamically issued operations in either variant.
__device__ __forceinline__ float fmadd(float a, float b, float c) {
  float result;
  asm volatile("fma.rn.f32 %0,%1,%2,%3;" : "=f"(result) : "f"(a), "f"(b), "f"(c));
  return result;
}

template <bool Independent>
__global__ void dot(const float4* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float4 v = input[i];
  float a = 0, b = 0, c = 0, d = 0;
#pragma unroll 4
  for (int j = 0; j < Steps; ++j) {
    a = fmadd(v.x, v.x, a);
    if constexpr (Independent) {
      b = fmadd(v.y, v.y, b); c = fmadd(v.z, v.z, c); d = fmadd(v.w, v.w, d);
    } else {
      a = fmadd(v.y, v.y, a); a = fmadd(v.z, v.z, a); a = fmadd(v.w, v.w, a);
    }
  }
  output[i] = a + b + c + d;
}

int main(int argc, char** argv) {
  int sms = 0; CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int N = sms * Threads;
  auto host = bench::input(N * 4);
  std::vector<float> expected(N);
  for (int i = 0; i < N; ++i) {
    float sum = 0;
    for (int j = 0; j < 4; ++j) sum += host[4*i+j] * host[4*i+j];
    expected[i] = sum * Steps;
  }
  bench::DeviceBuffer<float> input(host), output(N);
  bench::compare("instruction-level-parallelism", bench::options(argc, argv),
      [&] { dot<false><<<N / Threads, Threads>>>(reinterpret_cast<const float4*>(input.data()), output.data()); },
      [&] { dot<true><<<N / Threads, Threads>>>(reinterpret_cast<const float4*>(input.data()), output.data()); }, output, expected);
}
