#include "benchmark.cuh"
constexpr int Blocks = 32, Threads = 128, Count = Blocks * Threads, Rounds = 4096;

__device__ __forceinline__ float recurrence(float x) {
#pragma unroll 1
  for (int i = 0; i < Rounds; ++i) x = fmaf(x, 0.99991f, 0.000071f);
  return x;
}

template <bool Pdl>
__global__ void primary(const float* a, float* intermediate) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
  intermediate[i] = recurrence(a[i]);
}

template <bool Pdl>
__global__ void secondary(const float* b, const float* intermediate, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float independent = recurrence(b[i]);
  // All accesses to data published by the primary are after this dependency.
  if constexpr (Pdl) cudaGridDependencySynchronize();
  output[i] = independent + intermediate[i];
}

void launch_pdl(const float* a, const float* b, float* temp, float* out) {
  primary<true><<<Blocks, Threads>>>(a, temp);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(Blocks);
  config.blockDim = dim3(Threads);
  config.attrs = &attr;
  config.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&config, secondary<true>, b, temp, out));
}

int main(int argc, char** argv) {
  auto a = bench::input(Count, 8), b = bench::input(Count, 19);
  std::vector<float> expected(Count);
  for (int i = 0; i < Count; ++i) {
    float x = a[i], y = b[i];
    for (int t = 0; t < Rounds; ++t) {
      x = std::fma(x, 0.99991f, 0.000071f);
      y = std::fma(y, 0.99991f, 0.000071f);
    }
    expected[i] = x + y;
  }
  bench::DeviceBuffer<float> da(a), db(b), temp(Count), out(Count);
  bench::compare("programmatic-dependent-launch", bench::options(argc, argv),
      [&] {
        primary<false><<<Blocks, Threads>>>(da.data(), temp.data());
        secondary<false><<<Blocks, Threads>>>(db.data(), temp.data(), out.data());
      },
      [&] { launch_pdl(da.data(), db.data(), temp.data(), out.data()); },
      out, expected, 1e-6, 1e-6);
}
