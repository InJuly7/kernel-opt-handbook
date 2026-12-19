#include "benchmark.cuh"
constexpr int Blocks = 78, Tasks = 64, Width = 4096, Threads = 128, Lag = 3, Ring = Lag + 1;

__device__ void produce(const float* input, float* workspace) {
  for (int i = threadIdx.x; i < Width; i += Threads)
    workspace[i] = fmaf(input[i], 0.75f, 0.125f);
  __syncthreads();
}

__device__ void consume(const float* workspace, float* output) {
  float sum = 0;
  // Different lanes consume the producer's output, so the intermediate
  // materialization and synchronization are semantically necessary.
  for (int i = threadIdx.x; i < Width; i += Threads)
    sum += workspace[(i + 1) % Width];
  output[threadIdx.x] = sum;
  __syncthreads();
}

template <bool Bounded>
__global__ void staged(const float* input, float* workspace, float* output) {
  int base = blockIdx.x * Tasks;
  if constexpr (Bounded) {
    float* pool = workspace + blockIdx.x * Ring * Width;
    // Stage 2 trails stage 1 by a fixed number of tasks. A slot is recycled
    // only after its consumer has finished.
    for (int step = 0; step < Tasks + Lag; ++step) {
      if (step < Tasks) produce(input + (base + step) * Width, pool + (step % Ring) * Width);
      if (step >= Lag) {
        int task = step - Lag;
        consume(pool + (task % Ring) * Width, output + (base + task) * Threads);
      }
    }
  } else {
    for (int t = 0; t < Tasks; ++t) produce(input + (base + t) * Width, workspace + (base + t) * Width);
    for (int t = 0; t < Tasks; ++t) consume(workspace + (base + t) * Width, output + (base + t) * Threads);
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(size_t(Blocks) * Tasks * Width, 22);
  std::vector<float> expected(Blocks * Tasks * Threads);
  for (int task = 0; task < Blocks * Tasks; ++task) for (int t = 0; t < Threads; ++t)
    for (int i = t; i < Width; i += Threads)
      expected[task * Threads + t] += std::fma(host[task * Width + (i + 1) % Width], 0.75f, 0.125f);
  bench::DeviceBuffer<float> data(host), full(host.size()), ring(Blocks * Ring * Width), out(expected.size());
  bench::compare("global-activation-ring", bench::options(argc, argv),
      [&] { staged<false><<<Blocks, Threads>>>(data.data(), full.data(), out.data()); },
      [&] { staged<true><<<Blocks, Threads>>>(data.data(), ring.data(), out.data()); },
      out, expected);
}
