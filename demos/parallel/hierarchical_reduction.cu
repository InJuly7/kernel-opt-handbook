#include "benchmark.cuh"

constexpr int Threads = 256, N = 1 << 22;

__global__ void baseline(const int* input, int* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(output, input[i]);
}

__global__ void optimized(const int* input, int* output) {
  __shared__ int partial[Threads / 32];
  int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  int sum = input[i];
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
  if (lane == 0) partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = lane < Threads / 32 ? partial[lane] : 0;
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (lane == 0) atomicAdd(output, sum);
  }
}

int main(int argc, char** argv) {
  std::vector<int> host(N), expected(1, 0);
  for (int i = 0; i < N; ++i) { host[i] = i % 7; expected[0] += host[i]; }
  bench::DeviceBuffer<int> input(host), output(1);
  bench::compare("hierarchical-reduction", bench::options(argc, argv),
      [&] { output.clear(); baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { output.clear(); optimized<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&](const char* variant) { bench::verify(output.download(), expected, variant); });
}
