#include "benchmark.cuh"

constexpr int Threads = 256, Bins = 32, N = 1 << 22;

__global__ void baseline(const int* input, int* histogram) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(histogram + input[i], 1);
}

__global__ void optimized(const int* input, int* histogram) {
  __shared__ int bins[Bins];
  if (threadIdx.x < Bins) bins[threadIdx.x] = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(bins + input[i], 1);
  __syncthreads();
  if (threadIdx.x < Bins) atomicAdd(histogram + threadIdx.x, bins[threadIdx.x]);
}

int main(int argc, char** argv) {
  std::vector<int> host(N), expected(Bins, 0);
  unsigned seed = 123;
  for (auto& v : host) {
    seed = seed * 1664525u + 1013904223u;
    v = (seed >> 24) < 224 ? 0 : ((seed >> 16) & (Bins - 1));
    ++expected[v];
  }
  bench::DeviceBuffer<int> input(host), output(Bins);
  bench::compare("atomic-contention", bench::options(argc, argv),
      [&] { output.clear(); baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { output.clear(); optimized<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&](const char* variant) { bench::verify(output.download(), expected, variant); });
}
