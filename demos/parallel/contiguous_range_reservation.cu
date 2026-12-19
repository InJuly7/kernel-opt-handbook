#include "benchmark.cuh"
constexpr int N = 1 << 20, Experts = 16, Threads = 256;

__global__ void reserve_per_token(const int* experts, int* counts, int* slots) {
  int token = blockIdx.x * Threads + threadIdx.x;
  slots[token] = atomicAdd(counts + experts[token], 1);
}

__global__ void reserve_per_block(const int* experts, int* counts, int* slots) {
  __shared__ int local_counts[Experts], bases[Experts];
  if (threadIdx.x < Experts) local_counts[threadIdx.x] = 0;
  __syncthreads();
  int token = blockIdx.x * Threads + threadIdx.x, expert = experts[token];
  int local_slot = atomicAdd(local_counts + expert, 1);
  __syncthreads();
  if (threadIdx.x < Experts) {
    int n = local_counts[threadIdx.x];
    if (n) bases[threadIdx.x] = atomicAdd(counts + threadIdx.x, n);
  }
  __syncthreads();
  slots[token] = bases[expert] + local_slot;
}

int main(int argc, char** argv) {
  std::vector<int> h(N), counts(Experts, 0);
  unsigned seed = 44;
  for (int& v : h) {
    seed = seed * 1664525u + 1013904223u;
    v = (seed >> 24) < 192 ? 0 : (seed >> 20) & (Experts - 1);
    ++counts[v];
  }
  bench::DeviceBuffer<int> input(h), counters(Experts), slots(N);
  auto verify = [&](const char* variant) {
    bench::verify(counters.download(), counts, variant);
    auto result = slots.download();
    std::vector<int> base(Experts + 1), seen(N, 0);
    for (int e = 0; e < Experts; ++e) base[e + 1] = base[e] + counts[e];
    for (int i = 0; i < N; ++i) {
      int e = h[i], slot = result[i];
      if (slot < 0 || slot >= counts[e] || seen[base[e] + slot]++)
        throw std::runtime_error("invalid or duplicate expert slot");
    }
  };
  bench::compare("contiguous-range-reservation", bench::options(argc, argv),
      [&] { counters.clear(); reserve_per_token<<<N / Threads, Threads>>>(input.data(), counters.data(), slots.data()); },
      [&] { counters.clear(); reserve_per_block<<<N / Threads, Threads>>>(input.data(), counters.data(), slots.data()); },
      verify);
}
