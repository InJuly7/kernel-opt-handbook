#include "benchmark.cuh"
constexpr int Ranks = 2, Clusters = 128, Blocks = Ranks * Clusters, Threads = 128, Phases = 64;

template <bool Relaxed>
__global__ void __cluster_dims__(Ranks, 1, 1) phases(const unsigned* input, unsigned* output) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned value = input[tid];
  for (int p = 0; p < Phases; ++p) {
    value = value * 1664525u + 1013904223u;
    output[(p * Blocks + blockIdx.x) * Threads + threadIdx.x] = value;
    // Rendezvous only: no CTA reads another rank's memory between phases.
    // Global stores are observed after kernel completion in both variants.
    if constexpr (Relaxed)
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    else
      asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
}

int main(int argc, char** argv) {
  std::vector<unsigned> host(Blocks * Threads), expected(Phases * Blocks * Threads);
  for (size_t t = 0; t < host.size(); ++t) {
    host[t] = unsigned(t) * 13u + 1u;
    unsigned value = host[t];
    for (int p = 0; p < Phases; ++p) {
      value = value * 1664525u + 1013904223u;
      expected[p * Blocks * Threads + t] = value;
    }
  }
  bench::DeviceBuffer<unsigned> input(host), out(expected.size());
  bench::compare("relaxed-cluster-barrier", bench::options(argc, argv),
      [&] { phases<false><<<Blocks, Threads>>>(input.data(), out.data()); },
      [&] { phases<true><<<Blocks, Threads>>>(input.data(), out.data()); },
      out, expected);
}
