#include "benchmark.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int Rows = 16, Ranks = 4, Chunk = 2048, Threads = 128;

__device__ float local_sum(const float* input, float* scratch) {
  float sum = 0;
  int base = blockIdx.x * Chunk;
  for (int i = threadIdx.x; i < Chunk; i += Threads) sum += input[base + i];
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (int step = Threads / 2; step; step /= 2) {
    if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
    __syncthreads();
  }
  return scratch[0];
}

__global__ void global_partials(const float* input, float* partial) {
  __shared__ float scratch[Threads];
  float sum = local_sum(input, scratch);
  if (!threadIdx.x) partial[blockIdx.x] = sum;
}

__global__ void global_combine(const float* partial, float* output) {
  int row = threadIdx.x;
  if (row < Rows) {
    float total = 0;
    for (int rank = 0; rank < Ranks; ++rank) total += partial[row * Ranks + rank];
    output[row] = total;
  }
}

__global__ void __cluster_dims__(Ranks, 1, 1) cluster_combine(const float* input, float* output) {
  __shared__ float scratch[Threads];
  auto cluster = cg::this_cluster();
  local_sum(input, scratch);
  cluster.sync();
  if (cluster.block_rank() == 0 && threadIdx.x == 0) {
    float total = 0;
    for (int rank = 0; rank < Ranks; ++rank)
      total += *cluster.map_shared_rank(scratch, rank);
    output[blockIdx.x / Ranks] = total;
  }
  // All remote readers must finish before any rank's shared memory expires.
  cluster.sync();
}

int main(int argc, char** argv) {
  auto host = bench::input(Rows * Ranks * Chunk, 97);
  std::vector<float> expected(Rows);
  for (int r = 0; r < Rows; ++r)
    for (int i = 0; i < Ranks * Chunk; ++i) expected[r] += host[r * Ranks * Chunk + i];
  bench::DeviceBuffer<float> data(host), partial(Rows * Ranks), out(Rows);
  bench::compare("cluster-distributed-reduction", bench::options(argc, argv),
      [&] {
        global_partials<<<Rows * Ranks, Threads>>>(data.data(), partial.data());
        global_combine<<<1, 32>>>(partial.data(), out.data());
      },
      [&] { cluster_combine<<<Rows * Ranks, Threads>>>(data.data(), out.data()); },
      out, expected);
}
