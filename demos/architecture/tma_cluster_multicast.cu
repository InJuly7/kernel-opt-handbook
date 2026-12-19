#include "tma_copy.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int Tile = 64, Width = 4096, Height = 4096, Threads = 128;
constexpr int Ranks = 4, Clusters = 64, Batch = 4;
constexpr int Rounds = Width * Height / (Tile * Tile * Clusters * Batch);

template <bool Multicast>
__global__ void __cluster_dims__(Ranks, 1, 1)
load_tiles(const __grid_constant__ CUtensorMap map, float* output) {
  extern __shared__ __align__(128) float storage[];
  auto stage = reinterpret_cast<float (*)[Tile * Tile]>(storage);
  __shared__ __align__(8) unsigned long long barrier;
  auto cluster = cg::this_cluster();
  int rank = cluster.block_rank(), cluster_id = blockIdx.x / Ranks;
  unsigned bar = tma_demo::shared_address(&barrier);
  for (int step = 0; step < Rounds; ++step) {
    int first_tile = (cluster_id * Rounds + step) * Batch;
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared.b64 [%0],1;" :: "r"(bar) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                   :: "r"(bar), "n"(Batch * Tile * Tile * sizeof(float)) : "memory");
    }
    // All destination barriers must be initialized and expect the bytes before
    // the elected rank sends a cluster multicast.
    cluster.sync();
    if (threadIdx.x == 0) {
      for (int b = 0; b < Batch; ++b) {
        int tile = first_tile + b;
        int x = tile % (Width / Tile) * Tile, y = tile / (Width / Tile) * Tile;
        unsigned dst = tma_demo::shared_address(stage[b]);
        if constexpr (Multicast) {
          if (rank == 0) {
            uint16_t mask = (1u << Ranks) - 1u;
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0],[%1,{%2,%3}],[%4],%5;"
                         :: "r"(dst), "l"(&map), "r"(x), "r"(y), "r"(bar), "h"(mask) : "memory");
          }
        } else {
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                       :: "r"(dst), "l"(&map), "r"(x), "r"(y), "r"(bar) : "memory");
        }
      }
      unsigned done;
      do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                     : "=r"(done) : "r"(bar) : "memory");
      } while (!done);
    }
    __syncthreads();
    for (int b = 0; b < Batch; ++b) {
      float sum = 0;
      auto values = reinterpret_cast<const float4*>(stage[b]);
      for (int i = threadIdx.x; i < Tile * Tile / 4; i += Threads) {
        float4 v = values[i];
        sum += v.x + v.y + v.z + v.w;
      }
      output[((first_tile + b) * Ranks + rank) * Threads + threadIdx.x] = sum * (rank + 1);
    }
    // Every rank must finish consuming the current stage before any new
    // multicast can target its shared memory.
    cluster.sync();
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(size_t(Width) * Height, 34);
  constexpr int Tiles = Width * Height / (Tile * Tile);
  std::vector<float> expected(size_t(Tiles) * Ranks * Threads);
  for (int tile = 0; tile < Tiles; ++tile) {
    int x = tile % (Width / Tile) * Tile, y = tile / (Width / Tile) * Tile;
    for (int t = 0; t < Threads; ++t) {
      float sum = 0;
      for (int i = t * 4; i < Tile * Tile; i += Threads * 4)
        for (int j = 0; j < 4; ++j) sum += host[(y + (i + j) / Tile) * Width + x + (i + j) % Tile];
      for (int r = 0; r < Ranks; ++r)
        expected[(tile * Ranks + r) * Threads + t] = sum * (r + 1);
    }
  }
  bench::DeviceBuffer<float> data(host), out(expected.size());
  CUtensorMap map = tma_demo::make_map(data.data());
  constexpr int SharedBytes = Batch * Tile * Tile * sizeof(float);
  CUDA_CHECK(cudaFuncSetAttribute(load_tiles<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
  CUDA_CHECK(cudaFuncSetAttribute(load_tiles<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
  bench::compare("tma-cluster-multicast", bench::options(argc, argv),
      [&] { load_tiles<false><<<Clusters * Ranks, Threads, SharedBytes>>>(map, out.data()); },
      [&] { load_tiles<true><<<Clusters * Ranks, Threads, SharedBytes>>>(map, out.data()); },
      out, expected);
}
