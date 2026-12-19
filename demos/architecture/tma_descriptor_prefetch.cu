#include "tma_copy.cuh"
constexpr int Blocks = 78, Rounds = 128, Tile = 16, Threads = 32, Area = Tile * Tile;
constexpr int Maps = Blocks * Rounds;

__device__ void fetch_tile(const CUtensorMap* map, float* stage, unsigned long long* barrier) {
  auto dst = tma_demo::shared_address(stage), bar = tma_demo::shared_address(barrier);
  asm volatile("mbarrier.init.shared.b64 [%0],1;" :: "r"(bar) : "memory");
  tma_demo::proxy_fence();
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(bar), "n"(Area * sizeof(float)) : "memory");
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,0}],[%2];"
               :: "r"(dst), "l"(map), "r"(bar) : "memory");
  unsigned done;
  do {
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                 : "=r"(done) : "r"(bar) : "memory");
  } while (!done);
}

template <bool Prefetch>
__global__ void read_maps(const CUtensorMap* maps, float* output) {
  __shared__ __align__(128) float stage[Area];
  __shared__ __align__(8) unsigned long long barrier;
  int base = blockIdx.x * Rounds;
  for (int i = 0; i < Rounds; ++i) {
    int index = base + i;
    if (threadIdx.x == 0) {
      // Prefetch the next tensor map while the current tile is fetched and
      // consumed. The tile DMA and descriptor contents are identical.
      if constexpr (Prefetch) {
        if (i + 1 < Rounds)
          asm volatile("prefetch.tensormap [%0];" :: "l"(maps + index + 1) : "memory");
      }
      fetch_tile(maps + index, stage, &barrier);
    }
    __syncwarp();
    float sum = 0;
#pragma unroll
    for (int j = threadIdx.x; j < Area; j += Threads) sum += stage[j];
    output[index * Threads + threadIdx.x] = sum;
    __syncwarp();
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(Maps * Area, 5);
  std::vector<float> expected(Maps * Threads);
  for (int m = 0; m < Maps; ++m) for (int t = 0; t < Threads; ++t)
    for (int j = t; j < Area; j += Threads) expected[m * Threads + t] += host[m * Area + j];
  bench::DeviceBuffer<float> data(host), out(expected.size());
  std::vector<CUtensorMap> descriptors(Maps);
  uint64_t dims[] = {Tile, Tile}, stride[] = {Tile * sizeof(float)};
  uint32_t box[] = {Tile, Tile}, step[] = {1, 1};
  for (int m = 0; m < Maps; ++m)
    tma_demo::driver_check(cuTensorMapEncodeTiled(&descriptors[m], CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
        data.data() + m * Area, dims, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  bench::DeviceBuffer<CUtensorMap> maps(descriptors);
  bench::compare("tma-descriptor-prefetch", bench::options(argc, argv),
      [&] { read_maps<false><<<Blocks, Threads>>>(maps.data(), out.data()); },
      [&] { read_maps<true><<<Blocks, Threads>>>(maps.data(), out.data()); },
      out, expected);
}
