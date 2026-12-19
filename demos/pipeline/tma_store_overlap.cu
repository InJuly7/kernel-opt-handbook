#include "tma_copy.cuh"
constexpr int Blocks = 78, Rounds = 24, Tile = 64, Threads = 128, Items = Tile * Tile / Threads;

__device__ void issue_store(const CUtensorMap* map, float* stage, int tile) {
  unsigned src = tma_demo::shared_address(stage);
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];"
               :: "l"(map), "r"(0), "r"(tile * Tile), "r"(src) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ void wait_store() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

template <bool Deferred>
__global__ void write_tiles(const __grid_constant__ CUtensorMap map, const float* seeds) {
  __shared__ __align__(128) float stage[Tile * Tile];
  for (int round = 0; round < Rounds; ++round) {
    int tile = blockIdx.x * Rounds + round;
    float seed = seeds[tile * Threads + threadIdx.x];
    float values[Items];
    // The next epilogue's independent, register-resident result preparation
    // can execute while the preceding asynchronous TMA write is in flight.
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      float v = seed + i * 0.0625f;
#pragma unroll
      for (int j = 0; j < 8; ++j) v = fmaf(v, 0.875f, 0.03125f);
      values[i] = v;
    }
    if constexpr (Deferred) {
      if (round && threadIdx.x == 0) wait_store();
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < Items; ++i) stage[threadIdx.x + i * Threads] = values[i];
    tma_demo::proxy_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
      issue_store(&map, stage, tile);
      if constexpr (!Deferred) wait_store();
    }
    // In the deferred case this barrier joins the store issuer, without
    // waiting on completion until the next stage is ready to overwrite it.
    __syncthreads();
  }
  if constexpr (Deferred) {
    if (threadIdx.x == 0) wait_store();
  }
}

int main(int argc, char** argv) {
  constexpr int Tiles = Blocks * Rounds;
  auto seeds = bench::input(Tiles * Threads, 55);
  std::vector<float> expected(Tiles * Tile * Tile);
  for (int tile = 0; tile < Tiles; ++tile) for (int t = 0; t < Threads; ++t)
    for (int i = 0; i < Items; ++i) {
      float v = seeds[tile * Threads + t] + i * 0.0625f;
      for (int j = 0; j < 8; ++j) v = std::fma(v, 0.875f, 0.03125f);
      expected[tile * Tile * Tile + t + i * Threads] = v;
    }
  bench::DeviceBuffer<float> data(seeds), out(expected.size());
  alignas(64) CUtensorMap map{};
  uint64_t dims[] = {Tile, Tiles * Tile}, stride[] = {Tile * sizeof(float)};
  uint32_t box[] = {Tile, Tile}, steps[] = {1, 1};
  tma_demo::driver_check(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out.data(),
      dims, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  bench::compare("tma-store-overlap", bench::options(argc, argv),
      [&] { write_tiles<false><<<Blocks, Threads>>>(map, data.data()); },
      [&] { write_tiles<true><<<Blocks, Threads>>>(map, data.data()); },
      out, expected, 1e-6, 1e-6);
}
