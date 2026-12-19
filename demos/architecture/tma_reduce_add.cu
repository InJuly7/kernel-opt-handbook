#include "tma_copy.cuh"

constexpr int Side = 1024, Tile = 64, Threads = 128, Splits = 16;
constexpr int Tiles = Side / Tile;

CUtensorMap encode(float* output) {
  alignas(64) CUtensorMap map{};
  uint64_t dims[] = {Side, Side}, stride[] = {Side * sizeof(float)};
  uint32_t box[] = {Tile, Tile}, step[] = {1, 1};
  tma_demo::driver_check(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, output,
      dims, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

template <bool Bulk>
__global__ void reduce_tiles(const __grid_constant__ CUtensorMap map, const float* partial, float* output) {
  __shared__ __align__(128) float stage[Tile * Tile];
  int x = blockIdx.x * Tile, y = blockIdx.y * Tile, split = blockIdx.z;
  int tile = blockIdx.y * Tiles + blockIdx.x;
  float seed = partial[split * Tiles * Tiles + tile];
  for (int i = threadIdx.x; i < Tile * Tile; i += Threads)
    stage[i] = seed + float(i % 7);
  __syncthreads();
  if constexpr (Bulk) {
    // TMA consumes shared memory in the async proxy.
    tma_demo::proxy_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned shared = tma_demo::shared_address(stage);
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0,{%1,%2}],[%3];"
                   :: "l"(&map), "r"(x), "r"(y), "r"(shared) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    for (int i = threadIdx.x; i < Tile * Tile; i += Threads)
      atomicAdd(output + (y + i / Tile) * Side + x + i % Tile, stage[i]);
  }
}

int main(int argc, char** argv) {
  std::vector<float> seed(Splits * Tiles * Tiles), expected(Side * Side);
  for (int s = 0; s < Splits; ++s)
    for (int t = 0; t < Tiles * Tiles; ++t) seed[s * Tiles * Tiles + t] = float((s * 3 + t) % 13);
  for (int y = 0; y < Side; ++y) for (int x = 0; x < Side; ++x) {
    int tile = y / Tile * Tiles + x / Tile, i = (y % Tile) * Tile + x % Tile;
    for (int s = 0; s < Splits; ++s) expected[y * Side + x] += seed[s * Tiles * Tiles + tile] + float(i % 7);
  }
  bench::DeviceBuffer<float> partial(seed), out(expected.size());
  CUtensorMap map = encode(out.data());
  dim3 grid(Tiles, Tiles, Splits);
  bench::compare("tma-reduce-add", bench::options(argc, argv),
      [&] { out.clear(); reduce_tiles<false><<<grid, Threads>>>(map, partial.data(), out.data()); },
      [&] { out.clear(); reduce_tiles<true><<<grid, Threads>>>(map, partial.data(), out.data()); },
      [&](const char* variant) { bench::verify(out.download(), expected, variant); });
}
