#include "tma_copy.cuh"

constexpr int Groups = 128, Side = tma_demo::Tile, Area = Side * Side;

CUtensorMap encode(float* data, unsigned rows) {
  alignas(64) CUtensorMap map{};
  uint64_t dims[] = {Side, rows}, stride[] = {Side * sizeof(float)};
  uint32_t box[] = {Side, Side}, step[] = {1, 1};
  tma_demo::driver_check(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
      data, dims, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

__global__ void patch_maps(const __grid_constant__ CUtensorMap prototype, float* data,
                           const int* rows, const int* order, CUtensorMap* maps) {
  __shared__ __align__(128) CUtensorMap local;
  int group = blockIdx.x;
  if (threadIdx.x == 0) {
    local = prototype;
    unsigned shared = tma_demo::shared_address(&local);
    unsigned long long address = reinterpret_cast<unsigned long long>(data + order[group] * Area);
    unsigned dimension = rows[group];
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;"
                 :: "r"(shared), "l"(address) : "memory");
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 1, %1;"
                 :: "r"(shared), "r"(dimension) : "memory");
  }
  __syncwarp();
  // Full warp copies the descriptor and publishes it to the TMA proxy.
  unsigned shared = tma_demo::shared_address(&local);
  asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;"
               :: "l"(maps + group), "r"(shared) : "memory");
}

__global__ void consume_maps(const CUtensorMap* maps, float* output) {
  __shared__ __align__(128) float tile[Area];
  __shared__ __align__(8) unsigned long long barrier;
  const CUtensorMap* map = maps + blockIdx.x;
  if (threadIdx.x == 0) {
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(map) : "memory");
    tma_demo::read_tma(map, tile, &barrier, 0, 0);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < Area; i += blockDim.x)
    output[blockIdx.x * Area + i] = tile[i];
}

int main(int argc, char** argv) {
  auto input = bench::input(Groups * Area, 14);
  std::vector<int> rows(Groups), order(Groups);
  for (int i = 0; i < Groups; ++i) {
    rows[i] = 1 + (i * 37) % Side;
    order[i] = (i * 19) % Groups;
  }
  auto reference = [&](const std::vector<int>& lengths, const std::vector<int>& permutation) {
    std::vector<float> result(Groups * Area, 0);
    for (int i = 0; i < Groups; ++i)
      for (int j = 0; j < lengths[i] * Side; ++j) result[i * Area + j] = input[permutation[i] * Area + j];
    return result;
  };
  auto expected = reference(rows, order);
  bench::DeviceBuffer<float> data(input), out(expected.size());
  bench::DeviceBuffer<int> drows(rows), dorder(order);
  bench::DeviceBuffer<CUtensorMap> maps(Groups);
  CUtensorMap prototype = encode(data.data(), Side);
  // Metadata is GPU-resident. The conventional host-managed path must read
  // it back, encode each descriptor, then upload the descriptor array.
  alignas(64) CUtensorMap host_maps[Groups];
  auto opt = bench::options(argc, argv);
  auto launch_device = [&] {
    patch_maps<<<Groups, 32>>>(prototype, data.data(), drows.data(), dorder.data(), maps.data());
    consume_maps<<<Groups, 128>>>(maps.data(), out.data());
  };
  if (opt.profile.empty()) {
    // Reuse the same descriptor addresses across different pointer/shape
    // values, exercising the tensor-map proxy acquire/release contract.
    auto upload = [&](const std::vector<int>& lengths, const std::vector<int>& permutation) {
      CUDA_CHECK(cudaMemcpy(drows.data(), lengths.data(), Groups * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dorder.data(), permutation.data(), Groups * sizeof(int), cudaMemcpyHostToDevice));
    };
    launch_device();
    CUDA_CHECK(cudaDeviceSynchronize());
    bench::verify(out.download(), expected, "initial descriptors");
    auto other_rows = rows, other_order = order;
    for (int i = 0; i < Groups; ++i) {
      other_rows[i] = Side + 1 - rows[i];
      other_order[i] = (order[i] + 5) % Groups;
    }
    upload(other_rows, other_order);
    launch_device();
    CUDA_CHECK(cudaDeviceSynchronize());
    bench::verify(out.download(), reference(other_rows, other_order), "rewritten descriptors");
    upload(rows, order);
  }
  bench::compare("device-tma-descriptor", opt,
      [&] {
        auto actual_rows = drows.download(), actual_order = dorder.download();
        for (int i = 0; i < Groups; ++i)
          host_maps[i] = encode(data.data() + actual_order[i] * Area, actual_rows[i]);
        CUDA_CHECK(cudaMemcpyAsync(maps.data(), host_maps, sizeof(host_maps), cudaMemcpyHostToDevice));
        consume_maps<<<Groups, 128>>>(maps.data(), out.data());
      },
      launch_device, out, expected);
}
