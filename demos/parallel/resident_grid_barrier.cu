#include "benchmark.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int Threads = 128, Phases = 16;

__device__ void stencil(const float* src, float* dst, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int neighbor = i + Threads;
  if (neighbor >= count) neighbor -= count;
  dst[i] = (src[i] + src[neighbor]) * 0.5f;
}

__global__ void phase(const float* src, float* dst, int count) {
  stencil(src, dst, count);
}

__global__ void persistent(const float* input, float* a, float* b, int count) {
  auto grid = cg::this_grid();
  const float* current = input;
  for (int p = 0; p < Phases; ++p) {
    float* next = (p & 1) ? b : a;
    stencil(current, next, count);
    grid.sync();
    current = next;
  }
}

int main(int argc, char** argv) {
  int blocks;
  CUDA_CHECK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, 0));
  int count = blocks * Threads;
  auto host = bench::input(count, 49), expected = host;
  std::vector<float> temp(count);
  for (int p = 0; p < Phases; ++p) {
    for (int i = 0; i < count; ++i) temp[i] = (expected[i] + expected[(i + Threads) % count]) * 0.5f;
    expected.swap(temp);
  }
  bench::DeviceBuffer<float> data(host), a(count), b(count);
  int resident = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, persistent, Threads, 0));
  if (resident < 1) throw std::runtime_error("cooperative grid does not fit");
  auto in_ptr = data.data(), a_ptr = a.data(), b_ptr = b.data();
  void* args[] = {&in_ptr, &a_ptr, &b_ptr, &count};
  bench::compare("resident-grid-barrier", bench::options(argc, argv),
      [&] {
        const float* current = data.data();
        for (int p = 0; p < Phases; ++p) {
          float* next = (p & 1) ? b.data() : a.data();
          phase<<<blocks, Threads>>>(current, next, count);
          current = next;
        }
      },
      [&] { CUDA_CHECK(cudaLaunchCooperativeKernel((void*)persistent, blocks, Threads, args, 0, nullptr)); },
      b, expected);
}
