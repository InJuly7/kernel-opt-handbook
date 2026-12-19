#include "benchmark.cuh"
constexpr int Tiles = 16384, Tile = 1024, Threads = 128;

template <bool Skip>
__global__ void masked_dot(const float* q, const float* k, const int* active, float* output) {
  int tile = blockIdx.x;
  if constexpr (Skip) {
    if (!active[tile]) {
      if (threadIdx.x == 0) output[tile] = 0;
      return;
    }
  }
  __shared__ float partial[Threads];
  float sum = 0;
  for (int i = threadIdx.x; i < Tile; i += Threads)
    sum = fmaf(q[i], k[tile * Tile + i], sum);
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) partial[threadIdx.x] += partial[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) output[tile] = active[tile] ? partial[0] : 0.0f;
}

int main(int argc, char** argv) {
  auto q = bench::input(Tile, 2), k = bench::input(size_t(Tiles) * Tile, 17);
  std::vector<int> mask(Tiles);
  std::vector<float> expected(Tiles);
  for (int i = 0; i < Tiles; ++i) {
    mask[i] = ((i * 17 + i / 31) % 8 == 0);
    if (mask[i])
      for (int j = 0; j < Tile; ++j) expected[i] += q[j] * k[i * Tile + j];
  }
  bench::DeviceBuffer<float> dq(q), dk(k), out(Tiles);
  bench::DeviceBuffer<int> dm(mask);
  bench::compare("sparse-tile-elision", bench::options(argc, argv),
      [&] { masked_dot<false><<<Tiles, Threads>>>(dq.data(), dk.data(), dm.data(), out.data()); },
      [&] { masked_dot<true><<<Tiles, Threads>>>(dq.data(), dk.data(), dm.data(), out.data()); },
      out, expected, 1e-5, 1e-6);
}
