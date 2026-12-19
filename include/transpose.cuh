#pragma once
#include "benchmark.cuh"

namespace transpose_demo {
constexpr int Tile = 32, Rows = 8, N = 4096;

__global__ void direct_baseline(const float* input, float* output) {
  int x = blockIdx.x * Tile + threadIdx.x;
  int y = blockIdx.y * Tile + threadIdx.y;
#pragma unroll
  for (int j = 0; j < Tile; j += Rows)
    output[x * N + y + j] = input[(y + j) * N + x];
}

template <int Padding, bool Swizzle>
__global__ void staged(const float* input, float* output) {
  __shared__ float tile[Tile][Tile + Padding];
  int x = threadIdx.x, y = threadIdx.y;
  int input_x = blockIdx.x * Tile + x;
  int input_y = blockIdx.y * Tile + y;
#pragma unroll
  for (int j = 0; j < Tile; j += Rows) {
    int row = y + j;
    tile[row][Swizzle ? x ^ row : x] = input[(input_y + j) * N + input_x];
  }
  __syncthreads();
  int output_x = blockIdx.y * Tile + x;
  int output_y = blockIdx.x * Tile + y;
#pragma unroll
  for (int j = 0; j < Tile; j += Rows) {
    int col = y + j;
    output[(output_y + j) * N + output_x] = tile[x][Swizzle ? col ^ x : col];
  }
}

template <int Mode> int run(const char* id, int argc, char** argv) {
  auto host = bench::input(size_t(N) * N);
  std::vector<float> expected(host.size());
  for (int y = 0; y < N; ++y)
    for (int x = 0; x < N; ++x) expected[x * N + y] = host[y * N + x];
  bench::DeviceBuffer<float> input(host), output(host.size());
  dim3 grid(N / Tile, N / Tile), block(Tile, Rows);
  auto baseline = [&] {
    if constexpr (Mode == 0) direct_baseline<<<grid, block>>>(input.data(), output.data());
    else staged<0, false><<<grid, block>>>(input.data(), output.data());
  };
  auto optimized = [&] {
    if constexpr (Mode == 2) staged<0, true><<<grid, block>>>(input.data(), output.data());
    else staged<1, false><<<grid, block>>>(input.data(), output.data());
  };
  bench::compare(id, bench::options(argc, argv), baseline, optimized, output, expected);
  return 0;
}
}
