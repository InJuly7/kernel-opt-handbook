#include "benchmark.cuh"
constexpr int Warps = 312, TilesPerWarp = 8, Threads = 32, Heads = 32, Queries = 4, Groups = 8;
constexpr int Slots = Heads, TileElements = Threads * Slots, Count = Warps * TilesPerWarp;

template <bool Local>
__global__ void head_reduce(const float* scores, float* out) {
  int lane = threadIdx.x, group = lane / Queries, sublane = lane % Queries;
  for (int tile = 0; tile < TilesPerWarp; ++tile) {
    int work = blockIdx.x * TilesPerWarp + tile;
    const float* src = scores + work * TileElements;
    float sums[4] = {};
    // Both layouts provide 32 scores per lane and four independent chains.
    // In the first layout each chain owns 1/4 of a query's head dimension.
    // In the local layout the four chains are all part of one query.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int q = 0; q < Queries; ++q)
        sums[q] += src[(q * 8 + j) * Threads + lane];
    }
    float result = 0;
    if constexpr (Local) {
      result = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    } else {
#pragma unroll
      for (int q = 0; q < Queries; ++q) {
        float sum = sums[q];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 4);
        if (sublane == q) result = sum;
      }
    }
    out[work * Threads + group * Queries + sublane] = result;
  }
}

int main(int argc, char** argv) {
  // These are two producer fragment layouts, as obtained if the Q operand
  // is arranged differently before MMA. Both carry exactly the same scores
  // and have the same coalesced load pattern. No global transpose is timed.
  auto logical = bench::input(size_t(Count) * Groups * Queries * Heads, 57);
  std::vector<float> split(logical.size()), local(logical.size()), expected(Count * Threads);
  for (int w = 0; w < Count; ++w) for (int g = 0; g < Groups; ++g)
    for (int q = 0; q < Queries; ++q) for (int h = 0; h < Heads; ++h) {
      float score = logical[((w * Groups + g) * Queries + q) * Heads + h];
      expected[w * Threads + g * Queries + q] += score;
      int lane_split = g * Queries + h % Queries, slot_split = q * 8 + h / Queries;
      int lane_local = g * Queries + q, slot_local = h;
      split[w * TileElements + slot_split * Threads + lane_split] = score;
      local[w * TileElements + slot_local * Threads + lane_local] = score;
    }
  bench::DeviceBuffer<float> ds(split), dl(local), out(expected.size());
  bench::compare("reduction-locality-layout", bench::options(argc, argv),
      [&] { head_reduce<false><<<Warps, Threads>>>(ds.data(), out.data()); },
      [&] { head_reduce<true><<<Warps, Threads>>>(dl.data(), out.data()); },
      out, expected);
}
