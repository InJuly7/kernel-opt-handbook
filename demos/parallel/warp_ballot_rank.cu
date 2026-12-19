#include "benchmark.cuh"
#include <cub/block/block_radix_sort.cuh>
constexpr int Rows = 64, Width = 128, Top = 32, Warps = 32, Threads = Warps * 32;

__global__ void rank_sort(const unsigned* keys, unsigned* out) {
  using Sort = cub::BlockRadixSort<unsigned, Width, 1>;
  __shared__ typename Sort::TempStorage storage;
  unsigned value[1] = {keys[blockIdx.x * Width + threadIdx.x]};
  Sort(storage).SortDescending(value);
  if (threadIdx.x < Top) out[blockIdx.x * Top + threadIdx.x] = value[0];
}

__global__ void rank_ballot(const unsigned* keys, unsigned* out) {
  __shared__ unsigned values[Width];
  int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  if (threadIdx.x < Width) values[threadIdx.x] = keys[blockIdx.x * Width + threadIdx.x];
  __syncthreads();
  unsigned own[Width / 32];
#pragma unroll
  for (int i = 0; i < Width / 32; ++i) own[i] = values[lane + 32 * i];
#pragma unroll
  for (int j = 0; j < Width / Warps; ++j) {
    unsigned x = values[warp + j * Warps];
    int rank = 0;
#pragma unroll
    for (int i = 0; i < Width / 32; ++i) rank += __popc(__ballot_sync(0xffffffffu, own[i] > x));
    if (lane == 0 && rank < Top) out[blockIdx.x * Top + rank] = x;
  }
}

int main(int argc, char** argv) {
  std::vector<unsigned> keys(Rows * Width), expected(Rows * Top);
  unsigned seed = 418;
  for (int r = 0; r < Rows; ++r) {
    std::vector<unsigned> row(Width);
    for (int i = 0; i < Width; ++i) {
      seed = seed * 1664525u + 1013904223u;
      row[i] = (seed & ~127u) | i;
      keys[r * Width + i] = row[i];
    }
    std::partial_sort(row.begin(), row.begin() + Top, row.end(), std::greater<unsigned>());
    std::copy_n(row.begin(), Top, expected.begin() + r * Top);
  }
  bench::DeviceBuffer<unsigned> data(keys), out(expected.size());
  bench::compare("warp-ballot-rank", bench::options(argc, argv),
      [&] { rank_sort<<<Rows, Width>>>(data.data(), out.data()); },
      [&] { rank_ballot<<<Rows, Threads>>>(data.data(), out.data()); },
      out, expected);
}
