#include "benchmark.cuh"
#include <cub/block/block_radix_sort.cuh>
constexpr int Rows = 8, Width = 8192, Segment = 256, K = 16, Threads = 256;
constexpr int Segments = Width / Segment;

template <int Items, int Out>
__global__ void local_select(const unsigned* input, unsigned* output) {
  using Sort = cub::BlockRadixSort<unsigned, Threads, Items>;
  __shared__ typename Sort::TempStorage scratch;
  unsigned keys[Items];
  int row = blockIdx.x;
#pragma unroll
  for (int i = 0; i < Items; ++i) keys[i] = input[row * Threads * Items + threadIdx.x + i * Threads];
  Sort(scratch).SortDescending(keys);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int j = threadIdx.x * Items + i;
    if (j < Out) output[row * Out + j] = keys[i];
  }
}

int main(int argc, char** argv) {
  std::vector<unsigned> keys(Rows * Width), expected(Rows * K);
  unsigned rng = 193;
  for (int r = 0; r < Rows; ++r) {
    std::vector<unsigned> row(Width);
    for (int i = 0; i < Width; ++i) {
      rng = rng * 1664525u + 1013904223u;
      row[i] = (rng & 0xffffe000u) | i;
      keys[r * Width + i] = row[i];
    }
    std::partial_sort(row.begin(), row.begin() + K, row.end(), std::greater<unsigned>());
    std::copy_n(row.begin(), K, expected.begin() + r * K);
  }
  bench::DeviceBuffer<unsigned> input(keys), candidates(Rows * Segments * K), out(expected.size());
  bench::compare("hierarchical-topk-merge", bench::options(argc, argv),
      [&] { local_select<Width / Threads, K><<<Rows, Threads>>>(input.data(), out.data()); },
      [&] {
        local_select<Segment / Threads, K><<<Rows * Segments, Threads>>>(input.data(), candidates.data());
        local_select<Segments * K / Threads, K><<<Rows, Threads>>>(candidates.data(), out.data());
      }, out, expected);
}
