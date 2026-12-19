#include "benchmark.cuh"
constexpr int Rows = 312, Pages = 1024, DataPages = 128, Threads = 32;

template <bool Cached>
__global__ void paged_sum(const int* table, const float* data, float* output) {
  int lane = threadIdx.x, row = blockIdx.x;
  __shared__ float staged[DataPages * Threads];
  // Small consumer table is resident on-chip so the experiment exposes the
  // latency of the page-index stream rather than a second long GMEM chain.
  for (int i = lane; i < DataPages * Threads; i += Threads) staged[i] = data[i];
  __syncwarp();
  float sum = 0;
  for (int base = 0; base < Pages; base += 32) {
    int cached = 0;
    if constexpr (Cached) cached = table[row * Pages + base + lane];
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
      // Every warp member needs the same page index. The optimized path
      // preloads a full window of metadata and broadcasts from lane registers.
      int page;
      if constexpr (Cached) page = __shfl_sync(0xffffffffu, cached, i);
      else page = table[row * Pages + base + i];
      sum += staged[page * Threads + lane];
    }
  }
  output[row * Threads + lane] = sum;
}

int main(int argc, char** argv) {
  std::vector<int> table(Rows * Pages);
  unsigned rng = 67;
  for (auto& v : table) {
    rng = rng * 1664525u + 1013904223u;
    v = (rng >> 13) % DataPages;
  }
  auto host = bench::input(DataPages * Threads, 52);
  std::vector<float> expected(Rows * Threads);
  for (int r = 0; r < Rows; ++r) for (int p = 0; p < Pages; ++p)
    for (int l = 0; l < Threads; ++l) expected[r * Threads + l] += host[table[r * Pages + p] * Threads + l];
  bench::DeviceBuffer<int> metadata(table);
  bench::DeviceBuffer<float> data(host), out(expected.size());
  bench::compare("warp-metadata-cache", bench::options(argc, argv),
      [&] { paged_sum<false><<<Rows, Threads>>>(metadata.data(), data.data(), out.data()); },
      [&] { paged_sum<true><<<Rows, Threads>>>(metadata.data(), data.data(), out.data()); },
      out, expected);
}
