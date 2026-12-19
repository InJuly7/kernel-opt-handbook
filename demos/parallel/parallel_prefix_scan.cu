#include "benchmark.cuh"
#include <cub/block/block_scan.cuh>
constexpr int Rows = 1024, Experts = 1024, Threads = 256, Items = Experts / Threads;

__global__ void sequential(const int* counts, int* output) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int prefix = 0;
  for (int i = 0; i < Experts; ++i) {
    output[r * Experts + i] = prefix;
    prefix += counts[r * Experts + i];
  }
}

__global__ void block_scan(const int* counts, int* output) {
  using Scan = cub::BlockScan<int, Threads>;
  __shared__ typename Scan::TempStorage temp;
  const int4* input = reinterpret_cast<const int4*>(counts + blockIdx.x * Experts);
  int4* out = reinterpret_cast<int4*>(output + blockIdx.x * Experts);
  int4 packed = input[threadIdx.x];
  int values[Items] = {packed.x, packed.y, packed.z, packed.w};
  Scan(temp).ExclusiveSum(values, values);
  out[threadIdx.x] = make_int4(values[0], values[1], values[2], values[3]);
}

int main(int argc, char** argv) {
  std::vector<int> counts(Rows * Experts), expected(counts.size());
  for (int r = 0; r < Rows; ++r) {
    int sum = 0;
    for (int i = 0; i < Experts; ++i) {
      counts[r * Experts + i] = (r * 3 + i * 7) % 19;
      expected[r * Experts + i] = sum;
      sum += counts[r * Experts + i];
    }
  }
  bench::DeviceBuffer<int> data(counts), out(expected.size());
  bench::compare("parallel-prefix-scan", bench::options(argc, argv),
      [&] { sequential<<<Rows / 32, 32>>>(data.data(), out.data()); },
      [&] { block_scan<<<Rows, Threads>>>(data.data(), out.data()); },
      out, expected);
}
