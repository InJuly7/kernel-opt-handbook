#include "benchmark.cuh"
constexpr int Requests = 96, Rows = 4096, Heads = 16, RowsPerBlock = 4, Threads = 128;

template <bool Fanout>
__global__ void lookup(const int* offsets, int2* result) {
  int base = blockIdx.x * RowsPerBlock;
  int tid = threadIdx.x;
  if constexpr (Fanout) {
    __shared__ int2 found[RowsPerBlock];
    // Each thread examines a request interval for all four consumer rows.
    // Intervals are disjoint, so only their owner writes each shared slot.
    if (tid < Requests) {
      int begin = offsets[tid], end = offsets[tid + 1];
#pragma unroll
      for (int r = 0; r < RowsPerBlock; ++r) {
        int row = base + r;
        if (row >= begin && row < end) found[r] = make_int2(tid, row - begin);
      }
    }
    __syncthreads();
    if (tid < RowsPerBlock) result[blockIdx.y * Rows + base + tid] = found[tid];
  } else {
    if ((tid & 31) == 0) {
      int row = base + tid / 32, lo = 0, hi = Requests;
      while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (offsets[mid] <= row) lo = mid;
        else hi = mid;
      }
      result[blockIdx.y * Rows + row] = make_int2(lo, row - offsets[lo]);
    }
  }
}

int main(int argc, char** argv) {
  std::vector<int> offsets(Requests + 1);
  for (int r = 0; r < Requests; ++r) offsets[r + 1] = offsets[r] + 1 + (r * 17) % 83;
  int total = offsets.back();
  for (int r = 1; r <= Requests; ++r) offsets[r] = offsets[r] * Rows / total;
  std::vector<int> expected(Heads * Rows * 2);
  for (int r = 0; r < Rows; ++r) {
    int request = std::upper_bound(offsets.begin(), offsets.end(), r) - offsets.begin() - 1;
    for (int h = 0; h < Heads; ++h) {
      expected[(h * Rows + r) * 2] = request;
      expected[(h * Rows + r) * 2 + 1] = r - offsets[request];
    }
  }
  bench::DeviceBuffer<int> input(offsets), out(expected.size());
  dim3 grid(Rows / RowsPerBlock, Heads);
  auto result = reinterpret_cast<int2*>(out.data());
  bench::compare("parallel-prefix-lookup", bench::options(argc, argv),
      [&] { lookup<false><<<grid, Threads>>>(input.data(), result); },
      [&] { lookup<true><<<grid, Threads>>>(input.data(), result); },
      out, expected);
}
