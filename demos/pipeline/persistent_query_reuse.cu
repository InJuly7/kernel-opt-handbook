#include "benchmark.cuh"
constexpr int Blocks = 78, Tasks = 64, QueriesPerBlock = 4, Heads = 64, Threads = 128;
constexpr int Width = Heads * Threads;

template <bool Reuse>
__global__ void score_tasks(const int* query_ids, const float* q, const float* k, float* output) {
  __shared__ __align__(16) float query[Width];
  int previous = -1;
  for (int step = 0; step < Tasks; ++step) {
    int task = blockIdx.x * Tasks + step;
    int id = query_ids[task];
    if (!Reuse || id != previous) {
      const float4* src = reinterpret_cast<const float4*>(q + id * Width);
      auto dst = reinterpret_cast<float4*>(query);
      for (int i = threadIdx.x; i < Width / 4; i += Threads) dst[i] = src[i];
      previous = id;
    }
    __syncthreads();
    float key = k[task * Threads + threadIdx.x];
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Heads; ++i)
      sum = fmaf(query[i * Threads + threadIdx.x], key, sum);
    output[task * Threads + threadIdx.x] = sum;
    __syncthreads();
  }
}

int main(int argc, char** argv) {
  auto q = bench::input(Blocks * QueriesPerBlock * Width, 27);
  auto k = bench::input(size_t(Blocks) * Tasks * Threads, 59);
  std::vector<int> ids(Blocks * Tasks);
  std::vector<float> expected(size_t(Blocks) * Tasks * Threads);
  for (int b = 0; b < Blocks; ++b) for (int s = 0; s < Tasks; ++s) {
    int task = b * Tasks + s;
    // The runtime map, not a compile-time property, groups KV tiles by Q.
    ids[task] = b * QueriesPerBlock + (s < 7 ? 0 : s < 23 ? 1 : s < 48 ? 2 : 3);
    for (int t = 0; t < Threads; ++t) for (int i = 0; i < Heads; ++i) {
      int j = i * Threads + t;
      expected[task * Threads + t] += q[ids[task] * Width + j] * k[task * Threads + t];
    }
  }
  bench::DeviceBuffer<int> map(ids);
  bench::DeviceBuffer<float> dq(q), dk(k), out(expected.size());
  bench::compare("persistent-query-reuse", bench::options(argc, argv),
      [&] { score_tasks<false><<<Blocks, Threads>>>(map.data(), dq.data(), dk.data(), out.data()); },
      [&] { score_tasks<true><<<Blocks, Threads>>>(map.data(), dq.data(), dk.data(), out.data()); },
      out, expected);
}
