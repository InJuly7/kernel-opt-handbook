#include "benchmark.cuh"
#include <cub/block/block_radix_sort.cuh>
constexpr int Rows = 256, Width = 4096, K = 32, Threads = 256;
constexpr int Items = Width / Threads, CandidateItems = 2, Capacity = Threads * CandidateItems;
using FullSort = cub::BlockRadixSort<unsigned, Threads, Items>;
using SampleSort = cub::BlockRadixSort<unsigned, Threads, 1>;
using CandidateSort = cub::BlockRadixSort<unsigned, Threads, CandidateItems>;

template <bool Sample>
__global__ void select(const unsigned* input, unsigned* output) {
  union SortStorage {
    typename FullSort::TempStorage full;
    typename SampleSort::TempStorage sample;
    typename CandidateSort::TempStorage candidate;
  };
  __shared__ SortStorage storage;
  __shared__ unsigned candidates[Capacity], threshold;
  __shared__ int count;
  const unsigned* row = input + blockIdx.x * Width;
  if constexpr (Sample) {
    unsigned sample[1] = {row[threadIdx.x * Items]};
    SampleSort(storage.sample).SortDescending(sample);
    // ~16 of 256 samples predict a permissive threshold for top-32.
    if (threadIdx.x == 15) threshold = sample[0];
    if (!threadIdx.x) count = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < Width; i += Threads) {
      unsigned value = row[i];
      if (value >= threshold) {
        int slot = atomicAdd(&count, 1);
        if (slot < Capacity) candidates[slot] = value;
      }
    }
    __syncthreads();
    // Rank verification ensures no omitted key can belong to the true top K.
    // Overflow and undershooting both fall back to the exact full-row sort.
    if (count >= K && count <= Capacity) {
      unsigned values[CandidateItems];
#pragma unroll
      for (int i = 0; i < CandidateItems; ++i) {
        int j = threadIdx.x * CandidateItems + i;
        values[i] = j < count ? candidates[j] : 0;
      }
      CandidateSort(storage.candidate).SortDescending(values);
#pragma unroll
      for (int i = 0; i < CandidateItems; ++i)
        if (threadIdx.x * CandidateItems + i < K)
          output[blockIdx.x * K + threadIdx.x * CandidateItems + i] = values[i];
      return;
    }
  }
  unsigned values[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) values[i] = row[threadIdx.x + i * Threads];
  FullSort(storage.full).SortDescending(values);
#pragma unroll
  for (int i = 0; i < Items; ++i)
    if (threadIdx.x * Items + i < K) output[blockIdx.x * K + threadIdx.x * Items + i] = values[i];
}

int main(int argc, char** argv) {
  std::vector<unsigned> keys(Rows * Width), expected(Rows * K);
  unsigned seed = 521;
  for (int r = 0; r < Rows; ++r) {
    std::vector<unsigned> row(Width);
    for (int i = 0; i < Width; ++i) {
      seed = seed * 1664525u + 1013904223u;
      unsigned high = seed >> 12;
      // Adversarial rows trigger both candidate underflow and overflow.
      if (r == 0) high = i % Items == 0 ? 0xfffff : 0;
      if (r == 1) high = i % Items == 0 ? 1 : 0xffffe;
      row[i] = (high << 12) | i;
      if (!row[i]) row[i] = 1u << 12;
      if (r == 2) row[i] = 7; // tie-heavy row overflows compact candidate storage
      if (r == 3) row[i] = i % 101 == 0 ? 9 : 2;
      keys[r * Width + i] = row[i];
    }
    std::partial_sort(row.begin(), row.begin() + K, row.end(), std::greater<unsigned>());
    std::copy_n(row.begin(), K, expected.begin() + r * K);
  }
  bench::DeviceBuffer<unsigned> data(keys), out(expected.size());
  bench::compare("sample-verified-topk", bench::options(argc, argv),
      [&] { select<false><<<Rows, Threads>>>(data.data(), out.data()); },
      [&] { select<true><<<Rows, Threads>>>(data.data(), out.data()); },
      out, expected);
}
