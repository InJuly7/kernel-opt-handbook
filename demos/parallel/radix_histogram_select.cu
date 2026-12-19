#include "benchmark.cuh"
#include <cub/block/block_radix_sort.cuh>
constexpr int Rows = 256, Width = 4096, K = 128, Threads = 256, Items = Width / Threads;

__global__ void sort_topk(const unsigned* input, unsigned* output) {
  using Sort = cub::BlockRadixSort<unsigned, Threads, Items>;
  __shared__ typename Sort::TempStorage scratch;
  unsigned keys[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) keys[i] = input[blockIdx.x * Width + threadIdx.x + i * Threads];
  Sort(scratch).SortDescending(keys);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int rank = threadIdx.x * Items + i;
    if (rank < K) output[blockIdx.x * K + rank] = keys[i];
  }
}

__global__ void select_radix(const unsigned* input, unsigned* output) {
  __shared__ int histogram[256], remaining, count;
  __shared__ unsigned prefix;
  const unsigned* row = input + blockIdx.x * Width;
  unsigned keys[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) keys[i] = row[threadIdx.x + i * Threads];
  if (!threadIdx.x) {
    prefix = 0;
    remaining = K;
    count = 0;
  }
  __syncthreads();
  // Four high-to-low byte histograms identify the kth key without ordering
  // keys inside a bucket. The final collection handles ties separately.
  for (int shift = 24; shift >= 0; shift -= 8) {
    histogram[threadIdx.x] = 0;
    __syncthreads();
    unsigned chosen = prefix;
    unsigned mask = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
#pragma unroll
    for (int i = 0; i < Items; ++i)
      if ((keys[i] & mask) == chosen) atomicAdd(histogram + ((keys[i] >> shift) & 255), 1);
    __syncthreads();
    if (threadIdx.x == 0) {
      int bucket = 255, rank = remaining;
      for (; bucket >= 0; --bucket) {
        if (rank <= histogram[bucket]) break;
        rank -= histogram[bucket];
      }
      prefix |= unsigned(bucket) << shift;
      remaining = rank;
    }
    __syncthreads();
  }
  unsigned threshold = prefix;
#pragma unroll
  for (int i = 0; i < Items; ++i)
    if (keys[i] > threshold) {
      int j = atomicAdd(&count, 1);
      output[blockIdx.x * K + j] = keys[i];
    }
  __syncthreads();
  // The boundary bin may contain more ties than the remaining capacity.
  // Every strictly greater key is already admitted before any equal key.
#pragma unroll
  for (int i = 0; i < Items; ++i)
    if (keys[i] == threshold) {
      int j = atomicAdd(&count, 1);
      if (j < K) output[blockIdx.x * K + j] = keys[i];
    }
}

int main(int argc, char** argv) {
  std::vector<unsigned> keys(Rows * Width), expected(Rows * K);
  unsigned seed = 71;
  for (int r = 0; r < Rows; ++r) {
    std::vector<unsigned> row(Width);
    for (int i = 0; i < Width; ++i) {
      seed = 1664525u * seed + 1013904223u;
      row[i] = (seed & 0xfffff000u) | i; // typical unique score key
      if (r == 0) row[i] = 17;           // all equal
      if (r == 1) row[i] = i % 11 == 0 ? 32 : 31; // many selected ties
      if (r == 2) row[i] = i % 97 == 0 ? ~0u : 42; // ties at rank K
      keys[r * Width + i] = row[i];
    }
    std::partial_sort(row.begin(), row.begin() + K, row.end(), std::greater<unsigned>());
    std::copy_n(row.begin(), K, expected.begin() + r * K);
  }
  bench::DeviceBuffer<unsigned> data(keys), out(expected.size());
  auto verify = [&](const char* v) {
    auto actual = out.download();
    for (int r = 0; r < Rows; ++r)
      std::sort(actual.begin() + r * K, actual.begin() + (r + 1) * K, std::greater<unsigned>());
    bench::verify(actual, expected, v);
  };
  bench::compare("radix-histogram-select", bench::options(argc, argv),
      [&] { sort_topk<<<Rows, Threads>>>(data.data(), out.data()); },
      [&] { select_radix<<<Rows, Threads>>>(data.data(), out.data()); }, verify);
}
