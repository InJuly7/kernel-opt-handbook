#include "benchmark.cuh"

constexpr int Requests = 32, Splits = 4, Threads = 128, Tile = 2048;

// Each work item consumes the same number of elements and writes one partial.
__device__ void reduce_tile(const float* data, float* partial, int tile) {
  __shared__ float sums[Threads];
  float sum = 0;
  for (int i = threadIdx.x; i < Tile; i += Threads) sum += data[tile * Tile + i];
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) sums[threadIdx.x] += sums[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[tile] = sums[0];
  __syncthreads();
}

__global__ void static_assign(const float* data, const int* offsets, float* partial) {
  int request = blockIdx.x / Splits, split = blockIdx.x % Splits;
  for (int tile = offsets[request] + split; tile < offsets[request + 1]; tile += Splits)
    reduce_tile(data, partial, tile);
}

// Build a tile map from runtime request lengths, splitting the concatenated
// tiles evenly between the same number of worker CTAs.
__global__ void make_task_map(const int* offsets, int2* tasks, int total) {
  int worker = threadIdx.x;
  int begin = total * worker / (Requests * Splits);
  int end = total * (worker + 1) / (Requests * Splits);
  // Keep the request ID as metadata for consumers of a paged/ragged input.
  int request = 0;
  while (request + 1 < Requests && offsets[request + 1] <= begin) ++request;
  for (int tile = begin; tile < end; ++tile) {
    while (request + 1 < Requests && offsets[request + 1] <= tile) ++request;
    tasks[tile] = make_int2(request, tile - offsets[request]);
  }
}

__global__ void balanced_assign(const float* data, const int* offsets, const int2* tasks,
                                float* partial, int total) {
  int begin = total * blockIdx.x / gridDim.x;
  int end = total * (blockIdx.x + 1) / gridDim.x;
  for (int i = begin; i < end; ++i) {
    int2 task = tasks[i];
    reduce_tile(data, partial, offsets[task.x] + task.y);
  }
}

int main(int argc, char** argv) {
  std::vector<int> offsets(Requests + 1);
  for (int r = 0; r < Requests; ++r) offsets[r + 1] = offsets[r] + (r == 3 ? 1024 : 2 + r % 3);
  int total = offsets.back();
  auto host = bench::input(size_t(total) * Tile, 32);
  std::vector<float> expected(total);
  for (int t = 0; t < total; ++t)
    for (int i = 0; i < Tile; ++i) expected[t] += host[t * Tile + i];
  bench::DeviceBuffer<float> data(host), output(total);
  bench::DeviceBuffer<int> lengths(offsets);
  bench::DeviceBuffer<int2> tasks(total);
  bench::compare("runtime-task-balancing", bench::options(argc, argv),
      [&] { static_assign<<<Requests * Splits, Threads>>>(data.data(), lengths.data(), output.data()); },
      [&] {
        make_task_map<<<1, Requests * Splits>>>(lengths.data(), tasks.data(), total);
        balanced_assign<<<Requests * Splits, Threads>>>(data.data(), lengths.data(), tasks.data(), output.data(), total);
      }, output, expected);
}
