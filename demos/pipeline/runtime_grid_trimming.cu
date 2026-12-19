#include "benchmark.cuh"
constexpr int MaxTasks = 4096, ActiveTasks = 96, Threads = 128, Width = 128;

template <bool Trimmed>
__global__ void assign(const int* lengths, int* task_map, int active) {
  int task = blockIdx.x;
  if (task < active) {
    int lane = threadIdx.x;
    if (lane == 0) task_map[task] = task;
    task_map[MaxTasks + task * Width + lane] = lengths[task] + lane;
  } else {
    if (threadIdx.x == 0) task_map[task] = -1;
  }
  if constexpr (Trimmed) {
    // One active CTA writes the unused sentinel range without launching
    // thousands of empty worker CTAs.
    if (task == 0)
      for (int i = active + threadIdx.x; i < MaxTasks; i += Threads)
        task_map[i] = -1;
  }
}

int main(int argc, char** argv) {
  // Real task maps require only a sentinel per unused task, whereas active
  // bins also store metadata. Use a one-word sentinel array alongside tasks
  // to keep that cost explicit in an otherwise fixed-size workspace.
  std::vector<int> lengths(ActiveTasks), expected(MaxTasks + ActiveTasks * Width, -1);
  for (int i = 0; i < ActiveTasks; ++i) {
    lengths[i] = 3 * i;
    expected[i] = i;
    for (int j = 0; j < Width; ++j) expected[MaxTasks + i * Width + j] = lengths[i] + j;
  }
  bench::DeviceBuffer<int> data(lengths), output(expected.size());
  bench::compare("runtime-grid-trimming", bench::options(argc, argv),
      [&] { assign<false><<<MaxTasks, Threads>>>(data.data(), output.data(), ActiveTasks); },
      [&] { assign<true><<<ActiveTasks, Threads>>>(data.data(), output.data(), ActiveTasks); },
      output, expected);
}
