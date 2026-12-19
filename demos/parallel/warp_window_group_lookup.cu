#include "benchmark.cuh"
constexpr int Rows = 256, Groups = 1009, Active = 64, Tasks = 127, Workers = 4;

template <bool Window>
__global__ void lookup(const int* counts, int2* output) {
  int worker = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int* row = counts + blockIdx.x * Groups;
  if constexpr (!Window) {
    if (lane == 0) {
      int group = 0, begin = 0, size = row[0];
      for (int target = worker; target < Tasks; target += Workers) {
        while (target >= begin + size) {
          begin += size;
          size = row[++group];
        }
        output[blockIdx.x * Tasks + target] = make_int2(group, target - begin);
      }
    }
  } else {
    int window = -32, base = 0, window_total = 0, inclusive = 0, count = 0;
    for (int target = worker; target < Tasks; target += Workers) {
      // Each warp retains the prefix window while its persistent target remains
      // inside it. Empty windows are skipped without a serial per-expert walk.
      while (target >= base + window_total) {
        base += window_total;
        window += 32;
        int group = window + lane;
        count = group < Groups ? row[group] : 0;
        inclusive = count;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
          int previous = __shfl_up_sync(0xffffffffu, inclusive, delta);
          if (lane >= delta) inclusive += previous;
        }
        window_total = __shfl_sync(0xffffffffu, inclusive, 31);
      }
      unsigned mask = __ballot_sync(0xffffffffu, base + inclusive > target);
      int selected = __ffs(mask) - 1;
      int end = __shfl_sync(0xffffffffu, inclusive, selected);
      int size = __shfl_sync(0xffffffffu, count, selected);
      if (lane == 0)
        output[blockIdx.x * Tasks + target] = make_int2(window + selected, target - (base + end - size));
    }
  }
}

int main(int argc, char** argv) {
  std::vector<int> counts(Rows * Groups, 0), expected(Rows * Tasks * 2);
  for (int r = 0; r < Rows; ++r) {
    for (int j = 0; j < Active; ++j) counts[r * Groups + (r * 23 + j * 17) % Groups] = 1 + j % 3;
    int pos = 0;
    for (int g = 0; g < Groups; ++g)
      for (int i = 0; i < counts[r * Groups + g]; ++i) {
        expected[(r * Tasks + pos) * 2] = g;
        expected[(r * Tasks + pos) * 2 + 1] = i;
        ++pos;
      }
    if (pos != Tasks) throw std::runtime_error("invalid task fixture");
  }
  bench::DeviceBuffer<int> data(counts), out(expected.size());
  auto ptr = reinterpret_cast<int2*>(out.data());
  bench::compare("warp-window-group-lookup", bench::options(argc, argv),
      [&] { lookup<false><<<Rows, Workers * 32>>>(data.data(), ptr); },
      [&] { lookup<true><<<Rows, Workers * 32>>>(data.data(), ptr); },
      out, expected);
}
