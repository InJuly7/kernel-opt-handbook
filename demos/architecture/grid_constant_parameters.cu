#include "benchmark.cuh"

constexpr int Count = 1 << 20, Size = 128, Threads = 128;
struct Schedule {
  int offsets[Size];
};

// Taking the address of a normal by-value parameter permits a per-thread
// local copy. The grid-constant qualifier lets the callee use parameter memory.
__device__ __noinline__ int lookup(const Schedule* schedule, unsigned key) {
  int result = 0;
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    key = ((key * 13u) + 7u) & (Size - 1);
    result += schedule->offsets[key];
  }
  return result;
}

__global__ void ordinary(const Schedule schedule, const unsigned* keys, int* result) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  result[i] = lookup(&schedule, keys[i]);
}

__global__ void grid_constant(const __grid_constant__ Schedule schedule, const unsigned* keys,
                              int* result) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  result[i] = lookup(&schedule, keys[i]);
}

int main(int argc, char** argv) {
  Schedule schedule{};
  for (int i = 0; i < Size; ++i) schedule.offsets[i] = i * i - 3 * i;
  std::vector<unsigned> keys(Count);
  std::vector<int> expected(Count);
  for (int i = 0; i < Count; ++i) {
    keys[i] = unsigned(i) * 57u + i / 13;
    unsigned key = keys[i];
    for (int j = 0; j < 8; ++j) {
      key = ((key * 13u) + 7u) & (Size - 1);
      expected[i] += schedule.offsets[key];
    }
  }
  bench::DeviceBuffer<unsigned> input(keys);
  bench::DeviceBuffer<int> out(Count);
  bench::compare("grid-constant-parameters", bench::options(argc, argv),
      [&] { ordinary<<<Count / Threads, Threads>>>(schedule, input.data(), out.data()); },
      [&] { grid_constant<<<Count / Threads, Threads>>>(schedule, input.data(), out.data()); },
      out, expected);
}
