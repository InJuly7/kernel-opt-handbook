#include "copy.cuh"

constexpr int N = 1 << 22, Threads = 256;

// Row scale (embedding-like): coarsening reuses a single row-scale load per lane.
// Scalar accesses are explicit in both versions, so width is not a second variable.
template <int Items>
__global__ void scale(const float* input, const float* scales, float* output) {
  int i = blockIdx.x * Threads * Items + threadIdx.x;
  float s = copy_demo::scalar_load(scales + blockIdx.x / (4 / Items));
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int index = i + j * Threads;
    copy_demo::scalar_store(output + index, copy_demo::scalar_load(input + index) * s);
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(N), scales = bench::input(N / 1024, 4);
  auto expected = host;
  for (int i = 0; i < N; ++i) expected[i] *= scales[i / 1024];
  bench::DeviceBuffer<float> input(host), s(scales), output(N);
  bench::compare("thread-coarsening", bench::options(argc, argv),
      [&] { scale<1><<<N / Threads, Threads>>>(input.data(), s.data(), output.data()); },
      [&] { scale<4><<<N / (Threads * 4), Threads>>>(input.data(), s.data(), output.data()); }, output, expected);
}
