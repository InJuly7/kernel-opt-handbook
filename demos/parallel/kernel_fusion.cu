#include "benchmark.cuh"

constexpr int N = 1 << 24, Threads = 256;

__global__ void add_baseline(const float* a, const float* b, float* temporary) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  temporary[i] = a[i] + b[i];
}
__global__ void relu_baseline(const float* temporary, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = fmaxf(0.0f, temporary[i]);
}
__global__ void optimized(const float* a, const float* b, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = fmaxf(0.0f, a[i] + b[i]);
}

int main(int argc, char** argv) {
  auto a = bench::input(N), b = bench::input(N, 321);
  std::vector<float> expected(N);
  for (int i = 0; i < N; ++i) expected[i] = std::max(0.0f, a[i] + b[i]);
  bench::DeviceBuffer<float> da(a), db(b), temp(N), output(N);
  bench::compare("kernel-fusion", bench::options(argc, argv),
      [&] { add_baseline<<<N / Threads, Threads>>>(da.data(), db.data(), temp.data());
            relu_baseline<<<N / Threads, Threads>>>(temp.data(), output.data()); },
      [&] { optimized<<<N / Threads, Threads>>>(da.data(), db.data(), output.data()); }, output, expected);
}
