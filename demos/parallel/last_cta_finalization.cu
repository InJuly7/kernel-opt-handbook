#include "benchmark.cuh"
constexpr int Rows = 128, Segments = 8, Chunk = 512, Threads = 128;

template <bool Finalize>
__global__ void partial_sums(const float* input, volatile float* scratch, int* done, float* output) {
  int row = blockIdx.x / Segments, segment = blockIdx.x % Segments;
  __shared__ float partial[Threads];
  float sum = 0;
  for (int i = threadIdx.x; i < Chunk; i += Threads)
    sum += input[(row * Segments + segment) * Chunk + i];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) partial[threadIdx.x] += partial[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scratch[row * Segments + segment] = partial[0];
    if constexpr (Finalize) {
      // Publish the partial before the counter. The final CTA does not spin
      // waiting for CTAs that may not be resident simultaneously.
      __threadfence();
      if (atomicAdd(done + row, 1) == Segments - 1) {
        float total = 0;
        for (int s = 0; s < Segments; ++s) total += scratch[row * Segments + s];
        output[row] = total;
        atomicExch(done + row, 0);
      }
    }
  }
}

__global__ void combine(const float* scratch, float* out) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < Rows) {
    float sum = 0;
    for (int s = 0; s < Segments; ++s) sum += scratch[row * Segments + s];
    out[row] = sum;
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(Rows * Segments * Chunk, 91);
  std::vector<float> expected(Rows, 0);
  for (int r = 0; r < Rows; ++r)
    for (int i = 0; i < Segments * Chunk; ++i) expected[r] += host[r * Segments * Chunk + i];
  bench::DeviceBuffer<float> data(host), scratch(Rows * Segments), out(Rows);
  bench::DeviceBuffer<int> done(Rows);
  done.clear();
  bench::compare("last-cta-finalization", bench::options(argc, argv),
      [&] {
        partial_sums<false><<<Rows * Segments, Threads>>>(data.data(), scratch.data(), done.data(), out.data());
        combine<<<1, 128>>>(scratch.data(), out.data());
      },
      [&] { partial_sums<true><<<Rows * Segments, Threads>>>(data.data(), scratch.data(), done.data(), out.data()); },
      out, expected);
}
