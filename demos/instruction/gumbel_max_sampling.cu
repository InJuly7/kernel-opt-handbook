#include "benchmark.cuh"
#include <math_constants.h>
constexpr int Rows = 512, Vocab = 4096, Threads = 256;
constexpr int Items = Vocab / Threads;

__device__ float block_reduce(float* scratch, float value, bool maximum) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) {
      scratch[threadIdx.x] = maximum ? fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + delta])
                                     : scratch[threadIdx.x] + scratch[threadIdx.x + delta];
    }
    __syncthreads();
  }
  float result = scratch[0];
  __syncthreads();
  return result;
}

template <bool Direct>
__global__ void sample(const float* logits, const float* noise, int* output) {
  __shared__ float scratch[Threads];
  __shared__ int indices[Threads];
  int base = blockIdx.x * Vocab;
  float values[Items];
  float maximum = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    values[i] = logits[base + threadIdx.x + i * Threads];
    if constexpr (!Direct) maximum = fmaxf(maximum, values[i]);
  }
  float sum = 1.0f;
  if constexpr (!Direct) {
    maximum = block_reduce(scratch, maximum, true);
    sum = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      values[i] = expf(values[i] - maximum);
      sum += values[i];
    }
    sum = block_reduce(scratch, sum, false);
  }
  float best = -CUDART_INF_F;
  int best_i = -1;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int j = threadIdx.x + i * Threads;
    float score = (Direct ? values[i] : logf(values[i] / sum)) + noise[base + j];
    if (score > best) { best = score; best_i = j; }
  }
  scratch[threadIdx.x] = best;
  indices[threadIdx.x] = best_i;
  __syncthreads();
  for (int delta = Threads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta) {
      float other = scratch[threadIdx.x + delta];
      if (other > scratch[threadIdx.x]) {
        scratch[threadIdx.x] = other;
        indices[threadIdx.x] = indices[threadIdx.x + delta];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) output[blockIdx.x] = indices[0];
}

int main(int argc, char** argv) {
  auto logits = bench::input(Rows * Vocab, 63);
  std::vector<float> noise(logits.size());
  std::vector<int> expected(Rows);
  unsigned seed = 19;
  for (int r = 0; r < Rows; ++r) {
    double best = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < Vocab; ++j) {
      int i = r * Vocab + j;
      seed = seed * 1664525u + 1013904223u;
      double u = (double(seed) + 0.5) / 4294967296.0;
      noise[i] = float(-std::log(-std::log(u)));
      logits[i] *= 4.0f;
      double score = double(logits[i]) + noise[i];
      if (score > best) { best = score; expected[r] = j; }
    }
  }
  bench::DeviceBuffer<float> dl(logits), dn(noise);
  bench::DeviceBuffer<int> out(Rows);
  bench::compare("gumbel-max-sampling", bench::options(argc, argv),
      [&] { sample<false><<<Rows, Threads>>>(dl.data(), dn.data(), out.data()); },
      [&] { sample<true><<<Rows, Threads>>>(dl.data(), dn.data(), out.data()); },
      out, expected);
}
