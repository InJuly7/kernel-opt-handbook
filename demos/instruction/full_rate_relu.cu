#include "benchmark.cuh"
constexpr int Threads = 128, Blocks = 624, Items = 16, Rounds = 256;

template <bool AddAbs>
__global__ void relu_reduce(const float* input, float* output) {
  int thread = blockIdx.x * blockDim.x + threadIdx.x;
  float value[Items], sum[Items] = {};
#pragma unroll
  for (int i = 0; i < Items; ++i) value[i] = input[thread * Items + i];
  for (int r = 0; r < Rounds; ++r) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      // Input fragment signs evolve in the integer pipe. This keeps the
      // hot FP32 loop focused on the activation and its reduction.
      unsigned bits = __float_as_uint(value[i]);
      bits ^= ((unsigned(r + i) ^ (unsigned(r) >> 2)) & 1u) << 31;
      value[i] = __uint_as_float(bits);
      float relu = AddAbs ? value[i] + fabsf(value[i]) : fmaxf(value[i], 0.0f);
      sum[i] += relu;
    }
  }
  float total = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) total += sum[i];
  // Fold the factor of 2 into an already required per-output scale.
  float scale = 1.0f + input[thread * Items] * 0.25f;
  output[thread] = total * (AddAbs ? scale * 0.5f : scale);
}

int main(int argc, char** argv) {
  constexpr int Count = Threads * Blocks;
  auto input = bench::input(Count * Items, 29);
  std::vector<float> expected(Count);
  for (int t = 0; t < Count; ++t) {
    float total = 0;
    for (int i = 0; i < Items; ++i) {
      float x = input[t * Items + i], sum = 0;
      for (int r = 0; r < Rounds; ++r) {
        if (((r + i) ^ (r >> 2)) & 1) x = -x;
        sum += std::max(x, 0.0f);
      }
      total += sum;
    }
    expected[t] = total * (1.0f + input[t * Items] * 0.25f);
  }
  bench::DeviceBuffer<float> data(input), out(Count);
  bench::compare("full-rate-relu", bench::options(argc, argv),
      [&] { relu_reduce<false><<<Blocks, Threads>>>(data.data(), out.data()); },
      [&] { relu_reduce<true><<<Blocks, Threads>>>(data.data(), out.data()); },
      out, expected, 1e-5, 1e-6);
}
