#include "copy.cuh"
constexpr int Threads = 128, Rows = 1 << 15, Cols = 128, Steps = 16;

__device__ __forceinline__ float update(float value) {
  float bias = value * 0.015625f;
#pragma unroll
  for (int j = 0; j < Steps; ++j) value = __fmaf_rn(value, 0.984375f, bias);
  return value;
}

// Identical pointwise epilogue and global addresses. Keeping a large tile live
// across the computation vs small tiles demonstrates register lifetime tradeoffs.
template <int Live>
__global__ void transform(const float* input, float* output) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll 1
  for (int start = 0; start < Cols; start += Live) {
    float tile[Live];
#pragma unroll
    for (int j = 0; j < Live; ++j) tile[j] = copy_demo::scalar_load(input + (start+j)*Rows+row);
#pragma unroll
    for (int j = 0; j < Live; ++j) tile[j] = update(tile[j]);
#pragma unroll
    for (int j = 0; j < Live; ++j) copy_demo::scalar_store(output + (start+j)*Rows+row,tile[j]);
  }
}

int main(int argc, char** argv) {
  auto host = bench::input(Rows*Cols), expected = host;
  for (float& x : expected) {
    float bias = x*0.015625f;
    for (int j=0;j<Steps;++j) x=std::fma(x,0.984375f,bias);
  }
  bench::DeviceBuffer<float> input(host), output(host.size());
  bench::compare("register-reuse", bench::options(argc, argv),
      [&]{transform<128><<<Rows/Threads,Threads>>>(input.data(),output.data());},
      [&]{transform<8><<<Rows/Threads,Threads>>>(input.data(),output.data());},output,expected);
}
