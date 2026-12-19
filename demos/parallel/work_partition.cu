#include "benchmark.cuh"
constexpr int Rows = 32, Cols = 1 << 18, Threads = 256;

// Split the long K dimension of GEMV across CTAs when there are too few rows.
template <int Splits>
__global__ void gemv(const float* a, const float* x, float* output) {
  __shared__ float partial[Threads/32];
  int row = blockIdx.x / Splits, split = blockIdx.x % Splits, lane = threadIdx.x & 31;
  float sum = 0;
  int start = split * (Cols / Splits), end = start + Cols / Splits;
  for (int k = start + threadIdx.x; k < end; k += Threads) sum = fmaf(a[row*Cols+k], x[k], sum);
#pragma unroll
  for (int delta=16; delta; delta/=2) sum += __shfl_down_sync(0xffffffff,sum,delta);
  if (!lane) partial[threadIdx.x/32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = lane < Threads/32 ? partial[lane] : 0;
#pragma unroll
    for (int delta=16; delta; delta/=2) sum += __shfl_down_sync(0xffffffff,sum,delta);
    if (!lane) atomicAdd(output+row,sum);
  }
}

int main(int argc, char** argv) {
  auto a=bench::input(Rows*Cols), x=bench::input(Cols,77);
  std::vector<float> expected(Rows,0);
  for (int r=0; r<Rows; ++r) {
    double sum=0;
    for (int k=0;k<Cols;++k) sum += double(a[r*Cols+k])*x[k];
    expected[r]=sum;
  }
  bench::DeviceBuffer<float> da(a), dx(x), output(Rows);
  bench::compare("work-partition",bench::options(argc,argv),
      [&]{output.clear();gemv<1><<<Rows,Threads>>>(da.data(),dx.data(),output.data());},
      [&]{output.clear();gemv<8><<<Rows*8,Threads>>>(da.data(),dx.data(),output.data());},
      [&](const char* variant){bench::verify(output.download(),expected,variant,1e-3,1e-5);});
}
