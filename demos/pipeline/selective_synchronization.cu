#include "benchmark.cuh"
constexpr int Threads=256, Blocks=256, Steps=128;

template<bool WarpOnly>
__global__ void exchange(const float* input,float* output) {
  __shared__ volatile float values[Threads];
  int t=threadIdx.x,i=blockIdx.x*Threads+t;
  float bias=input[i],value=bias;
  for(int step=0;step<Steps;++step) {
    values[t]=value;
    if constexpr(WarpOnly) __syncwarp(); else __syncthreads();
    value=bias+values[t^1]*0.5f;
    if constexpr(WarpOnly) __syncwarp(); else __syncthreads();
  }
  output[i]=value;
}

int main(int argc,char** argv) {
  auto host=bench::input(Blocks*Threads),expected=host;
  for(int i=0;i<Blocks*Threads;i+=2) {
    float a=host[i],b=host[i+1];
    for(int step=0;step<Steps;++step) {
      float na=host[i]+b*0.5f,nb=host[i+1]+a*0.5f;a=na;b=nb;
    }
    expected[i]=a;expected[i+1]=b;
  }
  bench::DeviceBuffer<float> input(host),output(host.size());
  bench::compare("selective-synchronization",bench::options(argc,argv),
      [&]{exchange<false><<<Blocks,Threads>>>(input.data(),output.data());},
      [&]{exchange<true><<<Blocks,Threads>>>(input.data(),output.data());},output,expected,1e-6,1e-6);
}
