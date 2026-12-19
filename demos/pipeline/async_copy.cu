#include "async_pipeline.cuh"
namespace wide_copy {
constexpr int Blocks=256, Threads=128, Items=16, Tiles=16;

// A wider staging tile amortizes one commit and wait over 16 copies per lane.
// All inputs are consumed by another thread, so GMEM→SMEM is observable.
template<bool Async>
__global__ void stage(const float4* input,float* output) {
  __shared__ float4 buffer[Items][Threads];
  int t=threadIdx.x,base=blockIdx.x*Tiles*Items*Threads;
  float sum=0;
  for(int tile=0;tile<Tiles;++tile) {
#pragma unroll
    for(int i=0;i<Items;++i) {
      const float4* source=input+base+(tile*Items+i)*Threads+t;
      if constexpr(Async)pipeline_demo::copy_async(&buffer[i][t],source);
      else buffer[i][t]=*source;
    }
    if constexpr(Async){pipeline_demo::commit();pipeline_demo::wait<0>();}
    __syncthreads();
#pragma unroll
    for(int i=0;i<Items;++i)sum=pipeline_demo::consume(buffer[i][(t+1)%Threads],sum);
    __syncthreads();
  }
  output[blockIdx.x*Threads+t]=sum;
}
}
int main(int argc,char** argv) {
  using namespace wide_copy;
  auto host=bench::input(size_t(Blocks)*Tiles*Items*Threads*4);
  std::vector<float> expected(Blocks*Threads,0);
  for(int b=0;b<Blocks;++b)for(int t=0;t<Threads;++t)for(int j=0;j<Tiles*Items;++j) {
    size_t i=(size_t(b)*Tiles*Items*Threads+j*Threads+(t+1)%Threads)*4;
    expected[b*Threads+t]+=host[i]+host[i+1]+host[i+2]+host[i+3];
  }
  bench::DeviceBuffer<float> input(host),output(expected.size());
  auto source=reinterpret_cast<const float4*>(input.data());
  bench::compare("async-copy",bench::options(argc,argv),
      [&]{stage<false><<<Blocks,Threads>>>(source,output.data());},
      [&]{stage<true><<<Blocks,Threads>>>(source,output.data());},output,expected);
}
