#include "benchmark.cuh"
#include <cstdint>
constexpr int N=1<<22, Threads=256;

// Exactly representable E2M1 values. Baseline software encodes two low-bit
// values and packs nibbles; hardware conversion combines those operations.
__host__ __device__ uint8_t encode(float x) {
  float magnitude=x<0?-x:x;
  uint8_t code=magnitude==0?0:magnitude==0.5f?1:magnitude==1?2:magnitude==1.5f?3:magnitude==2?4:magnitude==3?5:magnitude==4?6:7;
  return uint8_t(code|(x<0?8:0));
}
__global__ void baseline(const float2* input,uint8_t* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;float2 x=input[i];
  output[i]=uint8_t(encode(x.x)|(encode(x.y)<<4));
}
__global__ void optimized(const float2* input,uint8_t* output) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;float2 x=input[i];uint32_t packed;
  asm volatile("{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,%1,%2;mov.b32 %0,{p,0,0,0};}":"=r"(packed):"f"(x.y),"f"(x.x));
  output[i]=uint8_t(packed);
}
int main(int argc,char** argv) {
  const float representable[]={0,0.5f,1,1.5f,2,3,4,6,-0.5f,-1,-1.5f,-2,-3,-4,-6};
  std::vector<float> host(N);std::vector<uint8_t> expected(N/2);
  for(int i=0;i<N;++i)host[i]=representable[(i*7)%15];
  for(int i=0;i<N/2;++i)expected[i]=uint8_t(encode(host[i*2])|(encode(host[i*2+1])<<4));
  bench::DeviceBuffer<float> input(host);bench::DeviceBuffer<uint8_t> output(expected.size());
  bench::compare("packed-low-fp-extension",bench::options(argc,argv),
      [&]{baseline<<<N/2/Threads,Threads>>>(reinterpret_cast<const float2*>(input.data()),output.data());},
      [&]{optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<const float2*>(input.data()),output.data());},output,expected);
}
