#include "wgmma_demo.cuh"
constexpr int Steps=128, Threads=128;

// Two independent matrix result slots. Critical dependency is the scalar
// epilogue reading the completed tile, as in a QK-to-softmax pipeline.
__device__ __forceinline__ void issue(float (&c)[16],unsigned long long a,unsigned long long b) {
  asm volatile("wgmma.fence.sync.aligned;":::"memory");
  asm volatile("{.reg .pred p; setp.ne.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},%16,%17,p,1,1,0,0;}"
      :"=f"(c[0]),"=f"(c[1]),"=f"(c[2]),"=f"(c[3]),"=f"(c[4]),"=f"(c[5]),"=f"(c[6]),"=f"(c[7]),"=f"(c[8]),"=f"(c[9]),"=f"(c[10]),"=f"(c[11]),"=f"(c[12]),"=f"(c[13]),"=f"(c[14]),"=f"(c[15]):"l"(a),"l"(b):"memory");
  wgmma_demo::commit();
}
__device__ __forceinline__ float consume(float (&c)[16],float scalar,float bias) {
  asm volatile("":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]));
  float value=__fmaf_rn(c[0],0.0625f,bias);
#pragma unroll
  for(int j=0;j<32;++j) {
    float next;asm volatile("fma.rn.f32 %0,%1,%2,%3;":"=f"(next):"f"(scalar),"f"(0.875f),"f"(value));scalar=next;
  }
  return scalar;
}
template<bool Overlap>
__global__ void matmul(const float* input,float* output) {
  __shared__ __align__(128) __half a[64*16],b[32*16];
  int t=threadIdx.x;float x=input[2*blockIdx.x],y=input[2*blockIdx.x+1];
  for(int i=t;i<64*16;i+=Threads)a[i]=__float2half(x);
  for(int i=t;i<32*16;i+=Threads)b[i]=__float2half(y);
  asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();
  auto da=wgmma_demo::descriptor(a),db=wgmma_demo::descriptor(b);
  float current[16],next[16],scalar=0;
  if constexpr(Overlap){
    issue(current,da,db);wgmma_demo::wait();
#pragma unroll 1
    for(int i=0;i<Steps;i+=2){
      issue(next,da,db);scalar=consume(current,scalar,y);wgmma_demo::wait();
      if(i+2<Steps){issue(current,da,db);scalar=consume(next,scalar,y);wgmma_demo::wait();}
      else scalar=consume(next,scalar,y);
    }
  }else{
#pragma unroll 1
    for(int i=0;i<Steps;++i){issue(current,da,db);wgmma_demo::wait();scalar=consume(current,scalar,y);}
  }
  output[blockIdx.x*Threads+t]=scalar;
}
int main(int argc,char** argv) {
  int blocks=0;CUDA_CHECK(cudaDeviceGetAttribute(&blocks,cudaDevAttrMultiProcessorCount,0));
  auto host=bench::input(blocks*2);std::vector<float> expected(blocks*Threads);
  for(int b=0;b<blocks;++b){float scalar=0,value=std::fma(16*host[2*b]*host[2*b+1],0.0625f,host[2*b+1]);
    for(int i=0;i<Steps*32;++i)scalar=std::fma(scalar,0.875f,value);
    for(int t=0;t<Threads;++t)expected[b*Threads+t]=scalar;}
  bench::DeviceBuffer<float> input(host),output(expected.size());
  bench::compare("wgmma-async-overlap",bench::options(argc,argv),
      [&]{matmul<false><<<blocks,Threads>>>(input.data(),output.data());},
      [&]{matmul<true><<<blocks,Threads>>>(input.data(),output.data());},output,expected,1e-5,1e-5);
}
