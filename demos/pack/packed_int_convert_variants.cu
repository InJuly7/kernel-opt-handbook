#include "benchmark.cuh"
#include <cstdint>
#include <type_traits>
#ifndef PACK_BITS
#define PACK_BITS 8
#endif
#ifndef PACK_UNSIGNED
#define PACK_UNSIGNED 0
#endif
#if PACK_BITS==16
#define BIT_SUFFIX "16"
#elif PACK_BITS==8
#define BIT_SUFFIX "8"
#elif PACK_BITS==4
#define BIT_SUFFIX "4"
#else
#define BIT_SUFFIX "2"
#endif
#if PACK_UNSIGNED
#define PACK_SUFFIX "u" BIT_SUFFIX
#else
#define PACK_SUFFIX "s" BIT_SUFFIX
#endif
constexpr int N=1<<22,Threads=256,Items=32/PACK_BITS;
constexpr uint32_t Mask=(1u<<PACK_BITS)-1;
constexpr int Minimum=PACK_UNSIGNED?0:-(1<<(PACK_BITS-1)),Maximum=PACK_UNSIGNED?int(Mask):(1<<(PACK_BITS-1))-1;
using Lane=std::conditional_t<PACK_BITS==16,uint16_t,uint8_t>;
__host__ __device__ uint32_t scalar(int x){return uint32_t(x<Minimum?Minimum:x>Maximum?Maximum:x)&Mask;}

// Scalar quantization stores narrow values. For sub-byte formats, a second
// conventional pass packs them; cvt.pack combines quantization and packing.
__global__ void convert_baseline(const int* input,Lane* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;output[i]=Lane(scalar(input[i]));
}
__global__ void pack_baseline(const Lane* input,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t value=0;
#pragma unroll
  for(int j=0;j<Items;++j)value|=(uint32_t(input[i*Items+j])&Mask)<<(j*PACK_BITS);
  output[i]=value;
}
__global__ void optimized(const int* input,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t value=0;
  if constexpr(PACK_BITS==16){
    asm volatile("cvt.pack.sat." PACK_SUFFIX ".s32 %0,%1,%2;":"=r"(value):"r"(input[i*Items+1]),"r"(input[i*Items]));
  }else if constexpr(PACK_BITS==2){
    // Two independent half-word chains remove half of the packing dependency depth.
    const int4* vectors=reinterpret_cast<const int4*>(input)+4*i;
    int4 p0=vectors[0],p1=vectors[1],p2=vectors[2],p3=vectors[3];
    int lo_values[]={p0.x,p0.y,p0.z,p0.w,p1.x,p1.y,p1.z,p1.w};
    int hi_values[]={p2.x,p2.y,p2.z,p2.w,p3.x,p3.y,p3.z,p3.w};
    uint32_t low=0,high=0;
#pragma unroll
    for(int j=6;j>=0;j-=2){
      uint32_t l,h;
      asm volatile("cvt.pack.sat." PACK_SUFFIX ".s32.b32 %0,%1,%2,%3;":"=r"(l):"r"(lo_values[j+1]),"r"(lo_values[j]),"r"(low));
      asm volatile("cvt.pack.sat." PACK_SUFFIX ".s32.b32 %0,%1,%2,%3;":"=r"(h):"r"(hi_values[j+1]),"r"(hi_values[j]),"r"(high));
      low=l;high=h;
    }
    value=low|(high<<16);
  }else{
#pragma unroll
    for(int j=Items-2;j>=0;j-=2){
      uint32_t next;
      asm volatile("cvt.pack.sat." PACK_SUFFIX ".s32.b32 %0,%1,%2,%3;":"=r"(next):"r"(input[i*Items+j+1]),"r"(input[i*Items+j]),"r"(value));value=next;
    }
  }
  output[i]=value;
}
int main(int argc,char** argv){
  std::vector<int> host(N);std::vector<uint32_t> expected(N/Items,0);unsigned seed=19;
  for(int i=0;i<N;++i){seed=seed*1664525u+1013904223u;host[i]=int(seed>>8)%(1<<(PACK_BITS+1))-(1<<PACK_BITS);expected[i/Items]|=scalar(host[i])<<((i%Items)*PACK_BITS);}
  std::string id=std::string("packed-int-convert-")+(PACK_UNSIGNED?"u":"s")+std::to_string(PACK_BITS);
  bench::DeviceBuffer<int> input(host);bench::DeviceBuffer<uint32_t> output(expected.size());bench::DeviceBuffer<Lane> temporary(N);
  bench::compare(id.c_str(),bench::options(argc,argv),
      [&]{if constexpr(PACK_BITS>=8)convert_baseline<<<N/Threads,Threads>>>(input.data(),reinterpret_cast<Lane*>(output.data()));
          else{convert_baseline<<<N/Threads,Threads>>>(input.data(),temporary.data());pack_baseline<<<N/Items/Threads,Threads>>>(temporary.data(),output.data());}},
      [&]{optimized<<<N/Items/Threads,Threads>>>(input.data(),output.data());},output,expected);
}
