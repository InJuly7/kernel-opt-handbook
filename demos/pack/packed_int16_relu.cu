#include "benchmark.cuh"
#include <cstdint>
#ifndef USE_MAX
#define USE_MAX 0
#endif
constexpr int N=1<<22,Threads=256;
__global__ void baseline(const int16_t* a,const int16_t* b,int16_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;int x=a[i],y=b[i];output[i]=int16_t(max(0,USE_MAX?max(x,y):min(x,y)));
}
__global__ void optimized(const uint32_t* a,const uint32_t* b,uint32_t* output){
  int i=blockIdx.x*blockDim.x+threadIdx.x;uint32_t value;
  if constexpr(USE_MAX)asm volatile("max.relu.s16x2 %0,%1,%2;":"=r"(value):"r"(a[i]),"r"(b[i]));
  else asm volatile("min.relu.s16x2 %0,%1,%2;":"=r"(value):"r"(a[i]),"r"(b[i]));
  output[i]=value;
}
int main(int argc,char** argv){
  std::vector<int16_t> a(N),b(N),expected(N);
  for(int i=0;i<N;++i){a[i]=int16_t(i%4096-2048);b[i]=int16_t(i*3%2048-1024);expected[i]=std::max<int16_t>(0,USE_MAX?std::max(a[i],b[i]):std::min(a[i],b[i]));}
  bench::DeviceBuffer<int16_t> da(a),db(b),output(N);
  bench::compare(USE_MAX?"packed-int16-max-relu":"packed-int16-min-relu",bench::options(argc,argv),
      [&]{baseline<<<N/Threads,Threads>>>(da.data(),db.data(),output.data());},
      [&]{optimized<<<N/2/Threads,Threads>>>(reinterpret_cast<uint32_t*>(da.data()),reinterpret_cast<uint32_t*>(db.data()),reinterpret_cast<uint32_t*>(output.data()));},output,expected);
}
