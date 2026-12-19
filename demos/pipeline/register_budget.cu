#include "copy.cuh"
constexpr int Threads=256, Consumers=128, Blocks=512, Values=160;

template<bool Dynamic>
__device__ __forceinline__ void body(const float* input,const float* bias,float* output) {
  __shared__ float shared_bias[Consumers];
  int t=threadIdx.x,base=blockIdx.x*Consumers;
  if(t<128){
    if constexpr(Dynamic)asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
    shared_bias[t]=bias[base+t];
    asm volatile("bar.sync 0,256;":::"memory");
  }else{
    if constexpr(Dynamic)asm volatile("setmaxnreg.inc.sync.aligned.u32 192;":::"memory");
    int i=base+t-128;float v[Values];
#pragma unroll
    for(int j=0;j<Values;++j)v[j]=copy_demo::scalar_load(input+j*Blocks*Consumers+i);
    asm volatile("bar.sync 0,256;":::"memory");
    // The producer supplies the affine multiplier only after all data are live.
    float scale=shared_bias[t-128];
#pragma unroll
    for(int j=0;j<Values;++j)copy_demo::scalar_store(output+j*Blocks*Consumers+i,__fmaf_rn(v[j],scale,0.5f));
  }
}
__global__ __launch_bounds__(256,1) void baseline(const float* input,const float* bias,float* output){body<false>(input,bias,output);}
__global__ __launch_bounds__(256,2) void optimized(const float* input,const float* bias,float* output){body<true>(input,bias,output);}
int main(int argc,char** argv) {
  auto host=bench::input(Blocks*Consumers*Values),bias=bench::input(Blocks*Consumers,7),expected=host;
  for(int j=0;j<Values;++j)for(int i=0;i<Blocks*Consumers;++i)expected[j*Blocks*Consumers+i]=std::fma(host[j*Blocks*Consumers+i],bias[i],0.5f);
  cudaFuncAttributes attr{};CUDA_CHECK(cudaFuncGetAttributes(&attr,optimized));
  if(attr.numRegs<112||attr.numRegs>=192){std::fprintf(stderr,"unsafe initial reg budget %d\n",attr.numRegs);return 2;}
  bench::DeviceBuffer<float> input(host),db(bias),output(expected.size());
  bench::compare("register-budget",bench::options(argc,argv),
      [&]{baseline<<<Blocks,Threads>>>(input.data(),db.data(),output.data());},
      [&]{optimized<<<Blocks,Threads>>>(input.data(),db.data(),output.data());},output,expected);
}
