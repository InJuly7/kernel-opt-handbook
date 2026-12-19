#include "precision_reduce.cuh"

// INT8 storage, exact decode and FP32 accumulation, with decoding included.
int main(int argc,char** argv) {
  return precision_reduce::run<int8_t>("quantized-representation",argc,argv);
}
