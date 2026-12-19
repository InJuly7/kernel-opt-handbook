#include "gemm.cuh"

int main(int argc, char** argv) {
  return gemm_demo::run<6>("warp-swizzle", argc, argv);
}
