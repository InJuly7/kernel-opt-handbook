#include "gemm.cuh"

int main(int argc, char** argv) {
  return gemm_demo::run<4>("warp-mma-tiling", argc, argv);
}
