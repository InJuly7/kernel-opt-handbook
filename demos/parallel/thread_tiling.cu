#include "gemm.cuh"

int main(int argc, char** argv) {
  return gemm_demo::run<1>("thread-tiling", argc, argv);
}
