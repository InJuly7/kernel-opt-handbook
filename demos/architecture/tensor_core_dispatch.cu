#include "gemm.cuh"

int main(int argc, char** argv) {
  return gemm_demo::run<2>("tensor-core-dispatch", argc, argv);
}
