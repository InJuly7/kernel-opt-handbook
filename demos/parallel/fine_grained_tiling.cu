#include "gemm.cuh"

int main(int argc, char** argv) {
  return gemm_demo::run<5>("fine-grained-tiling", argc, argv);
}
