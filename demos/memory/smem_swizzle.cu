#include "transpose.cuh"

// Equal shared bytes, same accesses, XOR layout folds row into bank index.
int main(int argc, char** argv) {
  return transpose_demo::run<2>("smem-swizzle", argc, argv);
}
