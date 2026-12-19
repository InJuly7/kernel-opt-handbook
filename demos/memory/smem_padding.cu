#include "transpose.cuh"

// Identical transpose schedule, changing the shared row stride from 32 to 33.
int main(int argc, char** argv) {
  return transpose_demo::run<1>("smem-padding", argc, argv);
}
