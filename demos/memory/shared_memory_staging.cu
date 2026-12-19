#include "transpose.cuh"

// Direct transpose vs a padded shared tile with coalesced load and store.
int main(int argc, char** argv) {
  return transpose_demo::run<0>("shared-memory-staging", argc, argv);
}
