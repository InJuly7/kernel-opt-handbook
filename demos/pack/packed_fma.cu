#include "packed_math.cuh"

// Compare two scalar fma instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-fma-bf16";
#else
  const char* id = "packed-fma";
#endif
  return packed_math::run<packed_math::Fma>(id, argc, argv, 0.99609375f, 0.00390625f, 0.0078125f);
}
