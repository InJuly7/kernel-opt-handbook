#include "packed_math.cuh"

// Compare two scalar mul instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-mul-bf16";
#else
  const char* id = "packed-mul";
#endif
  return packed_math::run<packed_math::Mul>(id, argc, argv, 0.99609375f, 0.00390625f);
}
