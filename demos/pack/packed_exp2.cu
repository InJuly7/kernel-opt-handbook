#include "packed_math.cuh"

// Compare two scalar exp2 instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-exp2-bf16";
#else
  const char* id = "packed-exp2";
#endif
  return packed_math::run<packed_math::Exp2>(id, argc, argv, 0, 0, 0, 0.01);
}
