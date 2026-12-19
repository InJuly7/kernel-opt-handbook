#include "packed_math.cuh"

// Compare two scalar neg instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-neg-bf16";
#else
  const char* id = "packed-neg";
#endif
  return packed_math::run<packed_math::Neg>(id, argc, argv, 0, 0);
}
