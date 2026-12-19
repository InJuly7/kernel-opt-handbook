#include "packed_math.cuh"

// Compare two scalar abs instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-abs-bf16";
#else
  const char* id = "packed-abs";
#endif
  return packed_math::run<packed_math::Abs>(id, argc, argv, 0, 0);
}
