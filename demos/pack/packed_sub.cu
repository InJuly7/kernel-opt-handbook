#include "packed_math.cuh"

// Compare two scalar sub instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-sub-bf16";
#else
  const char* id = "packed-sub";
#endif
  return packed_math::run<packed_math::Sub>(id, argc, argv, 0.0078125f, 0.0078125f);
}
