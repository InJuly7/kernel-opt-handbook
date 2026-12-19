#include "packed_math.cuh"

// Compare two scalar max instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-max-bf16";
#else
  const char* id = "packed-max";
#endif
  return packed_math::run<packed_math::Max>(id, argc, argv, 0, 0.5f);
}
