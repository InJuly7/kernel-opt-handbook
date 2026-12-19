#include "packed_math.cuh"

// Compare two scalar add instructions with one pair operation, same data and recurrence.
int main(int argc, char** argv) {
#if PACK_BF16
  const char* id = "packed-add-bf16";
#else
  const char* id = "packed-add";
#endif
  return packed_math::run<packed_math::Add>(id, argc, argv, 0.0078125f, 0.0078125f);
}
