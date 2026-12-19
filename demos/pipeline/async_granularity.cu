#include "async_pipeline.cuh"

int main(int argc,char** argv) {
  return pipeline_demo::run<3>("async-granularity",argc,argv);
}
