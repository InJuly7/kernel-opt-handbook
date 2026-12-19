#include "async_pipeline.cuh"

int main(int argc,char** argv) {
  return pipeline_demo::run<1>("smem-double-buffer",argc,argv);
}
