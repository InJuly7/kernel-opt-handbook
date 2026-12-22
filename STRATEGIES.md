# Kernel 优化策略清单（LeetCUDA 与 hpc-ops 源码调查）

课程以优化策略为基本单元。每个策略可拥有多个自设计的独立实验，实验尽量对应真实算子中的使用场景，同一个算子可服务多个策略。架构、具体指令、数据类型、操作数位置、缓存策略以及实验形状属于策略或实验的属性。

## 调查范围

- 源码 `/home/song/program/LeetCUDA`，HEAD `8cf84d6182d7a540ad882f525ff511f04068bca6`。读取当前工作树的 Git 跟踪文件，包含已有本地 `song/` 学习内容及 `docs/` 内的源码，保留同名定义的位置差异。
- 扫描 379 个 C/C++、CUDA、PTX 和 Python 源文件，识别 354 个入口定义，涉及 134 个文件。其中 CUDA `__global__` 345 个，HIP `__global__` 1 个，Triton JIT 7 个，PTX `.entry` 1 个。没有未解析的 `__global__` 标记。`kernels/` 309 个，`song/` 38 个，`docs/` 7 个。
- 扫描排除独立第三方子模块、书籍中的示例片段以及 `codex-output/` 临时产物。模板实例、显式构建目标及同名版本都需要在后续实验中具体核验，计数为源码定义数。
- [全量入口清单（TSV）](codex-output/leetCUDA-strategies/kernel_inventory.tsv)、[结构化扫描结果（JSON）](codex-output/leetCUDA-strategies/kernel_inventory.json)、[扫描脚本](codex-output/leetCUDA-strategies/scan.py)。
- 下表为从函数命名、实现及项目内说明归纳的课程分类，代表源码用于进一步分析。实验建议为本 Handbook 的设计方向，性能结论需要实际 profiling 验证。没有把源码中只写了 TODO 的实现计为已实现策略。

## Kernel 命名线索统计

[逐 kernel 命名标签](codex-output/leetCUDA-strategies/kernel_name_signals.tsv) 和 [全部标签计数](codex-output/leetCUDA-strategies/name_signal_counts.tsv) 保留命名依据。同一个实现可出现多个标签。260 个定义命中至少一个命名线索，其余 94 个为普通名称或策略隐藏在模板/辅助函数中的实现，需要阅读源码判断。

| 命名线索 | 定义数 | 典型含义 |
|---|---:|---|
| `f32x4/f16x8/vec4/vectorized` 等 | 121 | 每线程多元素、向量访存候选 |
| `stages/pipeline` | 65 | 多级流水 |
| `mma` | 64 | 矩阵指令路径 |
| `split_q/kv/d` | 45 | 计算分工 |
| `shared/smem/dsmem` | 43 | 共享内存策略 |
| `pack` | 37 | 宽访存、packed ALU、packed convert 候选 |
| `swizzle` | 26 | SMEM / warp / block 映射变换候选 |
| `sliced_k` | 23 | K 维分块 |
| `dbuf` / `tma` | 各 16 | 双缓冲及 TMA 各自的命名线索 |
| `bcf` | 15 | Shared memory bank conflict 优化 |

## 1. 数据搬运与布局

| 策略 ID | 优化机制 | 代表源码或命名 | 自设计实验对应算子 |
|---|---|---|---|
| `coalesced-access` | lane 到地址的映射，提高 warp 访问合并度 | [mat-transpose](../LeetCUDA/kernels/mat-transpose/mat_transpose.cu) `col2row/row2col` | Transpose、Embedding |
| `vectorized-load-store` | 使用 32/64/128-bit 宽 load/store，降低访存指令数 | [elementwise](../LeetCUDA/kernels/elementwise/elementwise.cu) `f32x4/f16x2/f16x8_pack`、[embedding](../LeetCUDA/kernels/embedding/embedding.cu) | Copy、Add、Gather、Reduce |
| `shared-memory-staging` | GMEM 经 SMEM 重排或复用，减少重复访存或改善访存合并 | [mat-transpose](../LeetCUDA/kernels/mat-transpose/mat_transpose.cu) `shared`、[sgemm](../LeetCUDA/kernels/sgemm/sgemm.cu) `sliced_k` | Transpose、GEMM |
| `smem-padding` | 调整 shared memory stride，减少 bank conflict | [mat_trans_swizzle](../LeetCUDA/kernels/swizzle/mat_trans_swizzle.cu) `padding`、`bcf` | Transpose、GEMM |
| `smem-swizzle` | XOR / permuted layout、CuTe Swizzle、TMA swizzle，减少 bank conflict | [hgemm MMA swizzle](../LeetCUDA/kernels/hgemm/mma/swizzle/)、[flash-attn swizzle](../LeetCUDA/kernels/flash-attn/mma/swizzle/) | Transpose、GEMM、Attention |
| `layout-transform` | 按消费指令组织数据，NN/TN、寄存器转置、矩阵 fragment layout | [hgemm TN](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage_tn.cu)、[CuTe transpose](../LeetCUDA/kernels/mat-transpose/mat_transpose_cute.cu) | Transpose、GEMM |
| `block-swizzle` | CTA tile 访问顺序改善 L2 数据复用，另有 diagonal mapping 变体 | [hgemm block swizzle](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu)、[mat-transpose](../LeetCUDA/kernels/mat-transpose/mat_transpose.cu) `diagonal2d` | GEMM、Transpose |
| `cache-policy` | 对比访问流重用时的缓存策略，包括 cp.async.ca/cg | [flash-attn](../LeetCUDA/kernels/flash-attn/README.md)、[hgemm async](../LeetCUDA/kernels/hgemm/naive/hgemm_async.cu) | Copy、GEMM |
| `smem-storage-reuse` | 根据数据生命周期共享 SMEM，降低每 CTA 资源占用 | [flash-attn share qkv](../LeetCUDA/kernels/flash-attn/mma/basic/flash_attn_mma_share_qkv.cu) `shared_kv/shared_qkv` | Attention、GEMM epilogue |
| `collective-store` | Warp shuffle 或 SMEM staging 重排输出，合并相邻写回 | [hgemm stage](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu)、[flash-attn Os2g](../LeetCUDA/kernels/flash-attn/mma/others/flash_attn_mma_share_qkv_Os2g.cu)、[transpose merge_write](../LeetCUDA/kernels/mat-transpose/mat_transpose.cu) | GEMM、Transpose、Attention |
| `vector-tail-predication` | 内部对齐路径使用宽访存，边界使用掩码或标量路径 | [elementwise](../LeetCUDA/kernels/elementwise/elementwise.cu) `f32x4`、[predicated_copy](../LeetCUDA/song/cute/cute_predication.cu) | 任意非整 tile 的逐元素算子 |

## 2. 指令与数值计算

| 策略 ID | 优化机制 | 代表源码或命名 | 自设计实验对应算子 |
|---|---|---|---|
| `packed-arithmetic` | 在一个 ALU 指令中计算多个低精度元素 | [Add](../LeetCUDA/kernels/elementwise/elementwise.cu) `__hadd2`、[ReLU](../LeetCUDA/kernels/relu/relu.cu) `__hmax2`、[Dot](../LeetCUDA/kernels/dot-product/dot_product.cu) `__hmul2` | 每种可 pack 运算独立实验，见后文 |
| `packed-convert` | 同一次转换生成打包值，减少转换/合并指令 | [RMSNorm](../LeetCUDA/kernels/rms-norm/rms_norm.cu) `__float22half2_rn`、[FP4 GEMM](../LeetCUDA/kernels/interview/fp4_gemm.cuh) `cvt...e2m1x2` | Cast、Quantize、GEMM epilogue |
| `packed-predicate` | warp ballot、位掩码批量写入，降低 store/atomic | [NMS](../LeetCUDA/kernels/nms/nms.cu) `nms_iou_mask_kernel` | Mask 生成、NMS |
| `fused-arithmetic` | 使用 FMA 等融合运算减少发射次数及中间值 | [layer-norm](../LeetCUDA/kernels/layer-norm/layer_norm.cu) `__hfma`、[hgemm](../LeetCUDA/kernels/hgemm/naive/hgemm.cu) | Affine、AXPY、GEMM |
| `loop-unroll` | 减少 loop 控制指令，增加编译器调度空间 | [elementwise](../LeetCUDA/kernels/elementwise/elementwise.cu) `#pragma unroll`、[hgemm](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu) | Add、Reduce、GEMM |
| `instruction-level-parallelism` | 独立 accumulator、多个元素或多个 fragment，减少单条依赖链的暴露延迟 | [hgemm](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma.cu) `mma2x4_warp4x4`、[dot-product](../LeetCUDA/kernels/dot-product/dot_product.cu) | 多累加器 Dot、GEMM |
| `register-reuse` | 缩短寄存器生命周期、复用 fragment，改善 occupancy 或减少 spill | [flash-attn rr](../LeetCUDA/kernels/flash-attn/mma/others/flash_attn_mma_share_qkv_F32F16F16F32_rr.cu) `rr` | Attention、GEMM epilogue |
| `index-simplification` | 调整线程映射/索引表达，减少整数除法、取模等地址计算 | [RoPE](../LeetCUDA/kernels/rope/rope.cu) `f32/f32_v2` | RoPE、Transpose |
| `special-function` | exp2/log2 常量折叠、快速数学实现，平衡吞吐和精度 | [FFPA attention](../LeetCUDA/kernels/interview/ffpa_attn.cuh)、[softmax](../LeetCUDA/kernels/softmax/softmax.cu) | Exp、Sigmoid、GELU、Softmax |
| `mixed-precision` | 输入与累加精度选择、转换位置，平衡吞吐和数值误差 | [Reduce](../LeetCUDA/kernels/reduce/block_all_reduce.cu) `f16_f16/f16_f32`、FA `acc_f32` | Dot、Reduce、Norm、GEMM |
| `quantized-representation` | FP8/FP4/INT8 低位宽表示，per-row/per-block scale 与打包布局 | [fp8_gemm](../LeetCUDA/kernels/interview/fp8_gemm.cuh)、[fp4_gemm](../LeetCUDA/kernels/interview/fp4_gemm.cuh) | Quantize、Dequantize、GEMM |

## 3. 并行分工与计算重用

| 策略 ID | 优化机制 | 代表源码或命名 | 自设计实验对应算子 |
|---|---|---|---|
| `thread-coarsening` | 每线程多元素/多输出，复用索引及输入，增加 ILP | [embedding](../LeetCUDA/kernels/embedding/embedding.cu) `f32x4/f16x8`、[histogram](../LeetCUDA/kernels/histogram/histogram.cu) `i32x4` | Copy、Embedding、Histogram |
| `cta-tiling` | CTA tile 控制数据复用、并发和 SMEM 用量 | [SGEMM](../LeetCUDA/kernels/sgemm/sgemm.cu) `sliced_k`、[HGEMM](../LeetCUDA/kernels/hgemm/README.md) | GEMM |
| `thread-tiling` | 每线程负责多个矩阵输出，在寄存器中复用 A/B | [SGEMM](../LeetCUDA/kernels/sgemm/sgemm.cu) `t_8x8`、[HGEMM](../LeetCUDA/kernels/hgemm/naive/hgemm.cu) | GEMM |
| `warp-mma-tiling` | 多 warp、多 MMA fragment 的分配和 tile 形状 | [HGEMM](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma.cu) `mma2x4_warp4x4` | GEMM、Attention |
| `warp-swizzle` | 调整同一 warp 中 MMA 工作/遍历顺序和 operand 复用 | [hgemm stage](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu) | GEMM |
| `warp-reduction` | 用 shuffle 在 warp 内合并部分结果，减少 SMEM 与同步 | [Reduce](../LeetCUDA/kernels/reduce/block_all_reduce.cu) `warp_reduce_sum` | Sum、Max、Dot、Softmax |
| `hierarchical-reduction` | thread → warp → CTA → global 分层归约，控制 atomic 数量 | [Reduce](../LeetCUDA/kernels/reduce/block_all_reduce.cu) `block_all_reduce_sum` | Reduce、Dot |
| `subwarp-mapping` | 用 16/32 lane 或每 warp 多行分工，针对短行优化并行利用率 | [SGEMV](../LeetCUDA/kernels/sgemv/sgemv.cu) `k16/k32/k128` | GEMV、短行 Reduce |
| `work-partition` | Split Q/KV/D 等分工，控制跨 warp 通信、局部性及资源需求 | [flash-attn split KV](../LeetCUDA/kernels/flash-attn/mma/basic/flash_attn_mma_split_kv.cu)、[split Q](../LeetCUDA/kernels/flash-attn/mma/basic/flash_attn_mma_split_q.cu)、[FFPA Split-D](../LeetCUDA/kernels/interview/ffpa_attn.cuh) | Attention、GEMV |
| `fine-grained-tiling` | 缩小局部 tile 和中间数据生命周期，适配大 head dimension | [flash-attn tiling QK](../LeetCUDA/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qk.cu)、[QKV](../LeetCUDA/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qkv.cu) | Attention |
| `online-reduction` | 在线 max/sum/rescale，减少中间结果及数据遍历 | [Softmax](../LeetCUDA/kernels/softmax/softmax.cu) `online_safe_softmax`、[Attention](../LeetCUDA/kernels/interview/flash_attn.cuh) | Softmax、Attention |
| `kernel-fusion` | 将可复用的中间结果留在片上，避免局部算子切分后的 GMEM 往返 | [Triton fused softmax](../LeetCUDA/kernels/openai-triton/fused-softmax/triton_fused_softmax.py)、[fused LayerNorm](../LeetCUDA/kernels/openai-triton/layer-norm/triton_layer_norm.py)、[fused LoRA quantization](../LeetCUDA/docs/readthedocs/sources/cache-dit/csrc/kernels/svdq/cute/fp4/quantize/quantize_impl.cuh) | Softmax、Norm、Attention、Quantize |
| `atomic-contention` | 通过局部归约和输出重构降低合并冲突和全局 atomics | [Reduce](../LeetCUDA/kernels/reduce/block_all_reduce.cu)、[NMS](../LeetCUDA/kernels/nms/nms.cu)、[Histogram](../LeetCUDA/kernels/histogram/histogram.cu)（原子竞争基线） | Histogram、Reduce、NMS |

说明：GEMM `sliced_k` 的证据是 CTA 内沿 K 迭代的分块。跨 CTA Split-K 和后续归约可以作为延伸实验，需要补充实际案例。

## 4. 流水线、同步与调度

| 策略 ID | 优化机制 | 代表源码或命名 | 自设计实验对应算子 |
|---|---|---|---|
| `software-prefetch` | 提前发出 GMEM→寄存器、SMEM→寄存器加载，覆盖后续等待 | [song FA2 prefetch](../LeetCUDA/song/flash-attn-v2/fa2_share_qkv_prefetch.cu)、[flash-attn 说明](../LeetCUDA/kernels/flash-attn/README.md) | Copy+Compute、GEMM、Attention |
| `smem-double-buffer` | 双 SMEM buffer 交替使用，实现搬运与计算重叠并减少同步 | [SGEMM](../LeetCUDA/kernels/sgemm/sgemm.cu) `dbuf`、[HGEMM](../LeetCUDA/kernels/hgemm/naive/hgemm.cu) | GEMM |
| `register-double-buffer` | 双寄存器 fragment 交替装载和计算 | [hgemm stage](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu) `warp4x4x2` | GEMM |
| `async-copy` | Ampere cp.async GMEM→SMEM，消除显式中间寄存器并允许异步搬运 | [SGEMM async](../LeetCUDA/kernels/sgemm/sgemm_async.cu)、[HGEMM async](../LeetCUDA/kernels/hgemm/naive/hgemm_async.cu) | Tile Copy、GEMM |
| `multistage-pipeline` | 共享内存多 stage 环形缓冲、prologue/mainloop/epilogue | [HGEMM stages](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu)、[song pipeline](../LeetCUDA/song/hopper_SM90/41_pipeline_tma_async.cu) | GEMM、Attention |
| `async-granularity` | cp.async commit/wait group、mbarrier transaction、分阶段等待 | [Hopper mbarrier](../LeetCUDA/song/hopper_SM90/30_mbarrier_phase.cu)、[pipeline tail](../LeetCUDA/song/hopper_SM90/42_pipeline_tail.cu) | Async Copy、流水线 |
| `warp-specialization` | producer/consumer warp 或 warpgroup 角色分工，降低发射资源争用 | [SM8x WS HGEMM](../LeetCUDA/kernels/ws-hgemm/naive_ws_hgemm_sm8x.cu)、[WGMMA TMA WS](../LeetCUDA/kernels/hgemm/wgmma/hgemm_wgmma_fp32acc_stages_tn.cu) | GEMM、Attention |
| `selective-synchronization` | Warp/CTA/named barrier 的范围和等待时机，控制不必要的同步 | [named barrier](../LeetCUDA/song/hopper_SM90/28_named_barrier.cu)、[FA TMA WS](../LeetCUDA/kernels/interview/flash_attn.cuh) | Producer/Consumer、双缓冲 |
| `register-budget` | Hopper `setmaxnreg` 等 warpgroup 动态寄存器预算分配 | [Hopper setmaxnreg](../LeetCUDA/song/hopper_SM90/39_setmaxnreg.cu)、[WGMMA HGEMM](../LeetCUDA/kernels/hgemm/wgmma/hgemm_wgmma_fp32acc_stages_tn.cu) | Warp-specialized GEMM |
| `persistent-scheduling` | CTA 长寿命、连续工作项或保持中间状态，研究调度和负载均衡 | [Attention persist-D](../LeetCUDA/kernels/interview/flash_attn.cuh) 是 D 方向持久状态案例，通用 CTA 持久调度需补充源码 | GEMM tile scheduler、长短序列任务 |

## 5. 架构专用计算与数据搬运

| 策略 ID | 优化机制 | 代表源码或命名 | 自设计实验对应算子 |
|---|---|---|---|
| `tensor-core-dispatch` | SIMT → WMMA/MMA/WGMMA 计算路径，保持数学目标、约束运算精度 | [HGEMM WMMA](../LeetCUDA/kernels/hgemm/wmma/hgemm_wmma.cu)、[MMA](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma.cu)、[WGMMA](../LeetCUDA/kernels/hgemm/wgmma/hgemm_wgmma_fp32acc_stages_tn.cu)、[HGEMV](../LeetCUDA/kernels/hgemv/hgemv_cute.cu) | GEMM、GEMV |
| `matrix-fragment-load` | SMEM→寄存器 fragment 使用 ldmatrix x1/x2/x4/trans，匹配 MMA 需求 | [hgemm MMA stage](../LeetCUDA/kernels/hgemm/mma/basic/hgemm_mma_stage.cu) `dsmem_x4`、[TN x2](../LeetCUDA/kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle_x2.cu) / [x4](../LeetCUDA/kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle_x4.cu) | Fragment Load、GEMM |
| `tma-load` | Hopper bulk tensor 搬运，地址生成/搬运交由硬件，降低线程参与成本 | [Hopper TMA load](../LeetCUDA/song/hopper_SM90/32_tma_load.cu)、[WGMMA TMA WS](../LeetCUDA/kernels/hgemm/wgmma/hgemm_wgmma_fp32acc_stages_tn.cu) | Tile Copy、GEMM、Attention |
| `tma-store` | SMEM→GMEM bulk tensor 写回，研究 stmatrix staging、批次与同步 | [Hopper TMA store](../LeetCUDA/song/hopper_SM90/38_tma_store.cu)、[FFPA TMA epilogue](../LeetCUDA/kernels/interview/ffpa_attn.cuh) | GEMM/Attention epilogue |
| `wgmma-operand-placement` | 比较 SS（双方 SMEM）与 RS（A 寄存器、B SMEM），研究寄存器压力和搬运依赖 | [WGMMA SS](../LeetCUDA/song/hopper_SM90/34_wgmma_ss.cu)、[RS](../LeetCUDA/song/hopper_SM90/35_wgmma_rs.cu) | GEMM、Attention |
| `wgmma-async-overlap` | 延迟 wait、管理异步 group、保护 SMEM lifetime，重叠 tensor core 与其他计算 | [async_groups](../LeetCUDA/song/hopper_SM90/36_wgmma_async_groups.cu)、[smem lifetime](../LeetCUDA/song/hopper_SM90/37_wgmma_smem_lifetime.cu)、[FA3](../LeetCUDA/kernels/interview/flash_attn.cuh) | GEMM、FA3 |
| `block-scaled-mma` | 使用块缩放的低精度矩阵指令，scale 布局及数据重用 | [FP4 GEMM](../LeetCUDA/kernels/interview/fp4_gemm.cuh) `SM120_16x8x64` | FP4 GEMM，SM120 需对应硬件验证 |

## Pack 策略细化

名字中含 `pack` 的 kernel 有 37 个定义，含同名重复。源码显示：

- `elementwise_add_f16x8_pack_kernel` 同时使用 128-bit 访存和 `__hadd2`；`relu_f16x8_pack_kernel` 使用 128-bit 访存和 `__hmax2`；`dot_prod_f16x8_pack_f32_kernel` 使用 128-bit 访存和 `__hmul2`。
- `embedding_f32x4_pack_kernel` / `embedding_f16x8_pack_kernel` 主要是宽复制；`rope_f32x4_pack_kernel` 通过 `float4` 搬运，三角函数和乘加仍采用标量表达式。
- `layer_norm_f16x8_pack_f16_kernel` 的 packed `fma/sub/mul` 目前写在 TODO 中；真实代码使用标量 `__hfma`。`rms_norm_f16x8_pack_f32_kernel` 有 `__float22half2_rn` 转换。
- FP16/BF16/FP8/INT8 Reduce 的 `x8/x16_pack` 利用 128-bit 数据搬运，计算类型和最终累加类型独立变化。
- `nms_iou_mask_kernel` 使用 `__ballot_sync` 将 32 个判断合为一个掩码写出。这是 bit packing 的场景。

### 应覆盖的 packed 操作清单（CUDA 12.8 / PTX 8.7）

每一行可以拆成一个或多个独立实验。操作名按 PTX 指令家族记录，具体 dtype、修饰符和对应最小架构须在实现时通过官方 ISA Target Notes、编译和 SASS 验证。下面包含 LeetCUDA 未覆盖的候选，以补齐相应指令家族。当前实验结果见 [H20 实测结果](results/SUMMARY.md)。

| 策略子项 | 指令/操作 | 对应实际算子设计 |
|---|---|---|
| packed-load-store | `ld/st` 向量宽度，32/64/128 bit，不同元素大小及对齐、尾部 | Copy、Embedding、Add、Reduce |
| packed-add | `add.f16x2`、`add.bf16x2`；FP16 已有 `__hadd2` | Add、Residual Add |
| packed-sub | `sub.f16x2`、`sub.bf16x2` | Sub、Norm 中心化 |
| packed-mul | `mul.f16x2`、`mul.bf16x2`；FP16 已有 `__hmul2` | Mul、Dot、RMSNorm |
| packed-fma | `fma.f16x2`、`fma.bf16x2`，含合法的 sat、ReLU、Hopper `.oob` 变体 | AXPY、LayerNorm affine、GEMM epilogue |
| packed-neg | `neg.f16x2`、`neg.bf16x2` | RoPE、Sigmoid |
| packed-abs | `abs.f16x2`、`abs.bf16x2` | Abs、Quantization amax |
| packed-min | `min.f16x2`、`min.bf16x2`，合法 NaN 和 `.xorsign.abs` 语义变体 | Clip、HardSwish |
| packed-max | `max.f16x2`、`max.bf16x2`，合法 NaN 和 `.xorsign.abs` 语义变体；FP16 已有 `__hmax2` | ReLU、Clip、Quantization |
| packed-tanh | `tanh.approx.f16x2`、`tanh.approx.bf16x2` | GELU、Tanh |
| packed-exp2 | `ex2.approx.f16x2`、`ex2.approx.ftz.bf16x2` | Softmax、Sigmoid |
| packed-comparison | `set`、`setp` 的 f16x2/bf16x2 形式，关系、NaN、predicate/mask 表示 | Compare、HardShrink、Mask |
| packed-fp-convert | `cvt` 打包 FP16、BF16、FP8 对（E4M3/E5M2，SM89+），FP32/FP16x2 转入以及 FP16x2 转出 | Cast、FP8 Quantize、Dequantize |
| packed-int-convert | `cvt.pack.sat`：s/u16、s/u8、s/u4、s/u2，按 ISA 支持目标编译 | INT8/INT4 Quantize、Clip |
| packed-int16-native | `add/min/max.{s16x2,u16x2}`，其中 signed min/max 支持合法的 `.relu` 修饰（SM90+） | INT16 Add、Clamp、ReLU、Mask |
| packed-int-simd | `vadd2/4`、`vsub2/4`、`vavrg2/4`、`vabsdiff2/4`、`vmin2/4`、`vmax2/4`、`vset2/4` | 整数 Add、Clip、距离、比较 |
| packed-int-dot | `dp4a`、`dp2a` 整数点积 | INT8 Dot、量化 GEMV |
| packed-data-movement | `mov` 打包/拆包、`prmt` 字节重排、位运算、warp shuffle 复用 | Mask、低精度布局转换、Shuffle |
| packed-atomic | `atom/red.add.noftz.f16x2`（SM60+）与 BF16x2（SM90+），以及 Hopper `atom/red` 的合法向量形式；逐元素原子语义 | Histogram、Scatter Add |
| packed-math-api | half2/bfloat162 的 div、ceil、floor、trunc、rint、rcp、sqrt、rsqrt、exp/log/sin/cos 等 API | Norm、Activation、RoPE；检查是否真正生成硬件 packed 指令 |
| packed-fp32-arithmetic | `add/sub/mul/fma.f32x2`（SM100+） | FP32 Add、Mul、AXPY；Blackwell 实验 |
| packed-low-fp-extension | FP4 E2M1、FP6 E2M3/E3M2、UE8M0x2 scale 转换（SM100a/101a/120a）；SM100a `.rs` 随机舍入的 FP4/FP6/FP8 x4 转换 | Block-scaled Quantize 和 GEMM；列出精确架构，单独验证 |

官方依据：[PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html)，包括半精度算术与比较、数据移动/转换、integer SIMD video、dp4a/dp2a；[CUDA Math 12.8 Half2 算术](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html) 和 [Half2 数学 API](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html)。架构差异已经从官方 PTX 的 Target ISA Notes 核对出以下典型例子：

| 指令家族 | FP16x2 | BF16x2 |
|---|---|---|
| add、sub、mul | SM53+ | SM90+ |
| fma（基本形式） | SM53+ | SM80+ |
| fma.relu | SM80+ | SM80+ |
| fma.oob | SM90+ | SM90+ |
| neg、abs | SM53+ | SM80+ |
| min、max | SM80+ | SM80+ |
| min/max.xorsign.abs | SM86+ | SM86+ |
| tanh、ex2 | SM75+ | SM90+ |
| set、setp | SM53+ | SM90+ |

Hopper 新增的 `add/min/max.{s16x2,u16x2}` 尤其值得单独实验。Blackwell 的 `add/sub/mul/fma.f32x2` 在 PTX 8.6 引入，目标要求 SM100+。这些是 PTX 的目标支持范围，同名 CUDA API、PTX packed 指令和实际 SASS 的执行形态及指令数量需要逐个确认。

### 建议实验对照

以 Add 或 ReLU 为例，数据类型、输入大小、线程工作量、launch 配置保持一致，分别验证：

1. 每线程两个标量读取、两个标量计算、两个标量写入。
2. 宽读取及写入、两个标量计算，验证 memory packing。
3. 相同宽度读取和写入、一次 packed arithmetic，验证 compute packing。
4. 独立改变为每线程 8 元素和 128-bit 访存，观察 thread coarsening 和更宽访存影响。

所有模式使用相同输入和结果检查，覆盖对齐、非整 tile 和非理想访存场景。记录 PTX/SASS diff、动态执行指令、相关流水线及 stall、吞吐、正常执行耗时。通过 SASS 核实编译器没有把对照组自动合并为相同实现。

## 后续课程设计边界

初期 Hopper H20 实验可以使用兼容的 Ampere 原语和 Hopper 新特性。同一策略的 ISA 变体共享分类，但每个实验注明精确编译目标、硬件验证设备、输入数据类型和先修知识。LeetCUDA 之外的策略如跨 CTA Split-K、TMA multicast、cluster/DSM、通用 persistent CTA scheduler 等仍需从 FA3、DeepGEMM 等实际源码补充证据。本文记录最初的策略调查和实验设计依据。独立 demo、迭代预测与硬件证据见 [课程目录](LEARNING_ORDER.md) 和 [实测报告](results/SUMMARY.md)。

## Tencent/hpc-ops 补充策略（H20）

固定主线版本 [9d3e7caf2cb1](https://github.com/Tencent/hpc-ops/tree/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f)。逐项查阅项目自身 93 个 CUDA 入口和 86 个 PR（含未合并方案）。现有策略直接映射回稳定 ID；有独立机制或值得验证的硬件指令变体才扩展课程。架构专属 SM100/SM120 代码只记录在调查中，本轮新增目标均为 SM90/SM90a。

- [调查概要与新策略结果](surveys/hpc-ops/README.md) · [逐 kernel 策略映射](surveys/hpc-ops/KERNELS.md) · [PR 迭代审查](surveys/hpc-ops/PULL_REQUESTS.md)

| 策略 ID / 自设计实验 | 新增机制 | 源码 / PR 证据 |
|---|---|---|
| [`runtime-task-balancing`](kernels/parallel/runtime_task_balancing.cu) | 把不等长请求的等粒度 tile 重新均匀分配给 CTA，缩短长尾 | [assign_attention_decode_task_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/decode/sm90/assign_task.cu#L42-L329)、[#73](https://github.com/Tencent/hpc-ops/pull/73) |
| [`sparse-tile-elision`](kernels/parallel/sparse_tile_elision.cu) | 利用块级掩码直接跳过无效 tile 的全部读和算 | [attention_with_kvcache_blocksparse_qpertoken_perhead_kvpertensor_prefill_fp8_warp_specialization_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/prefill/sm90/kernels.cuh#L1981-L2555)、[#50](https://github.com/Tencent/hpc-ops/pull/50) |
| [`indirect-tile-load`](kernels/memory/indirect_tile_load.cu) | 消费者按 routing/page 索引直接加载原始 tile，省去物化 Gather | [smallm_attention_decode_bf16_dynamic_splitk_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/decode/sm90/dynamic/smallm_bf16_dim128_dynamic_splitk_kernels.cuh#L30-L332)、[#50](https://github.com/Tencent/hpc-ops/pull/50) |
| [`contiguous-range-reservation`](kernels/parallel/contiguous_range_reservation.cu) | CTA 私有计数、批量全局预留连续位置，再分配各 token 唯一 slot | [gather_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/fuse_moe/sm90/count_and_gather.cu#L175-L351)、[#49](https://github.com/Tencent/hpc-ops/pull/49) |
| [`last-cta-finalization`](kernels/parallel/last_cta_finalization.cu) | 最后完成的 CTA 通过发布 partial 与原子计数无自旋地归并结果 | [fused_sampler_temperature_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/sampler/fused_sampler_temperature.cu#L84-L326)、[#93](https://github.com/Tencent/hpc-ops/pull/93) |
| [`runtime-grid-trimming`](kernels/pipeline/runtime_grid_trimming.cu) | 利用主机已有的实际任务数缩减最大 grid 并补写 unused sentinel | [build_indices_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/fuse_moe/sm90/cp_async/count.cu#L113-L230)、[#56](https://github.com/Tencent/hpc-ops/pull/56) |
| [`programmatic-dependent-launch`](kernels/pipeline/programmatic_dependent_launch.cu) | SM90 PDL 允许后续 kernel 提前执行独立阶段，在消费数据前等待依赖完成 | [act_mul_and_quant_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/activation/activation.cu#L20-L74)、[#103](https://github.com/Tencent/hpc-ops/pull/103) |
| [`parallel-prefix-lookup`](kernels/parallel/parallel_prefix_lookup.cu) | CTA 并行检查多个不相交 prefix 区间，为多行查找请求 ID 和位置 | [assign_attention_decode_task_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/decode/sm90/assign_task.cu#L42-L329)、[#62](https://github.com/Tencent/hpc-ops/pull/62) |
| [`cluster-distributed-reduction`](kernels/architecture/cluster_distributed_reduction.cu) | SM90 thread-block cluster 通过 DSMEM 访问同簇 CTA 的 partial 并同步生命周期 | [rmsNormLamport](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/allreduce/fuse_allreduce_rmsnorm_low_latency.cu#L144-L298)、[#107](https://github.com/Tencent/hpc-ops/pull/107) |
| [`compensated-bf16-gemm`](kernels/architecture/compensated_bf16_gemm.cu) | 拆分FP32权重为高BF16和缩放残差BF16，双Tensor Core乘积合并保持高精度 | [gemm_bf16xfp32_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/gemm/sm90/gemm.cu#L87-L407)、[#103](https://github.com/Tencent/hpc-ops/pull/103) |
| [`device-tma-descriptor`](kernels/architecture/device_tma_descriptor.cu) | 用GPU驻留形状和指针修改 TMA descriptor 的地址/维度并执行 proxy fence | [update_batched_tma](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/prefill/sm90/kernels.cuh#L97-L168)、[#117](https://github.com/Tencent/hpc-ops/pull/117) |
| [`sample-verified-topk`](kernels/parallel/sample_verified_topk.cu) | 采样预判阈值，扫描验证候选足够且容量允许，再精确选择，失败回退 | [topk_filtered_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/topk/topk_filtered.cu#L277-L859)、[#93](https://github.com/Tencent/hpc-ops/pull/93) |
| [`hierarchical-topk-merge`](kernels/parallel/hierarchical_topk_merge.cu) | 分段独立选取本地Top-K，合并至有界候选集后全局精确选取 | [fused_scan_topk_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/sampler/fused_sampler.cu#L162-L289)、[#51](https://github.com/Tencent/hpc-ops/pull/51) |
| [`radix-histogram-select`](kernels/parallel/radix_histogram_select.cu) | 按key高位至低位逐级缩小边界桶，精确求第K大阈值并收集候选 | [stem_tpd_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/stem/sm90/stem_kernels.cuh#L1134-L1240)、[#107](https://github.com/Tencent/hpc-ops/pull/107) |
| [`gumbel-max-sampling`](kernels/instruction/gumbel_max_sampling.cu) | 对 logits 加同一Gumbel噪声后argmax，利用单调性消去softmax归一化 | [stage2_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/sampler/fused_sampler.cu#L297-L580)、[#51](https://github.com/Tencent/hpc-ops/pull/51) |
| [`vectorized-philox-rng`](kernels/instruction/vectorized_philox_rng.cu) | 以 Philox4x32 的四元素天然步长一次生成4个均匀随机数 | [stage2_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/sampler/fused_sampler.cu#L297-L580)、[#51](https://github.com/Tencent/hpc-ops/pull/51) |
| [`packed-fp4-software-decode`](kernels/pack/packed_fp4_software_decode.cu) | SM90 用字节LUT和PRMT把E2M1 packed权重直接转为E4M3，避免逐元素浮点转换 | [#108](https://github.com/Tencent/hpc-ops/pull/108) |
| [`grid-constant-parameters`](kernels/architecture/grid_constant_parameters.cu) | __grid_constant__ 让按地址访问的大型只读 kernel 参数留在 grid 参数内存 | [smallm_attention_decode_bf16_dynamic_splitk_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/decode/sm90/dynamic/smallm_bf16_dim128_dynamic_splitk_kernels.cuh#L30-L332) |
| [`parallel-prefix-scan`](kernels/parallel/parallel_prefix_scan.cu) | 并行 exclusive scan 将计数变为每组唯一连续 offset | [attention_with_kvcache_blocksparse_qpertoken_perhead_kvpertensor_prefill_fp8_warp_specialization_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/attention/prefill/sm90/kernels.cuh#L1981-L2555)、[#51](https://github.com/Tencent/hpc-ops/pull/51) |
| [`warp-integer-reduction`](kernels/parallel/warp_integer_reduction.cu) | SM80+原生整数warp redux 指令对比 shuffle 加法树 | [topk_filtered_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/topk/topk_filtered.cu#L277-L859)、[#93](https://github.com/Tencent/hpc-ops/pull/93) |
| [`warp-ballot-rank`](kernels/parallel/warp_ballot_rank.cu) | 对小候选集合按目标key广播，用warp ballot及popcount直接算精确排名 | [topk_filtered_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/topk/topk_filtered.cu#L277-L859)、[#93](https://github.com/Tencent/hpc-ops/pull/93) |
| [`scale-hoisting`](kernels/instruction/scale_hoisting.cu) | 将归约组内不变的量化scale移到部分点积之后，减少逐元素缩放 | [gemm_bf16xfp32_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/gemm/sm90/gemm.cu#L87-L407)、[#47](https://github.com/Tencent/hpc-ops/pull/47) |
| [`nvlink-multimem-reduce`](kernels/architecture/nvlink_multimem_reduce.cu)（需 8 GPU） | 通过CUDA multicast地址与multimem.ld_reduce在NVSwitch内聚合多个设备的packed BF16数据 | [fused_allreduce_rmsnorm_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/allreduce/fuse_allreduce_rmsnorm_high_throughput.cu#L17-L100)、[#48](https://github.com/Tencent/hpc-ops/pull/48) |
| [`nvlink-two-shot-allreduce`](kernels/architecture/nvlink_two_shot_allreduce.cu)（需 4 GPU） | 先reduce-scatter再all-gather，降低多rank重复远程读取和加法 | [fused_allreduce_rmsnorm_kernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/allreduce/fuse_allreduce_rmsnorm_high_throughput.cu#L17-L100)、[#48](https://github.com/Tencent/hpc-ops/pull/48) |
| [`lamport-data-readiness`](kernels/architecture/lamport_data_readiness.cu)（需 2 GPU） | 在32位payload内保留负零就绪哨兵，跨peer release/acquire发布和消费数据，省独立flag，消费后重置以安全复用 | [twoshotAllreduceKernel](https://github.com/Tencent/hpc-ops/blob/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f/src/allreduce/fuse_allreduce_rmsnorm_low_latency.cu#L18-L141)、[#48](https://github.com/Tencent/hpc-ops/pull/48) |
| [`peer-indexed-load`](kernels/memory/peer_indexed_load.cu)（需 2 GPU） | MoE消费方按route索引直接读远端peer的向量tile，减少本地物化中转 | [#89](https://github.com/Tencent/hpc-ops/pull/89) |

多卡策略要求可见 GPU 数及 NVLink/NVSwitch 拓扑。`song-ncu` 当前仅可见 1 张 H20，4 个多卡实验已编译，正确性与收益等待实际双卡/四卡环境。设备端 TMA descriptor、PDL、cluster DSMEM 等单卡 SM90 机制已独立验证。

## DeepGEMM 扩展策略

[源代码及 PR 调查](surveys/deepgemm/README.md) 按机制复用已有课程，新增下列独立实验。SM100/TMEM 专属机制记录在源代码调查中。

| 实验 | 机制 | 源码 / PR 依据 |
|---|---|---|
| [`tma-reduce-add`](kernels/architecture/tma_reduce_add.cu) | TMA tensor reduce-add 将共享内存 partial tile 批量累加到GMEM | [sm100_bmn_bnk_mn_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bmk_bnk_mn.cuh#L20-L269), [sm90_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L38-L395), [#95](https://github.com/deepseek-ai/DeepGEMM/pull/95), [#298](https://github.com/deepseek-ai/DeepGEMM/pull/298) |
| [`matrix-fragment-store`](kernels/architecture/matrix_fragment_store.cu) | stmatrix.x4.trans 将线程寄存器矩阵 fragment 直接重排写入SMEM | [sm90_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L38-L395), [sm90_fp8_gemm_1d2d_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L47-L448) |
| [`symmetric-tile-pruning`](kernels/parallel/symmetric_tile_pruning.cu) | 利用 Gram/SYRK 对称性只计算半个矩阵tile，再镜像写回完整输出 | [bf16_newton_schulz_polynomial_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_newton_schulz.cuh#L245-L287), [sm100_bf16_newton_schulz_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_newton_schulz.cuh#L290-L711), [#527](https://github.com/deepseek-ai/DeepGEMM/pull/527) |
| [`wave-aware-tiling`](kernels/parallel/wave_aware_tiling.cu) | 依据SM驻留容量和完整/尾wave效率选择tile工作量 | [sm100_bf16_gemm_nt_with_swiglu_n5632_k1024_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_gemm_nt_with_swiglu_n5632_k1024.cuh#L110-L883), [sm100_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh#L36-L432), [#44](https://github.com/deepseek-ai/DeepGEMM/pull/44), [#47](https://github.com/deepseek-ai/DeepGEMM/pull/47), [#74](https://github.com/deepseek-ai/DeepGEMM/pull/74) |
| [`full-rate-relu`](kernels/instruction/full_rate_relu.cu) | 有限范围FP32用 x+abs(x) 实现2×ReLU，将0.5并入输出scale以使用FADD指令 | [#452](https://github.com/deepseek-ai/DeepGEMM/pull/452) |
| [`power-of-two-scale-selection`](kernels/instruction/power_of_two_scale_selection.cu) | 提取浮点指数并通过mantissa整数进位精确计算E4M3/E2M1的power-of-two量化scale | [sm100_fp8_fp4_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L57-L1627), [transpose_and_pack_fp32_into_ue8m0](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/smxx_layout.cuh#L78-L191), [#337](https://github.com/deepseek-ai/DeepGEMM/pull/337) |
| [`tma-cluster-multicast`](kernels/architecture/tma_cluster_multicast.cu) | Hopper cluster 内一个CTA对共享operand发TMA multicast，多个CTA各自消费 | [sm90_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L38-L395), [sm90_fp8_gemm_1d1d_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh#L38-L358), [#88](https://github.com/deepseek-ai/DeepGEMM/pull/88), [#90](https://github.com/deepseek-ai/DeepGEMM/pull/90), [#193](https://github.com/deepseek-ai/DeepGEMM/pull/193) |
| [`tma-store-overlap`](kernels/pipeline/tma_store_overlap.cu) | 延迟TMA store完成等待至下一epilogue重写SMEM前，覆盖寄存器计算 | [sm100_bf16_gemm_nt_with_add_norm_n1024_k2816_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_gemm_nt_with_add_norm_n1024_k2816.cuh#L1797-L1813), [sm100_bf16_gemm_nt_with_add_norm_n1024_k2816_pingpong_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_gemm_nt_with_add_norm_n1024_k2816.cuh#L1816-L1831), [#62](https://github.com/deepseek-ai/DeepGEMM/pull/62), [#325](https://github.com/deepseek-ai/DeepGEMM/pull/325), [#525](https://github.com/deepseek-ai/DeepGEMM/pull/525) |
| [`tma-descriptor-prefetch`](kernels/architecture/tma_descriptor_prefetch.cu) | 用prefetch.tensormap提前引入下一次TMA的descriptor | [sm90_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L38-L395), [sm90_bmn_bnk_mn_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh#L24-L180) |
| [`warp-window-group-lookup`](kernels/parallel/warp_window_group_lookup.cu) | warp并行扫描32个expert计数、ballot定位目标tile，persistent迭代保留窗口 | [sm90_paged_mqa_logits_metadata](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/sm90_paged_mqa_logits.cuh#L10-L127), [#571](https://github.com/deepseek-ai/DeepGEMM/pull/571) |
| [`warp-metadata-cache`](kernels/memory/warp_metadata_cache.cu) | warp每lane预取一个page索引，后续用shuffle广播当前index | [sm100_paged_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L581-L607), [sm100_paged_sparse_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_sparse_mqa_logits.cuh#L670-L686), [#200](https://github.com/deepseek-ai/DeepGEMM/pull/200), [#561](https://github.com/deepseek-ai/DeepGEMM/pull/561) |
| [`persistent-query-reuse`](kernels/pipeline/persistent_query_reuse.cu) | persistent任务按query连续调度，Q寄存器缓存仅在query id变化时刷新 | [sm100_paged_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L581-L607), [sm90_fp8_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_mqa_logits.cuh#L28-L322), [#200](https://github.com/deepseek-ai/DeepGEMM/pull/200), [#340](https://github.com/deepseek-ai/DeepGEMM/pull/340) |
| [`packed-fp4-transpose`](kernels/pack/packed_fp4_transpose.cu) | 直接在4-bit packed字节上重排转置并重新组合nibble | [#556](https://github.com/deepseek-ai/DeepGEMM/pull/556) |
| [`compact-grouped-layout`](kernels/memory/compact_grouped_layout.cu) | 以prefix端点描述紧凑expert token区间，消除每expert固定K对齐的padding/copy | [pack_fp32_into_ue8m0](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/smxx_layout.cuh#L195-L293), [a_fused_k_grouped_bf16_gemm_contiguous_tl_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/legacy/a_fused_k_grouped_gemm.py#L11-L66), [#95](https://github.com/deepseek-ai/DeepGEMM/pull/95), [#116](https://github.com/deepseek-ai/DeepGEMM/pull/116), [#350](https://github.com/deepseek-ai/DeepGEMM/pull/350) |
| [`global-activation-ring`](kernels/pipeline/global_activation_ring.cu) | producer/consumer任务维持固定lag，循环复用小型GMEM activation pool | [sm100_bf16_gemm_nt_with_add_norm_n1024_k2816_whole_row_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_gemm_nt_with_add_norm_n1024_k2816.cuh#L1835-L1849), [sm100_bf16_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh#L53-L1407), [#304](https://github.com/deepseek-ai/DeepGEMM/pull/304), [#377](https://github.com/deepseek-ai/DeepGEMM/pull/377), [#440](https://github.com/deepseek-ai/DeepGEMM/pull/440) |
| [`resident-grid-barrier`](kernels/parallel/resident_grid_barrier.cu) | 确保所有CTA共驻留，通过cooperative grid barrier复用同一kernel跨阶段交换全局结果 | [sm100_bf16_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh#L53-L1407), [sm100_fp8_fp4_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L57-L1627), [#304](https://github.com/deepseek-ai/DeepGEMM/pull/304), [#360](https://github.com/deepseek-ai/DeepGEMM/pull/360), [#440](https://github.com/deepseek-ai/DeepGEMM/pull/440) |
| [`reduction-locality-layout`](kernels/parallel/reduction_locality_layout.cu) | 重排producer fragment的归约轴，使每lane拥有一个完整query的所有head，消除跨lane归约 | [#485](https://github.com/deepseek-ai/DeepGEMM/pull/485) |
| [`warp-uniform-registers`](kernels/instruction/warp_uniform_registers.cu) | warp broadcast显式形成warp-uniform值，促进编译器使用统一寄存器/指令路径 | [sm90_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L38-L395), [sm90_bmn_bnk_mn_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh#L24-L180) |
| [`relaxed-cluster-barrier`](kernels/architecture/relaxed_cluster_barrier.cu) | 有独立内存排序保障或仅需rendezvous时用cluster arrive.relaxed弱化不必要release排序 | [sm90_bf16_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L38-L395), [sm90_fp8_gemm_1d1d_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh#L38-L358) |
| [`tf32-tensor-core-dispatch`](kernels/architecture/tf32_tensor_core_dispatch.cu) | 对TF32精确可表示的FP32输入，WMMA TF32乘积与FP32累加替代SIMT | [sm100_tf32_hc_prenorm_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh#L44-L372), [sm90_tf32_hc_prenorm_gemm_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh#L42-L291), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432), [#521](https://github.com/deepseek-ai/DeepGEMM/pull/521) |
| [`ragged-output-compaction`](kernels/memory/ragged_output_compaction.cu) | 直接按有效区间相对位置写紧凑输出，避免绝对索引稠密中间logits再gather | [sm100_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L546-L571), [sm100_paged_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L581-L607), [#200](https://github.com/deepseek-ai/DeepGEMM/pull/200), [#303](https://github.com/deepseek-ai/DeepGEMM/pull/303), [#435](https://github.com/deepseek-ai/DeepGEMM/pull/435) |
| [`peer-compute-overlap`](kernels/pipeline/peer_compute_overlap.cu) | 将独立的远端 combine 数据传输与当前批次的计算并行，缩短阶段关键路径 | [sm100_bf16_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh#L53-L1407), [sm100_fp8_fp4_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L57-L1627), [#183](https://github.com/deepseek-ai/DeepGEMM/pull/183), [#304](https://github.com/deepseek-ai/DeepGEMM/pull/304), [#316](https://github.com/deepseek-ai/DeepGEMM/pull/316) |

## DeepGEMM 二次审查新增策略

[逐文件审查](surveys/deepgemm/SOURCE_REVIEW.md) · [PR 迭代](surveys/deepgemm/PULL_REQUESTS.md)。独立机制和明确硬件指令变体新增如下，保留初始预测。

| 实验 | 机制 | 来源 |
|---|---|---|
| [`async-copy-zero-fill`](kernels/pipeline/async_copy_zero_fill.cu) | SM80+ cp.async src-size 自动对未覆盖的16字节目标补零，省分支和显式清零 | [`ld_st.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh), [sm100_sparse_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_sparse_mqa_logits.cuh#L650-L665), [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462) |
| [`ring-phase-tracking`](kernels/pipeline/ring_phase_tracking.cu) | 非2次幂stage ring更新stage和phase，避免每次从累计位置做除法和取模 | [`ring_pipeline.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/ring_pipeline.cuh), [`tma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh), [#364](https://github.com/deepseek-ai/DeepGEMM/pull/364), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) |
| [`warp-counted-mbarrier`](kernels/architecture/warp_counted_mbarrier.cu) | 单个elected producer对多个逻辑participant一次mbarrier arrive(count)，用于sentinel或warp聚合发布 | [`tma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh), [sm100_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L546-L571), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) |
| [`runtime-fragment-specialization`](kernels/instruction/runtime_fragment_specialization.cu) | 有限运行时tile边界一次dispatch至模板常量，使重复scale promotion的谓词和索引静态化 | [sm90_fp8_gemm_1d2d_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L47-L448), [#198](https://github.com/deepseek-ai/DeepGEMM/pull/198) |
| [`symmetric-clamp-f32`](kernels/instruction/symmetric_clamp_f32.cu) | min.xorsign.abs.f32 直接计算对称幅值clamp并保留符号 | [`math.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/math.cuh) |
| [`packed-clamp-count`](kernels/instruction/packed_clamp_count.cu) | 将BF16x2比较mask的两个独立16-bit计数打包为单个整数累加，确保低半字无进位 | [`operators.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/operators.cuh), [`sm100_store_cd.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_store_cd.cuh), [#471](https://github.com/deepseek-ai/DeepGEMM/pull/471) |
| [`bf16-domain-quantization`](kernels/pack/bf16_domain_quantization.cu) | BF16输入的amax与power-of-two缩放留在BF16x2域，仅在packed FP8 conversion前转为FP32 | [`math.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/math.cuh), [`operators.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/operators.cuh), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432), [#471](https://github.com/deepseek-ai/DeepGEMM/pull/471) |
| [`async-cluster-store`](kernels/architecture/async_cluster_store.cu) | st.async.shared::cluster写peer DSMEM并以transaction barrier通知完成 | [`ld_st.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh), [`inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh), [#377](https://github.com/deepseek-ai/DeepGEMM/pull/377), [#525](https://github.com/deepseek-ai/DeepGEMM/pull/525) |
| [`wgmma-scaled-accumulator-pipeline`](kernels/architecture/wgmma_scaled_accumulator_pipeline.cu) | 每32 K段独立FP8 scale，通过多个独立accumulator合并WGMMA drain，再按段FP32 promotion | [`wgmma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/wgmma.cuh), [#362](https://github.com/deepseek-ai/DeepGEMM/pull/362) |
| [`parallel-merge-path`](kernels/parallel/parallel_merge_path.cu) | 按merge diagonal二分划分两个有序索引表，再并行merge、去重、prefix compact并保留两侧slot | [sm100_sparse_mqa_logits_metadata](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/sm100_sparse_mqa_logits_metadata.cuh#L167-L473), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) |
| [`paired-query-kv-union`](kernels/parallel/paired_query_kv_union.cu) | 相邻query的有序稀疏KV列表合并去重，同一KV数据块供两个query消费，并维护各自输出slot | [`sparse_mqa_logits.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.cuh), [sm100_sparse_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_sparse_mqa_logits.cuh#L650-L665), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) |
| [`contiguous-kv-fastpath`](kernels/pipeline/contiguous_kv_fastpath.cu) | metadata确认稀疏索引实际连续时，使用raw TMA bulk一次搬运整个KV split，散乱输入保留逐vector gather | [`sparse_mqa_logits.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.cuh), [`tma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh), [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462) |
| [`grid-tag-counter-reset`](kernels/pipeline/grid_tag_counter_reset.cu) | 在常规persistent launch内用gridid和release/acquire ready标记完成全局计数器一次初始化，省独立memset launch | [`operators.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/operators.cuh), [`sm100_store_cd.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_store_cd.cuh), [#471](https://github.com/deepseek-ai/DeepGEMM/pull/471), [#521](https://github.com/deepseek-ai/DeepGEMM/pull/521) |
| [`warp-fp32-native-max`](kernels/architecture/warp_fp32_native_max.cu) | Blackwell redux.sync.max.f32 原生warp FP32最大值归约 | [`sm100_mega_gate.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_gate.cuh), [`math.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/math.cuh), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) |
| [`bf16-direct-fp32-accumulate`](kernels/instruction/bf16_direct_fp32_accumulate.cu) | Blackwell add/fma.rn.f32.bf16直接将BF16数值与平方累加至FP32，省独立转换 | [`math.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/math.cuh), [sm100_bf16_gemm_nt_with_add_norm_n1024_k2816_small_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_gemm_nt_with_add_norm_n1024_k2816.cuh#L1778-L1791), [#525](https://github.com/deepseek-ai/DeepGEMM/pull/525) |
| [`shared-bulk-zero`](kernels/architecture/shared_bulk_zero.cu) | Blackwell st.bulk.weak.shared::cta 由单lane批量清零连续SMEM区域 | [`ld_st.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh), [sm100_bf16_mega_moe_inference_impl](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh#L53-L1407), [#347](https://github.com/deepseek-ai/DeepGEMM/pull/347), [#364](https://github.com/deepseek-ai/DeepGEMM/pull/364) |
| [`tma-gather4`](kernels/architecture/tma_gather4.cu) | Blackwell TMA gather4从同一tensormap收集四个非连续row至一个SMEM tile | [`tma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh), [sm100_paged_mqa_logits](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L581-L607), [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462), [#280](https://github.com/deepseek-ai/DeepGEMM/pull/280) |
| [`tmem-wide-load`](kernels/architecture/tmem_wide_load.cu) | Blackwell 将八列32dp32b TMEM逐列load合并为x8，减少epilogue发射与地址计算 | [`utils.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/utils.cuh), [`sm100_mega_gate.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_gate.cuh), [#551](https://github.com/deepseek-ai/DeepGEMM/pull/551), [#112](https://github.com/deepseek-ai/DeepGEMM/pull/112) |
| [`l2-streaming-eviction-hint`](kernels/memory/l2_streaming_eviction_hint.cu) | 共享L2工作集下，用evict_first提示标记一次性流，保护重复使用的数据 | [`tma_copy.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/tma_copy.cuh), [`sm100_mega_mhc_forward.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_mhc_forward.cuh), [#163](https://github.com/deepseek-ai/DeepGEMM/pull/163), [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462) |
| [`tcgen05-two-cta-umma`](kernels/architecture/tcgen05_two_cta_umma.cu) | Blackwell cluster CTA-pair以group::2 UMMA共同计算M256 tile，leader统一发射，通过双rank TMEM累加和completion multicast输出 | [`tma_copy.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/tma_copy.cuh), [`sm100.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm100.cuh), [#112](https://github.com/deepseek-ai/DeepGEMM/pull/112), [#164](https://github.com/deepseek-ai/DeepGEMM/pull/164) |
| [`wgmma-swap-ab-skinny`](kernels/architecture/wgmma_swap_ab_skinny.cu) | 交换WGMMA A/B与输出fragment方向，使很小M映射到可变N维，减少固定M64的无效矩阵乘 | [`sm100_store_cd_swap_ab.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh), [`sm90.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh), [#192](https://github.com/deepseek-ai/DeepGEMM/pull/192) |
| [`cached-readiness-mask`](kernels/pipeline/cached_readiness_mask.cu) | 按ring generation交替expected bitmask，消费者缓存已就绪bit，只在未满足依赖时重复acquire读取 | [`mega_moe_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_moe_inference.cuh), [`ld_st.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh), [#416](https://github.com/deepseek-ai/DeepGEMM/pull/416), [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) |
| [`nvlink-alternating-barrier`](kernels/architecture/nvlink_alternating_barrier.cu) | NVLink设备端双slot +1/-1 system release/acquire跨rank barrier，复用signal而无需每phase重置 | [`barrier.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/comm/barrier.cuh), [`barrier.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/barrier.cuh) |
| [`atomic-counter-isolation`](kernels/memory/atomic_counter_isolation.cu) | 独立高频atomic发布计数器放在不同128B L2 line，减少相同line上的竞争 | [`sparse_mqa_logits.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.cuh), [v41f_qkv_lora_kernel](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_qkv_lora.cuh#L511-L581), [#525](https://github.com/deepseek-ai/DeepGEMM/pull/525) |
| [`aligned-input-copy-elision`](kernels/memory/aligned_input_copy_elision.cu) | 量化输入已经满足group对齐时直接使用原tensor，省pad/copy；有尾部时保留padding路径 | [`math.py`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/utils/math.py), [#526](https://github.com/deepseek-ai/DeepGEMM/pull/526) |
| [`quartet-hash-reduction`](kernels/instruction/quartet_hash_reduction.cu) | 分散到4个warp lane的逻辑quartet各自计算hash contribution，用2次shuffle XOR合并，保留逻辑位置对应的stateless随机位 | [`math.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/math.cuh), [`operators.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/operators.cuh), [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462), [#471](https://github.com/deepseek-ai/DeepGEMM/pull/471) |
| [`packed-rs-bf16-x2`](kernels/pack/packed_rs_bf16_x2.cu) | Blackwell cvt.rs.bf16x2.f32使用一个32-bit随机字段为两路FP32同时完成stochastic BF16 cast | [`operators.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/operators.cuh), [`math.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/math.cuh), [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462), [#471](https://github.com/deepseek-ai/DeepGEMM/pull/471) |
