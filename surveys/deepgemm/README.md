# DeepGEMM 优化策略调查

主线锁定为 [09e7d8e7edfb](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)。覆盖 174 个first-party源文件、47 个kernel（40 CUDA、4 Triton、3 TileLang），分布于36个文件。两次审查固定同一commit与345个Git PR head（103合并、131开放、108关闭未合并、3 metadata不可用但保留源码ref）。

本次逐文件再审查并重新比较完整PR diff；新增 27 个独立实验。DeepGEMM 累计 49 个课程，涉及 119 个 Handbook ID，其中 70 个复用已有策略。H20单卡 40 个已正确性验证且具备A/B NCU，37 个达到初始预测；2 个多卡课程已正确性验证且达到预测，7 个 Blackwell 课程已编译，待匹配硬件实测。

- [逐文件二次审查](SOURCE_REVIEW.md) · [174 文件结构化清单](source_review.json)
- [逐 kernel 映射](KERNELS.md) · [结构化清单](kernel_inventory.json)
- [逐 PR 审查](PULL_REQUESTS.md) · [完整比较清单](pull_requests.json)
- [实验报告](../../results/report.html) · [失败与修订](../../results/ANALYSIS.md)

## 二次审查新增实验

| 策略 | 初始预测 | 实测 / 状态 | 目标 |
|---|---:|---|---|
| [async-copy-zero-fill](../../kernels/pipeline/async_copy_zero_fill.cu) | 1.15x | 1.870x | sm_90 |
| [ring-phase-tracking](../../kernels/pipeline/ring_phase_tracking.cu) | 1.10x | 1.363x | sm_90 |
| [warp-counted-mbarrier](../../kernels/architecture/warp_counted_mbarrier.cu) | 1.10x | 5.761x | sm_90a |
| [runtime-fragment-specialization](../../kernels/instruction/runtime_fragment_specialization.cu) | 1.10x | 1.155x | sm_90 |
| [symmetric-clamp-f32](../../kernels/instruction/symmetric_clamp_f32.cu) | 1.05x | 2.024x | sm_90 |
| [packed-clamp-count](../../kernels/instruction/packed_clamp_count.cu) | 1.10x | 1.142x | sm_90 |
| [bf16-domain-quantization](../../kernels/pack/bf16_domain_quantization.cu) | 1.10x | 1.409x | sm_90 |
| [async-cluster-store](../../kernels/architecture/async_cluster_store.cu) | 1.10x | 1.463x | sm_90a |
| [wgmma-scaled-accumulator-pipeline](../../kernels/architecture/wgmma_scaled_accumulator_pipeline.cu) | 1.15x | 0.973x（未达预测） | sm_90a |
| [parallel-merge-path](../../kernels/parallel/parallel_merge_path.cu) | 1.50x | 3.536x | sm_90 |
| [paired-query-kv-union](../../kernels/parallel/paired_query_kv_union.cu) | 1.15x | 1.161x | sm_90 |
| [contiguous-kv-fastpath](../../kernels/pipeline/contiguous_kv_fastpath.cu) | 1.10x | 1.136x | sm_90a |
| [grid-tag-counter-reset](../../kernels/pipeline/grid_tag_counter_reset.cu) | 1.10x | 1.195x | sm_90 |
| [warp-fp32-native-max](../../kernels/architecture/warp_fp32_native_max.cu) | 1.15x | 已编译·待架构 | sm_100a |
| [bf16-direct-fp32-accumulate](../../kernels/instruction/bf16_direct_fp32_accumulate.cu) | 1.10x | 已编译·待架构 | sm_100a |
| [shared-bulk-zero](../../kernels/architecture/shared_bulk_zero.cu) | 1.15x | 已编译·待架构 | sm_100a |
| [tma-gather4](../../kernels/architecture/tma_gather4.cu) | 1.10x | 已编译·待架构 | sm_100a |
| [tmem-wide-load](../../kernels/architecture/tmem_wide_load.cu) | 1.15x | 已编译·待架构 | sm_100a |
| [l2-streaming-eviction-hint](../../kernels/memory/l2_streaming_eviction_hint.cu) | 1.10x | 1.178x | sm_90 |
| [tcgen05-two-cta-umma](../../kernels/architecture/tcgen05_two_cta_umma.cu) | 1.10x | 已编译·待架构 | sm_100a |
| [wgmma-swap-ab-skinny](../../kernels/architecture/wgmma_swap_ab_skinny.cu) | 1.50x | 3.987x | sm_90a |
| [cached-readiness-mask](../../kernels/pipeline/cached_readiness_mask.cu) | 1.10x | 4.252x | sm_90 |
| [nvlink-alternating-barrier](../../kernels/architecture/nvlink_alternating_barrier.cu) | 1.30x | 5.438x | sm_90 × 2 GPU |
| [atomic-counter-isolation](../../kernels/memory/atomic_counter_isolation.cu) | 1.10x | 6.456x | sm_90 |
| [aligned-input-copy-elision](../../kernels/memory/aligned_input_copy_elision.cu) | 1.20x | 2.731x | sm_90 |
| [quartet-hash-reduction](../../kernels/instruction/quartet_hash_reduction.cu) | 1.10x | 1.067x（未达预测） | sm_90 |
| [packed-rs-bf16-x2](../../kernels/pack/packed_rs_bf16_x2.cu) | 1.10x | 已编译·待架构 | sm_100a |

## 首轮实验（更新为最新复查数据）

| 策略 | 初始预测 | 实测 / 状态 | 目标 |
|---|---:|---|---|
| [tma-reduce-add](../../kernels/architecture/tma_reduce_add.cu) | 1.30x | 1.426x | sm_90a |
| [matrix-fragment-store](../../kernels/architecture/matrix_fragment_store.cu) | 1.15x | 1.242x | sm_90a |
| [symmetric-tile-pruning](../../kernels/parallel/symmetric_tile_pruning.cu) | 1.25x | 1.920x | sm_90 |
| [wave-aware-tiling](../../kernels/parallel/wave_aware_tiling.cu) | 1.15x | 1.281x | sm_90 |
| [full-rate-relu](../../kernels/instruction/full_rate_relu.cu) | 1.05x | 1.156x | sm_90 |
| [power-of-two-scale-selection](../../kernels/instruction/power_of_two_scale_selection.cu) | 1.12x | 1.543x | sm_90 |
| [tma-cluster-multicast](../../kernels/architecture/tma_cluster_multicast.cu) | 1.10x | 0.979x（未达预测） | sm_90a |
| [tma-store-overlap](../../kernels/pipeline/tma_store_overlap.cu) | 1.10x | 1.310x | sm_90a |
| [tma-descriptor-prefetch](../../kernels/architecture/tma_descriptor_prefetch.cu) | 1.05x | 1.152x | sm_90a |
| [warp-window-group-lookup](../../kernels/parallel/warp_window_group_lookup.cu) | 1.30x | 4.413x | sm_90 |
| [warp-metadata-cache](../../kernels/memory/warp_metadata_cache.cu) | 1.10x | 1.371x | sm_90 |
| [persistent-query-reuse](../../kernels/pipeline/persistent_query_reuse.cu) | 1.05x | 2.938x | sm_90 |
| [packed-fp4-transpose](../../kernels/pack/packed_fp4_transpose.cu) | 1.30x | 2.860x | sm_90 |
| [compact-grouped-layout](../../kernels/memory/compact_grouped_layout.cu) | 1.50x | 14.891x | sm_90 |
| [global-activation-ring](../../kernels/pipeline/global_activation_ring.cu) | 1.15x | 1.275x | sm_90 |
| [resident-grid-barrier](../../kernels/parallel/resident_grid_barrier.cu) | 1.30x | 1.565x | sm_90 |
| [reduction-locality-layout](../../kernels/parallel/reduction_locality_layout.cu) | 1.05x | 1.059x | sm_90 |
| [warp-uniform-registers](../../kernels/instruction/warp_uniform_registers.cu) | 1.05x | 1.381x | sm_90a |
| [relaxed-cluster-barrier](../../kernels/architecture/relaxed_cluster_barrier.cu) | 1.05x | 5.927x | sm_90a |
| [tf32-tensor-core-dispatch](../../kernels/architecture/tf32_tensor_core_dispatch.cu) | 1.30x | 2.985x | sm_90 |
| [ragged-output-compaction](../../kernels/memory/ragged_output_compaction.cu) | 1.20x | 1.808x | sm_90 |
| [peer-compute-overlap](../../kernels/pipeline/peer_compute_overlap.cu) | 1.15x | 1.970x | sm_90 × 2 GPU |

单卡对照的速度比适用于记录的shape、数据与H20。Blackwell专属机制仅验证编译；多卡实验也已在单节点 NVLink 拓扑实测。源项目开放PR中的实验数字均为外部来源。两次调查中未达预测的记录和失败设计仍在 [ANALYSIS.md](../../results/ANALYSIS.md) 与报告中。

复现源码清单：`python3 tools/deepgemm_survey.py --source /path/to/DeepGEMM`。普通固定commit clone可检查全部174源文件；拥有 `refs/deepgemm-survey/pr/*` 的clone同时检查全部345完整PR delta与heads。
