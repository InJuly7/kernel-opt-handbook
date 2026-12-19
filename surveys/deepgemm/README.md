# DeepGEMM 优化策略调查

主线锁定为 [09e7d8e7edfb](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)。扫描 174 个源文件、47 个 kernel（40 CUDA、4 Triton、3 TileLang），分布于 36 个文件。PR head refs 共 345 个（103 已合并、131 开放、108 关闭未合并、3 metadata 不可用但已取得源代码 diff）。

涉及 81 个 Handbook ID，复用 59 个既有课程，并新增 22 个独立实验。H20 单卡 21 组通过正确性检查并具备 A/B NCU，19 组达到初始预测；另 1 组要求双 GPU，当前仅编译验证。

- [逐 kernel 映射](KERNELS.md) · [结构化清单](kernel_inventory.json)
- [逐 PR 审查](PULL_REQUESTS.md) · [比较版本与变更文件](pull_requests.json)
- [实验报告](../../results/report.html) · [失败与修订](../../results/ANALYSIS.md)

## 新增实验

| 策略 | 初始预测 | 实测 | 目标 |
|---|---:|---:|---|
| [tma-reduce-add](../../demos/architecture/tma_reduce_add.cu) | 1.30x | 1.426x | sm_90a |
| [matrix-fragment-store](../../demos/architecture/matrix_fragment_store.cu) | 1.15x | 1.242x | sm_90a |
| [symmetric-tile-pruning](../../demos/parallel/symmetric_tile_pruning.cu) | 1.25x | 1.920x | sm_90 |
| [wave-aware-tiling](../../demos/parallel/wave_aware_tiling.cu) | 1.15x | 1.281x | sm_90 |
| [full-rate-relu](../../demos/instruction/full_rate_relu.cu) | 1.05x | 1.156x | sm_90 |
| [power-of-two-scale-selection](../../demos/instruction/power_of_two_scale_selection.cu) | 1.12x | 1.543x | sm_90 |
| [tma-cluster-multicast](../../demos/architecture/tma_cluster_multicast.cu) | 1.10x | 0.993x（未达预测） | sm_90a |
| [tma-store-overlap](../../demos/pipeline/tma_store_overlap.cu) | 1.10x | 1.310x | sm_90a |
| [tma-descriptor-prefetch](../../demos/architecture/tma_descriptor_prefetch.cu) | 1.05x | 1.152x | sm_90a |
| [warp-window-group-lookup](../../demos/parallel/warp_window_group_lookup.cu) | 1.30x | 4.413x | sm_90 |
| [warp-metadata-cache](../../demos/memory/warp_metadata_cache.cu) | 1.10x | 1.371x | sm_90 |
| [persistent-query-reuse](../../demos/pipeline/persistent_query_reuse.cu) | 1.05x | 2.938x | sm_90 |
| [packed-fp4-transpose](../../demos/pack/packed_fp4_transpose.cu) | 1.30x | 2.860x | sm_90 |
| [compact-grouped-layout](../../demos/memory/compact_grouped_layout.cu) | 1.50x | 14.891x | sm_90 |
| [global-activation-ring](../../demos/pipeline/global_activation_ring.cu) | 1.15x | 1.275x | sm_90 |
| [resident-grid-barrier](../../demos/parallel/resident_grid_barrier.cu) | 1.30x | 1.565x | sm_90 |
| [reduction-locality-layout](../../demos/parallel/reduction_locality_layout.cu) | 1.05x | 1.059x | sm_90 |
| [warp-uniform-registers](../../demos/instruction/warp_uniform_registers.cu) | 1.05x | 1.001x（未达预测） | sm_90 |
| [relaxed-cluster-barrier](../../demos/architecture/relaxed_cluster_barrier.cu) | 1.05x | 5.927x | sm_90a |
| [tf32-tensor-core-dispatch](../../demos/architecture/tf32_tensor_core_dispatch.cu) | 1.30x | 2.985x | sm_90 |
| [ragged-output-compaction](../../demos/memory/ragged_output_compaction.cu) | 1.20x | 1.808x | sm_90 |
| [peer-compute-overlap](../../demos/pipeline/peer_compute_overlap.cu) | 1.15x | 待多卡拓扑 | sm_90 × 2 GPU |

单卡实验是独立机制对照，速度比仅对应记录的 shape、工作集和 H20 环境。TMA multicast 的同步等待、以及编译器没有将 broadcast 转换为 uniform 寄存器，均影响实际收益。实际 Blackwell 专属 UMMA/TMEM 路径保留在源码映射。两卡 peer overlap 等待可用互连拓扑。

复现：`python3 tools/deepgemm_survey.py --source /path/to/DeepGEMM`，源码可使用固定 commit 的普通 clone；如存在 `refs/deepgemm-survey/pr/*`，也校验 PR head snapshot。
