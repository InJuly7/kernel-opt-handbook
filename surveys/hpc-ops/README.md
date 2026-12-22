# Tencent/hpc-ops 优化策略调查

主线固定于 [9d3e7caf2cb1](https://github.com/Tencent/hpc-ops/tree/9d3e7caf2cb1553eead7a93a50a1640a649ebb2f)，扫描 195 个项目自身源文件，覆盖 **93 个 CUDA kernel 定义（37 个文件）**，审查 **86 个 PR**。其中 45 个合并、27 个开放、14 个关闭未合并。

从入口和辅助函数、PR 变更归纳出 79 个涉及的课程 ID，53 个沿用已有 ID，新增 **26 个 H20 独立实验**。单卡 22 个全部实测达到初始预测并具备两组源级 NCU。4 个多 GPU 实验均已在单节点 H20 上通过正确性验证、实测达到预测并获得 A/B NCU；其中 Multimem 与 Lamport 保留原先未达预测的实验记录，详见 [多卡设计修订](../../results/ANALYSIS.md#两项多卡实验设计修订与复测)。

## 阅读入口

- [逐 kernel 策略映射](KERNELS.md) · [结构化清单](kernel_inventory.json)
- [逐 PR 迭代审查](PULL_REQUESTS.md) · [比较版本与变更文件](pull_requests.json)
- [Handbook 策略目录](../../STRATEGIES.md) · [完整实验报告](../../results/report.html)

## 新增实验与测量

正常 CUDA Event 中位数，初次预测保持不变。所有单卡和多卡实验都用独立参考验证 baseline / optimized，并采集 NCU。与原项目报告的性能数字无关。

| 策略 / 源码 | 预测 | 实测 | 适用目标 |
|---|---:|---:|---|
| [runtime-task-balancing](../../kernels/parallel/runtime_task_balancing.cu) | 1.50x | 12.500x | sm_90 |
| [sparse-tile-elision](../../kernels/parallel/sparse_tile_elision.cu) | 2.00x | 2.255x | sm_90 |
| [indirect-tile-load](../../kernels/memory/indirect_tile_load.cu) | 1.30x | 2.121x | sm_90 |
| [contiguous-range-reservation](../../kernels/parallel/contiguous_range_reservation.cu) | 1.30x | 47.509x | sm_90 |
| [last-cta-finalization](../../kernels/parallel/last_cta_finalization.cu) | 1.10x | 1.134x | sm_90 |
| [runtime-grid-trimming](../../kernels/pipeline/runtime_grid_trimming.cu) | 1.50x | 1.891x | sm_90 |
| [programmatic-dependent-launch](../../kernels/pipeline/programmatic_dependent_launch.cu) | 1.25x | 1.936x | sm_90 |
| [parallel-prefix-lookup](../../kernels/parallel/parallel_prefix_lookup.cu) | 1.05x | 1.408x | sm_90 |
| [cluster-distributed-reduction](../../kernels/architecture/cluster_distributed_reduction.cu) | 1.10x | 1.393x | sm_90 |
| [compensated-bf16-gemm](../../kernels/architecture/compensated_bf16_gemm.cu) | 1.50x | 1.672x | sm_90 |
| [device-tma-descriptor](../../kernels/architecture/device_tma_descriptor.cu) | 2.00x | 7.455x | sm_90a |
| [sample-verified-topk](../../kernels/parallel/sample_verified_topk.cu) | 1.10x | 1.278x | sm_90 |
| [hierarchical-topk-merge](../../kernels/parallel/hierarchical_topk_merge.cu) | 1.20x | 1.210x | sm_90 |
| [radix-histogram-select](../../kernels/parallel/radix_histogram_select.cu) | 1.05x | 1.163x | sm_90 |
| [gumbel-max-sampling](../../kernels/instruction/gumbel_max_sampling.cu) | 1.20x | 2.455x | sm_90 |
| [vectorized-philox-rng](../../kernels/instruction/vectorized_philox_rng.cu) | 1.08x | 1.730x | sm_90 |
| [packed-fp4-software-decode](../../kernels/pack/packed_fp4_software_decode.cu) | 1.20x | 2.624x | sm_90 |
| [grid-constant-parameters](../../kernels/architecture/grid_constant_parameters.cu) | 1.15x | 24.389x | sm_90 |
| [parallel-prefix-scan](../../kernels/parallel/parallel_prefix_scan.cu) | 1.30x | 30.393x | sm_90 |
| [warp-integer-reduction](../../kernels/parallel/warp_integer_reduction.cu) | 1.20x | 2.257x | sm_90 |
| [warp-ballot-rank](../../kernels/parallel/warp_ballot_rank.cu) | 1.05x | 1.700x | sm_90 |
| [scale-hoisting](../../kernels/instruction/scale_hoisting.cu) | 1.05x | 1.114x | sm_90 |
| [nvlink-multimem-reduce](../../kernels/architecture/nvlink_multimem_reduce.cu) | 1.10x | 1.414x | sm_90 × 8 GPU |
| [nvlink-two-shot-allreduce](../../kernels/architecture/nvlink_two_shot_allreduce.cu) | 1.20x | 1.220x | sm_90 × 4 GPU |
| [lamport-data-readiness](../../kernels/architecture/lamport_data_readiness.cu) | 1.10x | 1.165x | sm_90 × 2 GPU |
| [peer-indexed-load](../../kernels/memory/peer_indexed_load.cu) | 1.05x | 1.211x | sm_90 × 2 GPU |

## PR 中值得注意的适用边界

- [#49](https://github.com/Tencent/hpc-ops/pull/49) 小 M 的 MoE 取消专用 producer warp，通过更多驻留 CTA 隐藏延迟。现有 `warp-specialization` 课程应结合形状和资源占用理解。
- [#37](https://github.com/Tencent/hpc-ops/pull/37)、[#58](https://github.com/Tencent/hpc-ops/pull/58) 小而不规则的 Q/Y 可直接读写，TMA 可利用硬件 OOB 行为，实际选择取决于 tile 数据量。
- [#105](https://github.com/Tencent/hpc-ops/pull/105) 的开放 PR 提出用非自旋 multi-CTA 完成协议替代 Cluster8。cluster 的 GPC 放置会影响驻留，当前单卡 DSMEM 实验仅覆盖小规模归约负载。
- [#66](https://github.com/Tencent/hpc-ops/pull/66) fresh FP8 PV accumulator 后再 FP32 合并用于精度改善，和 `mixed-precision`、`online-reduction` 对应；未把它单独计作性能收益。
- [#62](https://github.com/Tencent/hpc-ops/pull/62) 实测 FMA 式 RoPE 改写未产生额外收益；fan-out lookup、head 切分和 SMEM staging 是该算子的实际主要迭代。

## 扫描范围与以后如何更新

- `src/` 项目 kernel 与辅助测试 CUDA 入口均登记，包括 SM100/SM120 实现及公共模板。模板实例化不会重复计为源码定义。项目的 Python wrapper、benchmark、测试亦扫描是否含 Triton/TileLang 等入口，本次未发现。
- `3rd/cutlass/include/` 的 822 个 vendored CUTLASS 头文件来自外部依赖，按 hpc-ops 调用路径分析其实际使用的 warp/TMA/MMA 等机制，避免重复建立整套 CUTLASS 课程。
- PR head refs 与逐条比较 SHA 已记录。开放/关闭未合并 PR 为候选，只有 main 源码表记录实际主线定义。以后的 PR 按最新 `head` 或主线 commit 检查新增/变更 kernel，并将既有机制映射回原 ID。

```sh
python3 tools/hpc_ops_survey.py --source ../hpc-ops
python3 tools/hpc_ops_survey.py --source ../hpc-ops --revision main
python3 tools/audit.py --require-profile
```

要验证多卡课程，请在已授权、空闲且具有对应 NVLink/NVSwitch 与 peer 能力的容器中运行相关 ID。`--require-multi-gpu` 会把这些课程纳入强制实测审计。

原始源码与 diff 缓存位于本地 `codex-output/hpc-ops-survey/`。记录的公开源码、PR 链接和 Git SHA 可在其他环境定位调查证据。
