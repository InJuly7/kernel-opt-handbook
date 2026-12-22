# GPU Kernel Optimization Handbook

从 [优化策略目录](STRATEGIES.md) 进入。以真实算子中的性能问题为线索，通过可独立编译的 CUDA 对照实验，学习如何预测、观测和解释优化收益。

## 学习入口

- [学习顺序](LEARNING_ORDER.md) — 实验、先修关系、架构、收益预测及实测状态。
- [学习进度](LEARNING.md) — 按策略分类的可折叠清单。
- [性能结果](results/SUMMARY.md) 和 [覆盖审计](results/COVERAGE.md) — 每个实验的 A/B 耗时、加速比及验证状态。
- [交互式实验报告](results/report.html) — 搜索策略，查看性能对照、SASS 静态统计、NCU 指标及历次实验记录。
- [实验修订与重构验证](results/ANALYSIS.md) — 初始预测、设计修订、独立 demo 重构及前后性能证据。
- [Tencent/hpc-ops 调查](surveys/hpc-ops/README.md) — 93 个 kernel、86 个 PR 的策略映射，含 H20 新增课程及来源。
- [DeepGEMM 调查](surveys/deepgemm/README.md) — 两次审查覆盖 174 个源文件、47 个 kernel、345 个完整 PR diff，累计 49 个新增课程。

## 单个实验

260 个独立 `.cu` 各自演示一个优化策略或具体指令变体。基线和优化 kernel 执行相同语义，首先与独立参考结果验证，再进行 CUDA Event 计时。每个文件固定一个数据类型和指令变体，自带 CPU 参考、设备内存管理及计时逻辑，可直接编译。PTX 指令统一放在文件顶部的 LeetCUDA 宏中，缺少对应指令或原有约束不同时使用同风格定义。涉及 kernel fusion、通信和调度的实验会展示完整的两组 kernel 序列。

示例（在安装 CUDA Toolkit 的环境中）：

```sh
mkdir -p codex-output/manual
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90 \
    kernels/memory/smem_swizzle.cu -o codex-output/manual/smem_swizzle
codex-output/manual/smem_swizzle
```

编译目标和链接参数见 `curriculum.json`（TMA 等 Driver API 实验需 `-lcuda`）。

实验框架在两组正确性验证后，交替计时 baseline 和 optimized，默认各 7 组、每组 30 次重复，并取中位数。每个策略的初始性能预测、实验对应算子、数据类型和先修关系见 `curriculum.json`。实际收益只适用于实验负载与运行设备，记录的阈值不会因测量未达标而降低。

## H20 实验及指令分析

```sh
python3 tools/catalog.py find swizzle
python3 tools/h20.py --run --profile --id smem-swizzle
python3 tools/report.py
python3 tools/catalog.py index
```

对已实测并通过正确性对照的课程批量补齐 per-PC 指标：`python3 tools/profile.py --base-only`（基础策略与 Pack 指令族），或 `python3 tools/profile.py`（全部已实测变体）。

默认使用 `ssh h20` 和 `song-ncu` 容器，编译不占用 GPU，只有容器内可见 GPU 无计算进程、低显存占用且利用率为零时才执行 GPU 实验。每组独立实验开始前重新检查空闲状态。若 GPU 未空闲，保留编译产物及等待状态，后续可重试。

产物放在 `codex-output/h20/`，包含 PTX、SASS、资源用量、计时日志、NCU 报告、源级 PC sampling CSV（新版 runner）以及源码快照。NCU profiling 独立于正常计时，报告视实际采集结果显示动态 warp 指令、shared wavefronts、L2 hit rate、occupancy、stall 采样等指标。PC 采样次数不能直接视为指令执行次数或耗时。

H20 是 Hopper 架构。Blackwell 的 `f32x2`、FP4/FP6 packed conversion 和 block-scaled MMA 使用相应目标编译，并等待匹配 GPU 的正确性和性能验证。

hpc-ops 扩展包括运行时任务均衡、PDL、GPU 端 TMA descriptor 更新、精确 Top-K、H20 软件 FP4→FP8 解码等。多 GPU 通信实验的 `required_gpus` 字段指定所需同架构 GPU 数量；只有对应 GPU 均空闲时才运行。NVLink peer、multicast 与 native peer atomic 能力还需由实际实验检查。单卡容器中这些实验会记录等待多卡拓扑。单节点 8 卡 H20 的 NV18 互连已用于完成全部 6 个多卡实验；单卡容器映射不足时，可使用相同镜像启动仅映射空闲卡的临时容器，并通过 `tools/h20.py --container 容器名` 指定。具体结果见 [多卡实测与设计修订](results/ANALYSIS.md#两项多卡实验设计修订与复测)。

## 课程维护

CUDA 文件使用仓库的 `.clang-format`（ClangFormat 18）。用 `find kernels -name '*.cu' -print0 | xargs -0 clang-format -i` 格式化。

```sh
python3 tools/catalog.py check
python3 tools/catalog.py find packed-add
python3 tools/report.py
python3 tools/catalog.py index
python3 tools/hpc_ops_survey.py --source ../hpc-ops
python3 tools/deepgemm_survey.py --source ../DeepGEMM
python3 tools/audit.py --require-profile
```

学习状态通过 `LEARNING.md` 勾选或 `curriculum.json` 的 `learned` 字段维护，运行 `python3 tools/catalog.py progress` 合并；`python3 tools/catalog.py reset <id>` 重置。实验数据由实际运行产生，原始日志保存在本地，`results/experiments.json` 保存结构化性能记录。请参照 [AGENTS.md](AGENTS.md) 和 [维护 Skill](.agents/skills/kernel-opt-handbook-maintainer/SKILL.md)。
