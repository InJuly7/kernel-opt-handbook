---
name: kernel-opt-handbook-maintainer
description: 设计和维护 kernel-opt-handbook 的 GPU 性能优化策略实验、预测、A/B benchmark、PTX/SASS 与 Nsight Compute 证据和学习进度。
---

1. 读取仓库 `AGENTS.md`、`STRATEGIES.md`、`curriculum.json` 和相关 demo。以真实算子使用场景提炼策略，独立设计最小对照。策略按机制登记，架构、类型、指令变体沿已有课程组织。
2. 新实验在 `kernels/` 使用稳定 ID，每个策略或变体一个独立 `.cu`，自带 baseline/optimized kernel、输入、验证及 CUDA Event 计时；无需项目头文件。PTX 使用 LeetCUDA 宏或同风格新宏，所有汇编仅位于文件顶部宏定义，并用 `.clang-format` 格式化。登记先修、准确编译目标、源码、flags、初始收益预测和 `learned: false`。匹配相同输入、输出语义与工作量，控制次要变量。每组结果用独立参考验证。
3. 运行 `python3 tools/h20.py --run --profile --id ID`。使用 `song-ncu` 内空闲 GPU 和匹配架构；映射不足时可使用相同镜像的临时多卡容器，确保对应 GPU 空闲。实际计时用 CUDA Event，NCU 另行测量。保留初次预测、每次耗时、PTX/SASS、源级 PC sampling 与硬件指标。未达预测时检查瓶颈、指令是否被编译器合并、数据工作集及基线可比性；调整实验，保留失败记录于 `results/ANALYSIS.md`。没有支持的 GPU 时记录编译验证状态。
4. 更新 `results/` 和学习目录，运行 `python3 tools/report.py`、`python3 tools/catalog.py index`、`python3 tools/catalog.py check`、`python3 tools/audit.py`。已有 demo 新增学习内容后用 `python3 tools/catalog.py reset ID`；编辑学习勾选后用 `progress` 合并。分析脚本、编译产物、原始报告放 `codex-output/`。
5. 交付实际正确性、预测与实测收益、关键指标变化及未验证范围。用户明确要求时才提交 PR。

追踪 hpc-ops 时先核对 `surveys/hpc-ops/` 已登记的 kernel 和 PR，按机制去重，开放 PR 作为设计来源。多 GPU 策略声明 `required_gpus`，在匹配且空闲的拓扑验证。

追踪 DeepGEMM 时核对 `surveys/deepgemm/` 的入口、device helper、逐文件源码及完整 PR head diff，复用已登记机制。
