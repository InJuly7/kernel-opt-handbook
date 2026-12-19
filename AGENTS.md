# Kernel Optimization Handbook

- 每个实验围绕一个策略，独立编译运行。可复用 `include/benchmark.cuh` 和相同操作族的实验框架。实验代码自己设计，注明真实算子对应关系。
- 在 `curriculum.json` 登记稳定 ID、先修、准确架构、实验目的、初始收益预测、源码和学习状态。策略来源见 `STRATEGIES.md`。
- 对照组保持输入、输出语义、精度和其他变量一致。用 CPU 参考或独立数学参考验证两组。注明有意改变的变量、适用条件及局限。不能把编译器已经合并为相同 SASS 的版本作为有效性能对照。
- 编译产物、SASS/PTX、NCU 报告、实验日志和临时文件保存在 `codex-output/`。课程结果和分析记录持久化在 `results/`；失败的预测和设计修改也应保留。
- `ssh h20` 的 `song-ncu` 容器只在可见 GPU 空闲时运行性能实验；不会干扰其他任务。CUDA 12.8，Hopper SM90/SM90a。Blackwell 专属实现使用对应目标编译，实机验证等待匹配硬件。
- 用 CUDA Event 进行正常计时，Nsight Compute 分开采样。预测未达到时，先分析 SASS、指标、工作负载和可比性，再修改对照实验；不要通过降低预测掩盖失败。
- hpc-ops 的后续源码及 PR 调查在 `surveys/hpc-ops/` 记录固定 commit、逐 kernel/PR 机制和稳定策略 ID。先查现有课程，再添加独立机制或明确的指令变体；未合并 PR 的跑分不能当作本项目实测。多卡实验在 `curriculum.json` 标记所需 GPU 数量和预测，缺少匹配拓扑时保留编译结果。
- DeepGEMM 的源码与 PR head 调查在 `surveys/deepgemm/`，使用 `tools/deepgemm_survey.py` 检查 CUDA、Triton、TileLang kernel 清单及课程映射。未达到预测的实验保留原阈值及正确性、性能证据。
