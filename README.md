# tla-skills

[![Host checks](https://github.com/patchliu/tla-skills/actions/workflows/check.yml/badge.svg)](https://github.com/patchliu/tla-skills/actions/workflows/check.yml)

**Agent Skills for Ascend TLA kernel engineering.** 从普通 Triton 出发，找出具体瓶颈，写出可运行的 TLA 候选，再逐规格验证精度与性能。

[技能入口](skills/tla-kernels/SKILL.md) · [指令速查](skills/tla-kernels/references/instructions.md) · [主线环境](skills/tla-kernels/references/toolchain.md) · [性能验收](skills/tla-kernels/references/measurement.md)

## 安装

按 [Agent Skills 规范](https://agentskills.io/specification) 组织。通过 [Skills CLI](https://github.com/vercel-labs/skills) 安装到所选 Agent 的技能目录。

```bash
npx skills add patchliu/tla-skills --skill tla-kernels
```

也可以将仓库中的 `skills/tla-kernels` 整个目录复制到项目的 `.agents/skills/`。只读代码或规划 tile 不需要 NPU。设备测试需要 Ascend 950、CANN、PyTorch、torch_npu 和包含 TLA 的 Triton Ascend 包。

## 让 Agent 直接开始

> $tla-kernels 将仓库里的 BF16 NT GEMM 从 Triton 迁移到 TLA。N=K=1024，M 依次为 127、128、129、1024。先查实际 wheel 和可用核数。保留最快的正确 Triton 对照，比较单槽和双槽，统计新增编译。逐规格给出精度、两边耗时和加速比，目标 1.10×。没有健康设备就注明未实测。

再试一个例子，检测 Agent 能否识别直接套用短行排序的风险。

> $tla-kernels 为 FP32 [4097,640] 实现 Top8，同时返回 int64 索引。相等时较小列优先，允许 ±0 和负无穷。先证明稳定性和尾组写入安全，再与等价 Triton 对照。

## 运行示例

| 示例 | 可以切换或验证的机制 | 契约 |
| --- | --- | --- |
| [Softmax](skills/tla-kernels/assets/softmax.py) | 多寄存器规约、广播、vexpdif 与分开计算 | 有限 FP32 短行 |
| [TopK](skills/tla-kernels/assets/topk.py) | sort_pairs、vld2 与两次读取再解交织 | 无 NaN，降序值，不返回索引 |
| [GEMM](skills/tla-kernels/assets/gemm.py) | 多种 tile、双 L1 槽、Fixpipe、调度层处理 M 尾行 | 连续 BF16 NT，FP32 累加 |
| [Projection + SiLU](skills/tla-kernels/assets/projection.py) | Cube 与 Vector 分阶段、ROW_SPLIT 双目的写出 | BF16 输入，K=128，FP32 输出 |

从仓库根目录进入技能目录。示例中的核数只供离线模型使用，设备运行从 runtime 读取。

```bash
cd skills/tla-kernels
python scripts/tiles.py 1024 1024 1024 --cores 28 --tile 128,128,64 --tile 64,128,128
python scripts/probe.py --feature topk --api simd.vscatter --doc
python scripts/compile_examples.py --arch Ascend950PR_9579 --cube 28 --vector 56
```

在健康、空闲的目标设备上，先做正确性测试。计时脚本分别调优两边、交替 AB/BA 测量，并保存原始样本。两个顺序都达到门槛才记为达标。

```bash
python scripts/probe.py --device --feature projection
python scripts/bench.py all --check-only
python scripts/bench.py gemm --shape 127,128,128 --shape 128,128,128 --shape 129,128,128 --out tails.json
python scripts/bench.py all --rounds 12 --repeats 20 --target 1.10 --require-target --out results.json
```

## 从示例迁移到模型

- [SIMD 与布局](skills/tla-kernels/references/vector.md) 覆盖 Norm、门控、量化和非整寄存器尾部。
- [Cube 调度](skills/tla-kernels/references/gemm.md) 覆盖 decode、prefill、MoE、GMM、MX 和 W4A16。
- [精确 TopK](skills/tla-kernels/references/topk.md) 解释分段排序、平分、直方图选取与大词表溢出回退。
- [注意力与递推](skills/tla-kernels/references/attention.md) 从 SWA 前反向、DSA、MLA 到 GDN、KDA，推导状态归属与分块。
- [流水与同步](skills/tla-kernels/references/pipeline.md) 追踪数据最后一次读取和安全覆盖时间。
- [动态形状与框架接入](skills/tla-kernels/references/runtime.md) 区分 JIT、图、权重和长度计划缓存。

## 验证边界

在 [Triton Ascend main-dev 8060b4e5](https://github.com/triton-lang/triton-ascend/commit/8060b4e5780251d1380c3a262a69a2972c345058) 与 AscendNPU-IR stable `f99a9a22` 的构建上，17 个输入规格、90 个编译请求均生成目标二进制，去重后为 50 个编译键，覆盖 TLA 和普通 Triton。离线计数受版本和调度影响。当前示例尚无真实 NPU 精度与加速实测。1.10× 是可修改的目标。

在仓库根目录执行 `python -m unittest discover -s tests -v` 做无硬件检查。评估技能时，用独立会话只提供 [评估集](evals/evals.json) 中的 prompt，比较启用与未启用技能的产出。根据 expected_output 核查行为，并在相同硬件上复测生成代码。

[MIT License](LICENSE)
