---
name: tla-kernels
description: Port, debug and tune Ascend NPU kernels with Triton Ascend TLA. Use for 昇腾 TLA 算子开发、从 Triton 导出 MLIR 并迁移、TTIR/TTAdapter/HIVM 分析、Cube/SIMD 指令调优、GEMM、TopK、注意力或流水排障 on Ascend. Skip TLA+ and unrelated GPU tasks.
license: MIT
metadata:
  version: "0.2.0"
---

# Ascend TLA kernel engineering

让用户得到能在目标包上运行、可验证、可调优的算子。按用户语言交付。先确定普通 Triton 在同一语义下浪费了哪些搬运、同步、指令或并行机会，再写 TLA。只需要解释或审查时，直接给相关推导和证据。

## 先读哪一份

从当前文件所在目录解析路径，用户项目里的命令保留其工作目录。按任务选一至两篇，在涉及具体指令时查 [指令与操作数](references/instructions.md)。

| 任务或现象 | 从这里开始 | 可改造的完整核函数 |
| --- | --- | --- |
| 已有 Triton、打印 MLIR、按 IR 写 TLA、定位 pass | [从 MLIR 迁移](references/mlir.md) | [导出实际编译阶段](scripts/ir.py) |
| 一条指令怎么选、如何验证融合或拆分 | [逐指令实验](references/labs.md) | [双路径离线编译](scripts/compile_examples.py) |
| 环境、版本、编译失败、符号变动 | [主线与探测](references/toolchain.md) | [只读探针](scripts/probe.py) |
| Softmax、Norm、融合、转置、尾块 | [SIMD 与数据布局](references/vector.md) | [寄存器 Softmax](assets/softmax.py) |
| GEMM、GMM、MoE、W4、MX、decode | [Cube 调度](references/gemm.md) | [普通与双槽 GEMM](assets/gemm.py) |
| 排序、采样、稀疏路由、大词表 | [分段、直方图和精确回退](references/topk.md) | [短行 TopK](assets/topk.py) |
| FlashAttention、SWA、MLA、DSA、GDN、反向 | [状态与梯度所有权](references/attention.md) | [Cube → Vector 融合投影](assets/projection.py) |
| 跨核同步、流水、挂起、数值偶发错 | [流水与同步](references/pipeline.md) | [带 stage 的 SiLU](assets/projection.py) |
| 编译次数、框架接入、权重缓存、graph | [运行时与测试](references/runtime.md) | [调度入口](scripts/bench.py) |
| 压测、profiler、比较加速比 | [实验协议](references/measurement.md) | [交错计时](scripts/measure.py) |

已有 Triton 时先选一个真实特化。用 TTIR 恢复索引与数学语义，用 TTAdapter 检查布局、搬运和规约，再写并列的 `@tla.jit` 源码。若只有后端日志，标出无法恢复的调用约束。不要把日志当作可执行输入。

## 开发循环

1. **写出算子合同。** 从项目调用点和测试提取真实 shape 分布、dtype、stride、对齐、精度、排序或 mask 语义、输出和梯度。记录本次实现范围。不能接受的输入显式拒绝或按项目约定走已验证的通用路径。
2. **固定环境。** 运行 `python scripts/probe.py --feature gemm` 等对应探针。核对已安装包和实际编译器。用当前设备的 runtime 核数，设备端按 `tl.num_programs(0)` 分工。保持公开 TLA/Triton API，避免手工注入 IR、私有 builder、替换编译器和隐藏的其他后端。
3. **画一块数据的行程。** 列出 GM 字节、每一级暂存区的形状和峰值、读写者、最后一次读取、下一次覆盖、网格与尾波。算出总 tile 数和每核工作量，标出被优化掉的中间张量。没有可消除的开销时，先测普通 Triton。
4. **先建立正确对照。** 独立高精度 reference、可用的优化版普通 Triton、最小 TLA 三者同输入。同一语义、包含相同准备工作。示例只支持文件头写明的子集。不要让无条件 padding、丢失索引或跳过反向悄悄改变工作量。
5. **一次只改一个机制。** 写出预期的 profiler 变化，再对 tile、任务映射、访存、SIMD、流水逐项做消融。优先定位最长的依赖链。性能倒退时保留失败规格，回到最后正确且更快的版本。每种配置均先过精度。
6. **验证动态使用。** 至少考虑一个正常规格、一个使调度切换的规格和一个危险边界。复用同一进程改变 batch/长度、换流和原地更新缓存对象。记录新编译变体数。只为能摊销成本的有限桶做特化。
7. **交付证据。** 按规格报告正确性、普通 Triton 与 TLA 的时间、倍数和未达标原因。标清只编译、上卡正确、已测速。默认把两种执行顺序都达到 1.10× 作为可调整的工程目标，用户给出的指标优先。保留真实慢例，禁止用平均值说明全胜。

## 第一次运行

无卡且已装主线编译工具链时，可按 [主线与探测](references/toolchain.md) 运行 [离线编译](scripts/compile_examples.py)。在已配置 CANN 的健康空闲设备上，从技能目录运行以下命令。设备不可用时保留可执行入口和明确的未验证项。

```bash
python scripts/probe.py --device --feature projection --api simd.vscatter --doc
python scripts/bench.py projection --check-only
python scripts/bench.py projection --rounds 12 --repeats 20 --out projection.json
```

新算子复用 [计时函数](scripts/measure.py) 和同类示例的资源组织。把接入、reference 和测试放在用户项目约定的位置。不要把示例专用的形状、参数或产品型号当成 TLA 的通用限制。
