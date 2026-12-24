# 流水、同步与定位

## 为每个缓冲区画一行

以 [projection.py](../assets/projection.py) 为例，输入 BF16，输出 FP32，输出块 64×64，K=128。先把普通 Triton 的 dot 和 SiLU 也放在同一 kernel，确保融合口径一致。

| 资源 | 写入者 | 最后读者 | 何时可覆盖 |
| --- | --- | --- | --- |
| A/W 的 L1 tile | Cube 域 DMA | 对应 MMAD 读入 | 该槽的读完之后 |
| FP32 L0C | Cube MMAD | Fixpipe | Fixpipe 消费完 |
| 两份 32×64 UB | 同一个 Fixpipe 的 ROW_SPLIT | 各 Vector 的 SiLU 读取 | 对应子块最后一次读完 |
| 各 32×64 输出 UB | SIMD | UB→GM | DMA 读完 |

每个 program 初始 tile 为 pid，每步增加实际 grid 数。只有 pid < tasks 的 program 被启动，迭代数为 ceil((tasks−pid)/grid)。两个 Vector 子块的全局行起点分别是 m、m+32。单目的 NO_DUAL 必须由真正拥有结果的子块消费。

## 三种可验证的组织

1. **普通单核循环**。先跑清晰的顺序版本，检查读写区域和中间转换。只在有证据时显式安排两个 L1 槽，例如 [paired_k](../assets/gemm.py)。同一核内的自动同步仍保留。
2. **声明式混合流水**。`for i in tla.pipeline(count)` 的 `scope.cube().task("project", stage=0)` 与 `scope.vector().task("activate", stage=1)` 在时钟 t 处理逻辑 t 和 t−1。stage 按非递减顺序。循环级 scratch 承载跨任务值。将 DMA、访存和有副作用的操作放入任务。循环外保留真正跨迭代的状态。编译器拥有槽位和依赖，不混入显式多缓冲提示、手写 flag、unit flag 或关闭同步的选项。
3. **手工事件实验**。仅在单独的非 pipeline 版本中评估。先定义谁生产、谁等待、何时释放、下一轮是否重用同一 id。核内 `sync.set_flag/wait_flag` 与跨核 `sync.block_set_flag/block_wait_flag` 作用域不同。出现手工同步时编译器对该类别的自动处理可能改变。检查整个入口和最终命令行，不能只补一对事件就假定其他依赖仍受保护。

### 流水调优顺序

- 先验证单 tile，再验证 2、3 个连续 tile 和多于一个网格的任务。轮数为 0 由 host 处理。特意构造一部分 program 少一次迭代的情况。
- 跟踪 t=0 的填充、中间重叠和末尾排空。数据相依的循环状态可能决定吞吐。若每行只有一次迭代，优先合并同核任务，无法摊销时保留直接路径。
- 对比 stage=0 与分阶段，记录 UB/L1 峰值、主动搬运时间、最后一个 program 完成时间。增加一个 stage 会延长活跃区间，可能让 tile 被迫缩小。
- 调试时可按当前包的 `pipeline` 文档检查禁用预载的诊断选项。它只能用于消融，最终报告应包含原包默认策略。不要通过删除 barrier 获得不可复现加速。

## 症状定位

| 症状 | 优先验证 |
| --- | --- |
| 首轮正常，第三轮错 | 两槽复用过早、奇数尾排空、跨迭代归一化统计量被下一轮覆盖 |
| 仅一半输出错 | COLUMN_SPLIT 与 ROW_SPLIT 混用、子块行列偏移或单目的重复写 |
| 小规格挂起 | 空分支错过匹配事件、等待未启动的 program、全局交接依赖未驻留的生产者 |
| 仅开启并发时错 | 流间复用 scratch、采集了旧指针、cache 返回未完成的准备结果 |
| pipeline 生成失败 | 在循环中留下任务外副作用、动态 Python 控制流、跨 stage 局部值或冲突同步模式。减至一个生产者和消费者重现 |

同一计算队列的有序性只能在生产者和消费者都在该队列且无其他观察者时用于推理。跨队列以真实依赖为准。参考 [主线 scope](https://github.com/triton-lang/triton-ascend/blob/main-dev/third_party/ascend/language/tla/scope.py) 和 [同步选项约束](https://github.com/triton-lang/triton-ascend/blob/main-dev/third_party/ascend/language/tla/_options.py)。
