# 用可重复的对照决定是否保留优化

## 先跑正确性

```bash
python scripts/bench.py all --check-only
python scripts/bench.py softmax --shape 127,256 --shape 2048,1024 --out softmax.json
python scripts/bench.py topk --shape 1024,1024,8 --target 1.10 --require-target --out topk.json
python scripts/bench.py gemm --shape 1024,1024,1024 --out gemm.json
python scripts/bench.py projection --shape 1024,1024,128 --out projection.json
```

命令在技能目录运行。向量输入为 FP32 [rows,N]，矩阵输入为 BF16 [M,K] 和 [N,K]。Softmax 的 N 为 64 到 1024 的 2 次幂，TopK 的 N 为 64 到 4096 的 2 次幂且 K∈{8,16,32,64}，仅返回值。GEMM 支持任意正 M，N 和 K 为 64 的倍数。projection 要求 M、N 为 64 的倍数，K 固定 128。超出范围必须先实现并验证尾路径。

Softmax 在行数允许时加入常数、交替 ±80 和单尖峰行。CPU 用 FP64 求 Softmax，再舍入到 FP32。每个候选首次检查的最大绝对误差和最大行和偏差保存在 JSON 的 `candidates` 下，后者阈值为 3e-4。

脚本对每个候选用独立 CPU reference 比对，预填输出，核对输入未变。计时复用输入和独立预分配输出。每个候选的 first_call_ms 包含首次调用与同步，可能命中缓存。warmup 后采集 5 个随机顺序的调优块，各自选中位最快者。再用独立的 12 轮 AB/BA 测量，每轮每边默认 20 次。脚本中 grid、tile、指令路径只是小范围搜索。若项目中有更快且等价的 Triton 实现，应把它也纳入基线。

### 对自己的算子复用计时

把技能的 scripts 目录加入测试进程的模块搜索路径，在已完成正确性、预热和配置选择之后使用以下入口。两个闭包必须入队到当前 NPU 流，且不能在其中创建随机输入。

```python
from measure import compare
result = compare(run_triton, run_tla, torch.npu, rounds=20, repeats=50, target=1.10)
```

- 记录每轮设备事件时间，单位 µs/次。中位成对加速比是 median(Tritonᵢ / TLAᵢ)。另报两种执行顺序各自的中位比值。两组与总体都达到门槛才标记 meets_target。指定 --require-target 时未达标退出码为 2。先检查命令成功并核对 JSON 中所有预期 shape，异常时可能只有部分结果。
- 1.25× 表示相同工作量下吞吐提升 25%，耗时降低 20%。分别汇报达标数/总数、最慢规格和各分位。1.10× 是可调整的工程目标。p90 基于每轮均摊时间，不能当作单请求 p90。
- 事件区间包含同流上的所有工作与排队空隙。若要设备 kernel 纯时间，用 profiler 按任务聚合。另测包含布局准备、分配、cache miss、graph 开销的端到端时延。分开报告权重首次准备、热复用与真实更新频率。跨流工作需显式汇合后再记录结束事件。
- 默认重复相同输入属于热缓存场景。额外用超过实际 L2 容量的独立输入轮换，A/B 使用相同序列。不要只冲刷一边。对冷启动用新的独立缓存目录，不清除其他人的缓存。不要用 profile 模式下单次数据替代正式多轮测量。

## 从观测到下一次实验

| 观测 | 先排除 | 只改变一个变量 |
| --- | --- | --- |
| Event 很慢，设备任务很短 | 小任务太碎、host 同步、首次编译 | 复用工作区、预热、批量发射，比较相同计时口径 |
| GM 读取拥塞 | stride、重复 K/V 和权重读、cache 热度不一致 | 改 tile 顺序或融合预处理，再测 HBM 字节与总时延 |
| Cube 等输入 | MTE2 与 MTE1 争用、L1 槽复用过早 | 单槽与双槽，比较等待间隙和内存峰值 |
| Vector 拖尾 | 过多横向规约、转换、压紧、寄存器回写 | 分组累加、vexpdif、vld2、一次量化，检查瓶颈是否移到 DMA |
| 个别核结束很晚 | 变长、稀疏、分组尾部 | 改为按估计工作量分片或固定步长多任务，检查最晚完成时间 |
| AB 胜、BA 负 | 温度、共享负载、顺序、浮动频率 | 空闲卡重复采样并交换顺序。优势小于波动时结论写不确定 |

输出包含环境、精度、每个实际输入、两边配置、原始采样、失败与回退情况。硬件缺失时只交付可复跑命令与已有证据，不推算设备加速。
