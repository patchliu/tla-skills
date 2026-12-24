# 指令选择与操作数

下表省略 `tla.` 前缀，`v = tla.simd`。先用 `python scripts/probe.py --api simd.vgather --doc` 查询本机契约。主线 [SIMD](https://github.com/triton-lang/triton-ascend/blob/main-dev/third_party/ascend/language/tla/simd.py)、[DMA](https://github.com/triton-lang/triton-ascend/blob/main-dev/third_party/ascend/language/tla/dma.py)、[Cube](https://github.com/triton-lang/triton-ascend/blob/main-dev/third_party/ascend/language/tla/cube.py) 源码包含更完整的 dtype、枚举和校验。

| 数据行程或目标 | 首选原语 | 决策与常见误用 |
| --- | --- | --- |
| GM 切片到片上 | `view`, `alloc`, `subview`, `reshape`, `reinterpret` | stride 和 offset 按元素算。view 不能代替搬运。切片后重新核对静态偏移、连续性和对齐 |
| 流式行数据 | `load_gm_to_ub`, `store_ub_to_gm`, `copy_ub_to_ub` | 先实现连续长搬运。每行小 DMA 多时合并相邻行，比较 UB 容量和并行度 |
| 矩阵输入 | `load_gm_to_l1`, `copy_ub_to_l1`, `copy_l1_to_ub` | 选择 ND 到 NZ 布局。Vector 生产 P 后直接送 L1 可省去 GM 往返 |
| 点积 | `cube.mmad`, `copy_l1_to_l0`, `cube.mmad_l0` | 先让编译器安排 L0。仅当加载重复或 L0 复用可证实时，单独验证显式 L0 的 M/N/K、转置和 bias 语义 |
| 微缩放 | `cube.mmad_mx`, `MxFormat`, `load_gm_to_l1_mx_scale` | 数据与 scale 走各自布局。核对 scale 分组、方向、指数和 K 尾块。FP4 的存储字节数不等于逻辑 K |
| 输出与融合 | `store_l0c_to_gm`, `copy_l0c_to_ub`, `copy_l0c_to_l1` | Fixpipe 的 NZ2ND 与 NZ2DN 分别对应原向和转置。可用时将一次最终转换融合到写出。保留 FP32 直到合同要求的舍入点 |
| 双目的写出 | `FixpipeDualDstMode.ROW_SPLIT`, `COLUMN_SPLIT`, `sub_block_id` | 前者要求 M 偶数，每个子块写 M/2 行。后者要求 N 为 32 的倍数，每个子块写 N/2 列。双分发传 `sub_block_idx=None` |
| 寄存器读写 | `v.vlds`, `v.vsts`, `v.vld2`, `v.vci`, `v.pset` | 64 个 FP32、128 个 16 位或 256 个 8 位元素为常用整寄存器。按实际访问宽度分配，最后一次读本身也必须合法 |
| 混排与转换 | `v.vintlv`, `v.vdintlv`, `v.vpack`, `v.vunpack`, `v.vcvt`, `v.vbitcast` | 用序号向量证明 lane 置换。数值转换用 vcvt，保留 payload 位用 bitcast。区分高低半和舍入 |
| 汇总与广播 | `v.vreduce`, `v.vcadd`, `v.vcmax`, `v.vdupv`, `v.vdup` | 横向规约结果在首 lane。向量参与下一步前广播。多个寄存器先做 lane 内归并，可减少横向规约的依赖 |
| 融合算术 | `v.vmula`, `v.vmadd`, `v.vexp`, `v.vexpdif`, `v.vrsqrt`, `v.vdiv` | 先核对累加操作数和 precision 模式。融合乘加、倒数近似和指数换底都会改变误差 |
| 谓词和压缩 | `v.vcmp`, `v.vcmps`, `v.vsel`, `v.vsqz` | vsqz 在一个寄存器内稳定压紧，未用位置补零。另算真实命中数并限制写出，不用零值判断有效性 |
| 离散访存 | `v.vgather(ptr,index,mask)`, `v.vscatter(src,dst,index,mask)` | UB 元素索引，16/32 位数据分别用 uint16/uint32 索引。scatter 活跃地址必须互异。后续同 SIMD 的相关读取前按契约用 `v.membar("VST_VLD")` |
| 排序与直方图 | `vbs32`, `merge_sort`, `sort_pairs`, `v.dhistv2`, `v.chistv2` | 前三个在 Vector 作用域、寄存器 SIMD 外执行。后三个操作数细节见 [TopK](topk.md) |
| 不规则控制流 | `scope.simt`, `simt.to_ptr` | 优先验证是否能转成规整 SIMD。SIMT 中 UB 指针转换要求外部定义、连续且逻辑偏移为零，转换不自带同步 |
| 标量协调 | `load_scalar`, `store_scalar`, `atomic_add`, `atomic_cas`, `atomic_xchg` | GM 标量原子返回旧值，顺序为 relaxed。自然对齐、隔离 cache line。抢到任务号不能证明数据已经发布 |
| 多级流水 | `pipeline`, `scope.cube().task`, `scope.vector().task` | 先看 [依赖约束](pipeline.md)。同一流水中不要重复手工管理事件和版本 |

### 缓存策略的单变量实验

```python
stream: tl.constexpr = tla.LoadGM2UBParams(
    l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_CLEAN
)
tla.load_gm_to_ub(tla.view(X + start, (WIDTH,)), buf, stream)
```

从默认策略开始。对只读一遍的大词表页，比较默认和流式提示。对多个 query 复用的 K/V 页，观察下一轮命中与全算子时延。Load 和 Store 枚举编码不同，使用对应枚举名。硬件可能忽略提示。不要用缓存提示替代同步。
