# Cube、GEMM 与低比特

## 先算一块，再调一波

[gemm.py](../assets/gemm.py) 使用 A[M,K] 和 W[N,K]，两者最后一维连续。不要把 W 预转置后又向 MMAD 传 `transpose_b=True`。示例的 BF16 左右矩阵分别以 [BK/16,BM/16,16,16]、[BK/16,BN/16,16,16] 进入 L1，FP32 L0C 为 [BN/16,BM/16,16,16]。首个 K 块清零，后续累加，最后一次 NZ2ND 写出时再转 BF16。

用下列数值筛候选，再看编译器真实分配和设备时间。

- 计算量 2MNK。无跨 tile 复用时某输出块的 A/W 读约 2K(BM+BN) 字节，最终输出写 2BM·BN 字节。增大 BK 减少循环和搬运次数，未必降低总字节。
- L1 基础字节为 slots·2BK(BM+BN)，L0C 基础字节为 4BM·BN。以 128×128×64 为例，两个槽合计 64 KiB L1，一个累加器 64 KiB L0C。还要核算 L0A/B、对齐、scale、编译器临时块和额外版本。用 [tiles.py](../scripts/tiles.py) 预筛。
- T=ceil(M/BM)·ceil(N/BN)，C 为 runtime Cube 数。均匀代价下尾波效率上界近似 T/(ceil(T/C)·C)。同时检查 padding 浪费。更大 tile 可能把并行度压得更低。
- 例子中 M=N=1024 时 128×128 产生 64 块。若本次探针给出 C=28，有 3 波，最后 8 块。可试 128×192，得到 48 块、两波，但 1024%192=64。比较右边单独 64 列分支、尾块读安全重叠区域并且只写有效列、或改 tile。现成示例只对 M 处理尾块，不能把这个 BN 直接传进去。

```bash
python scripts/tiles.py 1024 1024 1024 --cores 28 --tile 128,128,64 --tile 128,192,64
python scripts/bench.py gemm --shape 256,1024,1024 --shape 1024,1024,1024 --out gemm.json
```

## 动态行数实战

[调度器](../scripts/bench.py) 中的 bind_tail 将 M=129 拆为 128 行主块和 1 行尾段。只把剩余一行拷进 16 行的零初始化 scratch，用固定 BM=16、BN=64、BK=64 计算，然后只复制一行结果。M<64 直接用尾路径。主块和尾段写出互斥。两边都计入输入拷贝、尾核、输出裁剪，工作区的分配在计时外。极小 M 时这条路径以安全为先，需再与单核掩码方案比较。

```bash
python scripts/bench.py gemm --shape 127,128,128 --shape 128,128,128 --shape 129,128,128 --shape 127,128,128 --check-only
```

要移植到服务中，按流或请求独占 scratch，不要并发复用同一闭包。多个 batch 共用 W 且布局连续时可以展平 batch 与 M。每批 W 不同时必须单独计算权重地址。N 或 K 有尾部时不要复用 M 补齐逻辑，K 的零填充须同时保护两个操作数。

## 关键消融

| 症状 | 实验与预期 | 风险 |
| --- | --- | --- |
| DMA 与 Cube 串行 | 比较 `gemm` 和 `paired_k`。载入 0、载入 1、计算 0、重填 0、计算 1，末尾排空。看 MTE2 与 Cube 的重叠 | 不能在最后一次 L1 读取前复用。K=BK、奇数 K 块走普通路径。两个槽不是硬件重叠的证据 |
| decode M 很小 | 先沿 N 展开、减少 M padding、按相邻 N 复用 A。M/N 并行度仍不足时才测 split-K | split-K 增加工作区、合并启动及舍入差异。确定性下按固定顺序合并 |
| 投影或 prefill 大矩阵 | 选择沿 M 或 N 的连续任务组，保留较常复用的 W 或 A。比较转置求 W·Aᵀ 后 NZ2DN 写回 | 尾波和 Fixpipe 可能抵消 L2 收益。验证非方阵才能发现转置错误 |
| MTE1 异常繁忙 | 查重复 L1→L0 和 MMAD 形状。用相同 tile 比较显式 L0 与常规 MMAD | 手动缓冲与同步会改变指令数。先核对 [同步所有权](pipeline.md) |
| MoE 分组长尾 | 由各专家有效 tile 数生成前缀和，把全局 tile 映射到专家及行块，零 token 跳过。短专家合批，尾段只拷有效行 | CPU 逐专家读取长度会同步。检查重复前缀、空专家、最后一个未对齐输入和恢复顺序 |

## MX 与 W4A16

先定义逻辑元素、物理存储、缩放分组和转置轴。例如 E2M1 两个逻辑元素打包在一个 int8 中，若低 nibble 在前，则逻辑位置 2i、2i+1 从同一字节取出。用已知位型独立验证正负值、±0 和极值。对按 32 个逻辑 K 分组的 scale，K=256 有 8 个 scale，若相邻指数打包成 int16 则物理长度 4。不要对压缩字节数再除 32。显式核对 UE8M0 特殊编码。

原生 MX 输入优先测 `load_gm_to_l1_mx_scale` 和 `cube.mmad_mx`。混合精度路径可把只读权重一次性无损展开为支持的格式，或在 Vector 上解码分块后写 L1。分别测一次调用、权重复用和权重更新。对 W4A16，逐组 scale、zero point 和反量化舍入点须与模型一致。若权重每步都变，不能只报预处理后的时间。

阅读公开的 [MX 数据与 scale 调度](https://github.com/XPU-Forces/mojo_opset/blob/6d76b24a302ded5c50a77f1bbdef71f5d294da36/mojo_opset/kernels/npu_a5_tla/_gemm_mx.py) 时，重点跟踪 slots、PACKED、TAIL 与缓存失效。该链接是具体实现案例，性能需自行复测。
