# 生产接入与动态形状

## 保持三层边界

1. 公共 API 负责张量合同、梯度要求和设备上下文。先处理空输入，再做除法、grid 与分配。遇到不支持的 stride、别名、布局和 dtype 明确说明。不要在热路径偷偷做 contiguous。
2. 调度层根据设备和有界形状桶选择算法、tile 与工作区。把只需要形状的 FakeTensor 路径与真实 NPU 查询分开。在用户仓库已有 provider 注册、preload、缓存和测试设施时沿用项目接口。
3. 核函数接收指针、动态标量和必要的编译期常量。保持 host 判断在外层。给不同版本各自的 reference 和调用入口，生产路径只保留有证据支持的分支。

```python
with torch.npu.device(x.device):
    props = triton.runtime.driver.active.utils.get_device_properties(x.device.index)
    vector = props["num_vectorcore"]
    cube = props["num_aicore"]
    if rows:
        softmax[(min(rows, vector),)](x, y, rows, width, True)
```

上例假定已校验大小与布局，且通过探针确认 vexpdif。不同设备及限核可能有不同结果，避免仅按算子名记住首次查询的核数。依赖双 Vector 的 split 要验证目标映射。默认流之外运行时，分配和准备与消费在同一设备和流上排序。

## 区分四种缓存

| 对象 | 可复用依据 | 常见失效测试 |
| --- | --- | --- |
| JIT 二进制 | 类型、特化、constexpr、目标、编译选项和函数依赖 | 同一进程跑 7→8→65→7 行，区分 grid 变化与新编译。检查真实编译记录，不能只看墙钟 |
| Dynamo 图 | 图输入、guard、分支和 fake 元数据 | preload 后跑 dynamic=True，检查图数与 break 原因。只生成一张图也可能触发多个 kernel 编译 |
| 准备好的权重、scale | 弱引用核实对象身份，连同版本、设备、dtype、shape、stride、存储偏移、转置和流 | 分别原地改权重与 scale，换 view、换流、释放再分配。无版本计数的 inference tensor 绕过。不能依靠 .data 更新被捕获 |
| packed 长度计划 | 元数据身份与版本、总 token、必要的设备条件，使用有上限的缓存 | 原地改 cu、空序列、重复长度、长度和不符、offset 回退。避免保留整批激活 |

**长度特化**。例如 [B,1024] 的 Softmax，N 决定寄存器数，可作为 constexpr。B 只决定循环次数，令 rows 为普通标量并用 `@tla.jit(do_not_specialize=["rows"])`。如果 launcher 又把 B 或 grid 派生出的每个不同值当作 constexpr，该标记无法阻止重编译。宽度动态时只保留少量物理宽度，传入真实长度，并为 GM、UB 和逻辑结果分别保证尾部安全。

**可重复的缓存实验**。在隔离目录里保持进程、设备、dtype、布局和编译选项不变。第一遍建立缓存，第二遍反向重放完全相同的形状序列。预期第二遍没有新增 kernel 编译。使用当前版本支持的编译回调或外部日志核对编译事件。若只能观测磁盘缓存，可按时间列出新增二进制作为线索，不能用文件数量替代事件数。

```bash
export TRITON_CACHE_DIR="$(mktemp -d)"
python scripts/bench.py softmax --check-only --shape 7,256 --shape 8,256 --shape 65,256 --shape 7,256 --out reuse.json
find "$TRITON_CACHE_DIR" -name '*.npubin' -print
```

检查每次请求的 first_call_ms，区分调用顺序、指针对齐和首次出现的候选。设备限核时在独立进程设置合法的 `NPU_DEVICE_LIMIT`，先用 `probe.py --device` 证实，再重复测试。若要观察图特化，另用计数 backend 记录图编译次数，不能混入性能采样。

**重放与多流**。capture 时如果命中已准备好的权重，图可能缺少准备操作，重放时读到旧内容。需要动态更新的准备工作应在图内执行或有受验证的图外更新契约。含 .tolist()、.item() 或设备同步的长度计划先移出捕获区，不能保证语义则明确拒绝。跨流复用要建立事件依赖与存储生命周期，简单版本可限定到准备流。自定义算子准确声明别名和 mutation。Fake 输出要匹配真实 dtype、shape 和 stride，包括对齐后的物理行距。

## 最小回归集合

| 风险 | 用例与断言 |
| --- | --- |
| 越界与漏写 | 0、1、tile−1、tile、tile+1、最后不足一组、超大索引。输出预填 NaN，检查输入不变、保护区和完整输出 |
| 数值 | 固定种子和偏斜分布，极值、相等、符号零、最低非零、真实无穷。低精度按同精度参考和高精度 golden 分析。不能自动放宽阈值 |
| 并发与确定性 | 相同输入重复运行和换流，要求确定性时逐位比对。上游梯度固定。非确定算法报告波动 |
| 可选能力 | 不装 TLA 时包能否导入，已有后端行为是否保持，未支持的模式是否明确拒绝 |
| 整数溢出 | 在 host 上按最大 stride、padding、batch、头数、拆分区和偏移算最后一个地址，乘法前提升索引类型或拒绝 |

示例可参考 [公开接入层](https://github.com/XPU-Forces/mojo_opset/tree/6d76b24a302ded5c50a77f1bbdef71f5d294da36/mojo_opset/kernels/npu_a5_tla) 的延迟导入、shape 检查和元数据处理。
