# 从 Triton MLIR 写出 TLA

## 选择迁移点

**从普通 Triton 的 TTIR 恢复语义，读完 TTAdapter 后设计 TLA，在 Python 源码层生成并列的 `@tla.jit` 候选。** 两边独立编译。保留原 dispatch 和 reference，先做一个完整 tile。只拿到 MLIR 也能起草候选，但必须标出缺失的 host 约束。没有通用的 MLIR → TLA 反编译步骤。

在 [8060b4e5 的 AscendBackend.add_stages](https://github.com/triton-lang/triton-ascend/blob/8060b4e5780251d1380c3a262a69a2972c345058/third_party/ascend/backend/compiler.py) 上，常见路径如下。版本变动时直接看所装包的 `add_stages` 和实际 `asm.keys()`。普通纯 SIMT 可能跳过 TTAdapter。

| 观察点 | 普通 Triton | TLA | 用来决定什么 |
| --- | --- | --- | --- |
| 调用点和原始测试 | grid、strides、动态参数、autotune 候选 | 保留输入和输出契约 | 哪些条件被常量折叠？哪些情况要分派？ |
| TTIR | `make_ttir`，tt.load、tt.reduce、tt.dot、scf | `make_tla_ttir`，可能已有 AVE/HIVM | 逐地址证明语义，识别可消掉的依赖或中间值 |
| TTAdapter | `ttir_to_linalg`，memref、tensor、linalg | `tla_to_ttadapter`，显式地址空间、布局和指令 | 检查切片、转置、规约轴、写回和缓冲范围 |
| 下游优化、LLVM | 两边都检查实际保存的后端快照和调用 | 同左 | 验证融合是否保留、缓冲是否复用、同步落在哪里 |
| npubin 和设备 | 固定正确基线 | 对照单变量候选 | 能否执行、结果是否正确、是否值得替换 |

## 1. 打印用户已有内核

在用户工程原来的入口固定一组真实参数、grid、编译选项和输入。优先在一次正常编译后读对象。普通 JIT 内核可用下面的写法，`args`、`meta`、`grid` 沿用原调用。

```python
compiled = kernel.warmup(*args, grid=grid, **meta)
print(sorted(compiled.asm))
for stage in ("ttir", "ttadapter"):
    if stage in compiled.asm:
        print(compiled.asm[stage])
```

原来的 JIT 启动调用若返回 CompiledKernel，可直接读它。warmup 需要匹配的运行时环境。autotuner、框架包装或 graph 可能返回张量或隐藏编译对象。此时记录最终选中的配置并用下列方法捕获。不要为了取 IR 重复执行具有累加、通信或状态更新副作用的算子。

在工程目录用实际最小复现命令替换 `python repro.py`。保持独立进程和新目录，避免清全局缓存。日志可能含源码路径和常量，仅在本地留存。

```bash
run=$(mktemp -d)
echo "$run"
(
  export TRITON_CACHE_DIR="$run/cache" TRITON_DUMP_DIR="$run/dump"
  export TRITON_KERNEL_DUMP=1 TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1
  unset TRITON_STORE_BINARY_ONLY
  python repro.py
) >"$run/stdout.log" 2>"$run/stderr.log" || { tail -50 "$run/stderr.log"; exit 1; }
find "$run" -type f \( -name '*.ttir' -o -name '*.ttadapter' -o -name '*.mlir' -o -name '*.ll' \)
```

若只有 cache，查 `<kernel>.ttir` 和 `<kernel>.ttadapter`。若没有文件，先确认进程真的触发了目标编译，检查远程编译、图缓存、二进制缓存策略和第一条报错。不要靠目录时间戳猜中选的特化。需要保存指定对象时，把 [ir.py](../scripts/ir.py) 放到诊断脚本旁并调用 `from ir import save_ir` 和 `save_ir(compiled, "new-run")`。该函数只读文本阶段，不改编译器。

## 2. 离线复现与定位 pass

回到技能目录。已有 CANN 和匹配的 [主线包](toolchain.md) 时无需分配 NPU 张量。以下核数仅描述示例目标。

```bash
run=$(mktemp -d)
TRITON_CACHE_DIR="$run/cache" TRITON_DUMP_DIR="$run/dump" TRITON_KERNEL_DUMP=1 \
python scripts/compile_examples.py --op softmax --shape 127,256 \
  --arch Ascend950PR_9579 --cube 28 --vector 56 --debug --ir-dir "$run/ir" \
  >"$run/compile.log" 2>&1 || { tail -50 "$run/compile.log"; exit 1; }
cat "$run/ir/index.jsonl"
grep -nE 'tt.load|tt.reduce|arith.maxnumf|arith.addf|math.exp|tt.store' "$run"/ir/004-*/ttir.mlir
grep -nE 'linalg.reduce|memref.copy|ave.hir.(vexp|vsub|reduction)' "$run"/ir/*/ttadapter.mlir
find "$run/dump" -type f \( -name 'module.hivm.opt.mlir' -o -name 'kernel.ll' \)
```

这组参数下，000/001 为同 grid 的 TLA 拆分/融合版，004 为普通 Triton。按 index 中 shape、grid、constexpr、选项与 hash 配对。不同 grid 可共享编译键，一个 shape 也可能有主核与尾核。目录序号不跨实验复用。离线导出的键只代表脚本的签名模型。

- 核对 `compile.log` 里的真实命令、输入文件和 fallback。直接调用编译 API 时，仅设 `TRITON_DEBUG=1` 在本次构建上没有产生后端快照。脚本的 `--debug` 显式传入 `debug=True`，可看到 `kernel.ttadapter.mlir`、`module.hivm.opt.mlir` 和 `kernel.ll` 等。此版本的 `kernel.npuir.mlir` 可能只是合并的 stdout/stderr，先看文件头。
- 查前端 pass 时，在单个复现进程上尝试 `MLIR_ENABLE_DUMP=1` 并单独收集 stderr。检查是否真的有 pass 标题。独立的 triton-opt、bishengir-compile 进程要分别取证。
- 查后端 pass 时，从日志找实际使用的可执行文件和参数，先用该二进制的 `--help-hidden` 确认支持。复制原命令，保留目标、输入、模板和语义参数，将输出、save-temps 指向新目录。在参数中加 `--mlir-disable-threading --mlir-print-ir-before-all --mlir-print-ir-after-all`，重定向 `2>passes.log`。先核对原命令可重放。打印的路径可能已重写或已删除，使用同一 hash 的原始输入，不直接执行日志字符串。
- 用 `grep -nE 'IR Dump (Before|After)|error:|failed' passes.log` 找分界。在同一函数、同一循环内追首个改变地址、类型或依赖的 pass，检查前后相邻快照。单线程调试掩盖故障时保留原失败记录。切回普通新进程测速。

## 3. 从 IR 生成候选

为每个输入和输出填一行 `基址 + 元素偏移 | 有效域 | 无效值 | 暂存布局 | 最后读者 | 唯一写者`。先还原循环与数据依赖，再翻译指令。

1. 追踪 `tt.get_program_id`、`tt.make_range`、`tt.addptr`、广播、`scf.for iter_args`。将坐标代入首块、交界和末块。检查 i32 乘法是否先溢出、host 是否提供了非零 storage offset。stride 的单位由指针元素类型决定。
2. 对每个 `tt.load` 记录 mask 和 other。越界 lane 在 max 前常需负无穷，在 sum 前需零。不能先做越界 DMA 再 mask。全遮蔽行要单独定义。读 `tt.reduce` 的 region 和初值，区分 max、sum、argmax 的 tie 与 NaN 规则。
3. 在 TTAdapter 沿 SSA 追 `reinterpret_cast`、`subview`、`memref.copy`、`linalg` 的 indexing maps。视图不产生数据复制，逻辑 broadcast 或 transpose 也可能折叠。要用下游地址空间和最终读写确认 GM 流量。
4. 选择 [具体指令实验](labs.md) 的最近例子。在独立函数复原 grid 步长、分配、搬运、规约、写回和等待。先做等价版本，再只替换一个操作。若上游已完成该优化，换另一条可验证的假设。
5. 对相同输入比较 reference、原始 Triton、TLA。先检查边界、舍入、溢出、重复执行和动态复用，再按 [计时协议](measurement.md) 独立调优。交付原 IR 证据、源码差异、预期与实际指令、各规格误差和耗时。只有编译结果时停止在静态结论。
