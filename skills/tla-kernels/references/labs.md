# 从源码到指令，再回到调优决策

以下是 [离线导出流程](mlir.md) 的实测静态结果。工具链为 Triton Ascend `8060b4e5`、AscendNPU-IR `f99a9a22`，目标 950PR。操作名和模板符号随版本变化。LLVM intrinsic、模板调用、机器指令和设备动态执行次数是四类证据。比较时检查调用点、操作数及循环次数，排除声明和未调用的函数。

## 复现实验

在技能目录运行。每个实验有独立目录。普通路径先跑一次去掉 `--debug` 的版本以核对差异，性能测量另开进程。

```bash
root=$(mktemp -d)
echo "$root"
for spec in 'softmax 127,256' 'gemm 128,128,128' 'topk 127,256,8' 'projection 64,64,128'
do
  op=${spec% *}
  shape=${spec#* }
  d="$root/$op"
  mkdir "$d"
  TRITON_CACHE_DIR="$d/cache" TRITON_DUMP_DIR="$d/dump" TRITON_KERNEL_DUMP=1 \
    python scripts/compile_examples.py --op "$op" --shape "$shape" --debug \
      --arch Ascend950PR_9579 --cube 28 --vector 56 --ir-dir "$d/ir" \
      >"$d/build.log" 2>&1 || { tail -50 "$d/build.log"; exit 1; }
done
```

这个版本的后端 dump 使用编译 hash 的无填充 Base32。下例为每个候选找到实际 LLVM 文件。若键不匹配，回到日志中同一编译请求的命令和 dump 路径，不要将同名 `baseline` 混在一起。

```bash
python - "$root" <<'PY'
import base64, json, pathlib, sys
for index in sorted(pathlib.Path(sys.argv[1]).glob("*/ir/index.jsonl")):
    for line in index.read_text().splitlines():
        row = json.loads(line)
        key = base64.b32encode(bytes.fromhex(row["hash"])).decode().rstrip("=")
        folder = index.parents[1] / "dump" / key
        print(row["folder"], row["constexpr"], list(map(str, folder.rglob("*.ll"))))
PY
```

用 `grep -nE 'call .*@(llvm.hivm|_mlir_ciface_)' "$file"` 看选定文件。若看到模板包装，继续追被调函数。要声称具体机器指令数，还需目标工具链支持的反汇编或设备 trace。

## 1. Softmax，普通 Triton 已经融合了吗

[同一文件内的两种前端](../assets/softmax.py) 都遍历 `r = pid + i * grid`。有限 FP32 输入，行宽 256，连续读写。把 TTIR 的 SSA 名简化后，数据流如下。

```text
x = tt.load(X + r*256 + [0..255])
m = tt.reduce(x, axis=0, arith.maxnumf)
p = math.exp(arith.subf(x, splat(m)))
s = tt.reduce(p, axis=0, arith.addf)
tt.store(Y + r*256 + [0..255], arith.divf(p, splat(s)))
```

普通 TTAdapter 有两次 `linalg.reduce`。把一行拆成四个 `vector<64xf32>`。第 j 个寄存器的 lane i 对应列 64j+i。三次逐 lane 的 vmax 后做一次横向最大值规约，再把首 lane 广播。分母先对四组相同 lane 累加，再用 vcadd 横向求和。验证每个输入只参加一次。单行 X、Y 各 1024 B，分子留在寄存器，注意长行展开造成的寄存器压力。

| 实验 | TTAdapter 的静态操作 | 在 LLVM 调用点查找 |
| --- | --- | --- |
| TLA，FUSED=False | 4 个 `ave.hir.vsub` 和 4 个 `ave.hir.vexp` | `vsub.s.x.v64f32`、`vexp.x.v64f32` |
| TLA，FUSED=True | 4 个 `ave.hir.vexpdif` | `llvm.hivm.vexpdif.v64f32` |
| 普通 Triton | `arith.subf`、`math.exp` | 同样出现 `llvm.hivm.vexpdif.v64f32` |

**关键反例**。只看 TTAdapter 会误以为普通 Triton 少了融合。沿 `module.hivm.opt.mlir` 搜 `hivm_regbaseintrins.intr.hivm.vexpdif`，再查 LLVM，确认两条路径都能融合。下一步固定 grid 对比两种 TLA，另看普通 Triton 的规约链、同步、重复 load 和溢出回写。TLA 用先求倒数再乘，和原来的逐元素除法有舍入差异。用常数行、±80、尖峰分布检查最大误差与行和。全负无穷和 NaN 超出该例合同。

在健康设备上用以下命令验收。脚本默认只测自带两种前端。迁移真实业务时，用 [自定义计时方法](measurement.md) 把用户原内核也纳入对照。正常计时脚本会独立选最快配置。若要量化指令收益，另用 [launches](../scripts/bench.py) 选同一 grid 的两个标签，例如 `grid=56,fused=False` 和 `grid=56,fused=True`，给两边独立输出并用 [compare](../scripts/measure.py) 交错计时。该消融回答融合在 TLA 内部的收益。TLA 与 Triton 的最终对照仍应各自调优。

```bash
python scripts/bench.py softmax --shape 127,256 --check-only
python scripts/bench.py softmax --shape 127,256 --rounds 12 --repeats 20 --out softmax.json
```

## 2. BF16 NT GEMM，转置真的发生了吗

对 [gemm.py](../assets/gemm.py) 选 BM=BN=BK=64，M=N=K=128。普通 TTIR 的 K 循环有 FP32 `iter_args`，`tt.trans W` 后 `tt.dot A, WT, acc`。TTAdapter 可见 `linalg.transpose` 和 `linalg.matmul`。先还原 W 的原始地址 `(n+j)*128 + k+d`，不要再物化第二份转置矩阵。

| Python | TTAdapter | 核对操作数 |
| --- | --- | --- |
| `load_gm_to_l1` | `hivm.hir.nd2nz` | 源 stride=(128,1)，A/W 各 64×64 BF16，目的各 4×4×16×16 cbuf |
| `cube.mmad` | `hivm.hir.mmadL1 {b_transpose}` | 两段 K 分别清零、累加，FP32 cc 的 16 KiB 跨段存活 |
| `store_l0c_to_gm` | `hivm.hir.fixpipe` | NZ2ND、F322BF16，K 循环后写一次，每块 8 KiB |

在两边的 LLVM 都能找到 `nd2nz_bfloat16_t`、`mma_tile_bfloat16_t_to_float_tb`、`fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm`。据此继续查转置有无独立搬运。不要把逻辑 transpose 算成一次 GM 往返。每段 A/W 合计 16 KiB，两个显式 L1 槽合计 32 KiB，未计编译器额外分配。

**一次真实的静默错误。** 在这个构建上，给 `cube.mmad` 传动态的 `clear_accum=k == 0`，前端把条件转成 Python bool。旧 TTAdapter 在每轮 K 循环内都传 `%true`，二进制仍然生成。修正后用 `tl.static_range(2)` 分离首段与剩余段，传编译期条件 `phase == 0`。对于 K=1024、BK=64，首个 MMAD 的第三个输入是 true，后面从 64 开始的循环内是 false。逐个核对操作数定义，不能只看变量名。这个结论限定于本版本的 `cube.mmad`。

测 `paired_k` 时画出 K=4×BK 的顺序 `装0 → 装1 → 算0 → 装2 → 算1 → 装3 → 算2 → 算3`。覆盖槽 0 前必须等读完块 0。查 `SET.FLAG` 和 `WAIT.FLAG` 的管线、ID、循环分支以及实际重叠。默认 gemm 和 paired_k 的 multibuffer 选项也不同，归因时增加同样关闭 multibuffer 的单槽对照。K=3×BK 走单槽。用仅第一或最后 K 段非零验证累加。该小例仅 4 个输出 tile，评估吞吐另选能覆盖多轮的形状。

## 3. TopK，少一次解交织值多少钱

[短行实现](../assets/topk.py) 的 `hivm.hir.vsort_pairs` 产生 256 对交织数据。前 128 个 32 位槽为 `score0,id0,…,score63,id63`，占 512 B。payload 是位模式。提取 64 个 score 后只写前 8 个，写回 32 B。两种版本读取的字节数相同。

- 拆分版从偏移 0、64 各读 64 个元素，随后 `ave.hir.vdintlv`。LLVM 查 `vldsx1.v64f32` 和 `vdintlv.v64f32`。
- 融合版使用 `v.vld2(pairs, dist="DINTLV_B32")`。TTAdapter 是双结果 `ave.hir.vload <DINTLV_B32>`，LLVM 查 `vldsx2.v64f32`。搜索 vld2 字面量会漏掉它。

用列号构造分数并在第 31/32 对交界放两个最大值，检验两个寄存器的顺序。固定排序和 grid，单独对比解交织，预计变化位于排序之后。若耗时由全行排序决定，优先减少进入合并的候选，保持精确回退。返回索引、稳定平分和 N=640 需要 [另一套契约](topk.md)。

## 4. Projection，追一块数据跨 Cube 和 Vector

[融合投影](../assets/projection.py) 的 L0C 为 64×64 FP32 共 16 KiB。`hivm.hir.fixpipe` 上的 `dual_dst_mode = <ROW_SPLIT>` 使每个 Vector 子块收到 32×64 共 8 KiB。子块 s 写回起点为 `(m+32*s)*N+n`。先让两半具有明显不同的值再检查边界 31/32 行。

混合核分别查 `kernel_mix_aic.ll`、`kernel_mix_aiv.ll`。前者追 `fixpipe_nz2nd_dual_float_to_float_4d_to_2d_ubuf`，后者追 exp、add、div 及写回。核对跨核就绪和可复用依赖。单个 64×64 输出只验证填充与排空，不能证明流水重叠。用 [多轮任务](pipeline.md) 固定 grid 比较同 stage 和错开 stage，检查尾轮、槽复用以及两个子块是否都已消费。
